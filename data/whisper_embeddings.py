"""
Batch Whisper (openai-whisper) encoder embedding extractor.

Intended use in LaVoco pipeline:
  - Input: a directory of Seed-VC converted wavs (timbre-shifted target speech)
  - Output: one .npy per item containing fixed-length encoder embeddings for 30s:
      shape [1500, 1280] for large-v3 (float16 on disk)

We enforce fixed 30s via whisper.pad_or_trim(), so all outputs have identical shapes
for a given model checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import whisper


def _iter_audio_files(root: Path, recursive: bool, exts: Sequence[str]) -> Iterable[Path]:
    exts_lc = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in exts}
    if root.is_file():
        if root.suffix.lower() in exts_lc:
            yield root
        return

    if not root.exists():
        return

    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts_lc:
                yield p
    else:
        for p in root.iterdir():
            if p.is_file() and p.suffix.lower() in exts_lc:
                yield p


def _pair_id_from_path(path: Path, id_regex: str, strip_suffix: str) -> str:
    stem = path.stem
    if strip_suffix and stem.endswith(strip_suffix):
        stem = stem[: -len(strip_suffix)]

    if id_regex:
        m = re.search(id_regex, stem)
        if not m:
            raise ValueError(f"Filename '{path.name}' did not match --id-regex='{id_regex}'")
        return m.group(1) if m.groups() else m.group(0)

    return stem


@torch.no_grad()
def _encode_fixed_30s(model: "whisper.Whisper", audio_path: Path, device: torch.device) -> torch.Tensor:
    # whisper.load_audio returns float32 at 16k
    audio = whisper.load_audio(str(audio_path))
    audio = whisper.pad_or_trim(audio)  # exactly 30s at 16k

    n_mels = getattr(getattr(model, "dims", None), "n_mels", 80)
    mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels).to(device)

    enc = model.encoder(mel.unsqueeze(0)).squeeze(0)  # [T, D]
    return enc


def main() -> int:
    p = argparse.ArgumentParser(description="Compute openai-whisper encoder embeddings for a directory of wavs")
    p.add_argument("--input-dir", type=str, required=True, help="Directory (or single file) of audio to embed")
    p.add_argument("--output-dir", type=str, required=True, help="Directory to write .npy embeddings")
    p.add_argument("--manifest", type=str, default="whisper_embeddings_manifest.jsonl", help="JSONL manifest filename in output-dir")

    p.add_argument("--model", type=str, default="large-v3", help="Whisper checkpoint name (default: large-v3)")
    p.add_argument("--device", type=str, default="", help="Torch device string, e.g. cuda:0. Default: auto.")

    p.add_argument("--recursive", action="store_true", help="Recursively scan input-dir")
    p.add_argument("--ext", type=str, default="wav", help="Comma-separated extensions to include (default: wav)")
    p.add_argument("--limit", type=int, default=0, help="Process only first N files (0 = no limit)")
    p.add_argument("--skip-existing", action="store_true", help="Skip if output .npy already exists")

    # ID mapping controls
    p.add_argument("--id-regex", type=str, default="", help="Regex to extract id from filename stem. If it has groups, group(1) is used.")
    p.add_argument("--strip-suffix", type=str, default="", help="If set, strip this suffix from filename stem before id extraction")

    args = p.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / args.manifest

    exts = [e.strip() for e in args.ext.split(",") if e.strip()]
    if not exts:
        print("Error: --ext must not be empty", file=sys.stderr)
        return 2

    files = sorted(_iter_audio_files(input_dir, args.recursive, exts))
    if not files:
        print(f"Error: no audio files found in {input_dir} (exts={exts})", file=sys.stderr)
        return 2

    if args.limit and args.limit > 0:
        files = files[: args.limit]

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading Whisper model={args.model} on device={device} ...")
    t0 = time.time()
    model = whisper.load_model(args.model, device=device)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s")

    # Determine expected output shape by running one item (cheap and avoids hardcoding).
    probe = _encode_fixed_30s(model, files[0], device=device)
    expected_t, expected_d = int(probe.shape[0]), int(probe.shape[1])
    print(f"Expected embedding shape: [{expected_t}, {expected_d}] (fixed 30s)")
    print(f"Input files: {len(files)}")
    print(f"Output dir:  {output_dir}")
    print(f"Manifest:    {manifest_path}")
    print("")

    processed = 0
    skipped = 0
    failed = 0

    with manifest_path.open("a", encoding="utf-8") as mf:
        for idx, wav_path in enumerate(files, start=1):
            try:
                pair_id = _pair_id_from_path(Path(wav_path), args.id_regex, args.strip_suffix)
                out_path = output_dir / f"{pair_id}.npy"

                if args.skip_existing and out_path.exists():
                    skipped += 1
                    continue

                t_item = time.time()
                enc = _encode_fixed_30s(model, wav_path, device=device)  # float16/32 depending on model

                if enc.shape[0] != expected_t or enc.shape[1] != expected_d:
                    raise RuntimeError(f"Unexpected embedding shape {tuple(enc.shape)} for {wav_path.name}")

                enc_np = enc.to(torch.float16).cpu().numpy()  # store compact
                np.save(out_path, enc_np, allow_pickle=False)

                rec = {
                    "id": pair_id,
                    "input_wav": str(wav_path),
                    "embedding_path": str(out_path),
                    "shape": [expected_t, expected_d],
                    "dtype": "float16",
                    "model": args.model,
                    "elapsed_s": round(time.time() - t_item, 4),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()

                processed += 1
                if processed % 200 == 0:
                    print(f"[{idx}/{len(files)}] processed={processed} skipped={skipped} failed={failed}")
            except Exception as e:
                failed += 1
                err = {"input_wav": str(wav_path), "error": repr(e)}
                mf.write(json.dumps(err, ensure_ascii=False) + "\n")
                mf.flush()
                print(f"[{idx}/{len(files)}] FAILED {wav_path.name}: {e}", file=sys.stderr)

    print("")
    print(f"Done. processed={processed} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


