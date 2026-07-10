"""
Batch Seed-VC augmentation.

Runs Seed-VC over a corpus to build the timbre-augmented training targets used by
LaVoco. Each utterance is converted into a randomly sampled reference voice, which
removes the original speaker timbre while keeping the linguistic content.

Inputs:
  - --ref-dir: directory of many distinct speaker utterances (reference voices)
  - --input-dir: directory of utterances to convert (content)
  - --output-dir: where converted wavs are written

For each input wav:
  - sample a reference wav uniformly at random from ref-dir
  - run Seed-VC with source=input_wav, target=reference_wav
  - save the output wav and append a line to the JSONL manifest

Needs a local checkout of Seed-VC (https://github.com/Plachta/Seed-VC) and its deps.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence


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


def _safe_relpath(path: Path, base: Path) -> Path:
    try:
        return path.relative_to(base)
    except ValueError:
        # different drive / mount or otherwise not relative; fall back to basename
        return Path(path.name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch Seed-VC corpus augmentation")
    parser.add_argument("--seedvc-root", type=str, default="../seed-vc", help="Path to seed-vc repo root")
    parser.add_argument("--ref-dir", type=str, required=True, help="Directory of reference speaker utterances")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory of input utterances to convert")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for converted utterances")
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Torch device string (e.g. 'cuda:0', 'cuda:1', 'cpu'). Default: auto-detect.",
    )

    parser.add_argument("--recursive", action="store_true", help="Recursively scan ref-dir and input-dir")
    parser.add_argument("--ext", type=str, default="wav", help="Audio extension to include (default: wav). Use comma-separated list for multiple.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reference sampling")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N inputs (0 = no limit)")
    parser.add_argument("--skip-existing", action="store_true", help="Skip if output file already exists")

    # Seed-VC knobs (aligned with seed-vc/inference.py defaults)
    parser.add_argument("--diffusion-steps", type=int, default=30)
    parser.add_argument("--length-adjust", type=float, default=1.0)
    parser.add_argument("--inference-cfg-rate", type=float, default=0.7)
    parser.add_argument("--f0-condition", action="store_true", help="Enable F0-conditioned model (44.1k)")
    parser.add_argument("--auto-f0-adjust", action="store_true")
    parser.add_argument("--semi-tone-shift", type=int, default=0)

    # Output naming / bookkeeping
    parser.add_argument("--mirror-structure", action="store_true", help="Mirror input-dir subfolders into output-dir")
    parser.add_argument("--suffix", type=str, default="_seedvc", help="Suffix appended to output filename stem")
    parser.add_argument("--manifest", type=str, default="manifest_seedvc.jsonl", help="JSONL manifest file name inside output-dir")
    parser.add_argument("--dry-run", action="store_true", help="Only print what would be done")

    args = parser.parse_args()

    seedvc_root = Path(args.seedvc_root).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    exts = [e.strip() for e in args.ext.split(",") if e.strip()]
    if not exts:
        print("Error: --ext must not be empty", file=sys.stderr)
        return 2

    random.seed(args.seed)

    # Make seed-vc importable
    if not seedvc_root.exists():
        print(f"Error: seed-vc root not found: {seedvc_root}", file=sys.stderr)
        return 2
    sys.path.insert(0, str(seedvc_root))

    # Keep HF cache consistent with seed-vc/inference.py
    os.environ.setdefault("HF_HUB_CACHE", str(seedvc_root / "checkpoints" / "hf_cache"))

    # Import after sys.path/env setup
    try:
        from seed_vc_wrapper import SeedVCWrapper  # type: ignore
    except Exception as e:
        print(f"Error: failed to import SeedVCWrapper from seed-vc at {seedvc_root}: {e}", file=sys.stderr)
        return 2

    ref_files = sorted(_iter_audio_files(ref_dir, args.recursive, exts))
    if not ref_files:
        print(f"Error: no reference audio files found in {ref_dir} (exts={exts})", file=sys.stderr)
        return 2

    input_files = sorted(_iter_audio_files(input_dir, args.recursive, exts))
    if not input_files:
        print(f"Error: no input audio files found in {input_dir} (exts={exts})", file=sys.stderr)
        return 2

    if args.limit and args.limit > 0:
        input_files = input_files[: args.limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / args.manifest

    print(f"seed-vc root:   {seedvc_root}")
    print(f"ref files:      {len(ref_files)}")
    print(f"input files:    {len(input_files)}")
    print(f"output dir:     {output_dir}")
    print(f"manifest:       {manifest_path}")
    print(f"f0_condition:   {bool(args.f0_condition)}")
    print(f"diffusion:      steps={args.diffusion_steps}, cfg={args.inference_cfg_rate}, length={args.length_adjust}")
    print("")

    if args.dry_run:
        for i, inp in enumerate(input_files[: min(5, len(input_files))], start=1):
            ref = random.choice(ref_files)
            rel = _safe_relpath(inp, input_dir) if args.mirror_structure else Path(inp.name)
            out = (output_dir / rel).with_suffix("")  # remove extension
            out = out.parent / f"{out.name}{args.suffix}.wav"
            print(f"[dry-run {i}] source={inp}  ref={ref}  -> {out}")
        print("Dry-run complete.")
        return 0

    # Load VC wrapper once (heavy)
    t0 = time.time()
    device = None
    if args.device:
        import torch  # type: ignore

        device = torch.device(args.device)
    wrapper = SeedVCWrapper(device=device, load_f0_model=bool(args.f0_condition))
    print(f"Loaded SeedVCWrapper in {time.time() - t0:.1f}s")

    # Lazy import: soundfile is already in seed-vc requirements
    import soundfile as sf  # type: ignore

    processed = 0
    skipped = 0
    failed = 0

    # Open manifest in append mode for resumability
    with manifest_path.open("a", encoding="utf-8") as mf:
        for idx, inp in enumerate(input_files, start=1):
            rel = _safe_relpath(inp, input_dir) if args.mirror_structure else Path(inp.name)
            out_noext = (output_dir / rel).with_suffix("")
            out_path = out_noext.parent / f"{out_noext.name}{args.suffix}.wav"
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if args.skip_existing and out_path.exists():
                skipped += 1
                if skipped % 50 == 0:
                    print(f"[{idx}/{len(input_files)}] skipped={skipped} processed={processed} failed={failed}")
                continue

            # Important for resumability: only sample a ref when we actually process,
            # so skipping pre-existing outputs does NOT advance the RNG stream.
            ref = random.choice(ref_files)

            t_item = time.time()
            try:
                # NOTE: Seed-VC naming: source=content, target=reference voice
                sr, audio = wrapper.convert_voice_npy(
                    source=str(inp),
                    target=str(ref),
                    diffusion_steps=args.diffusion_steps,
                    length_adjust=args.length_adjust,
                    inference_cfg_rate=args.inference_cfg_rate,
                    f0_condition=bool(args.f0_condition),
                    auto_f0_adjust=bool(args.auto_f0_adjust),
                    pitch_shift=int(args.semi_tone_shift),
                )

                sf.write(str(out_path), audio, sr)
                processed += 1

                rec = {
                    "source": str(inp),
                    "reference": str(ref),
                    "output": str(out_path),
                    "sr": sr,
                    "f0_condition": bool(args.f0_condition),
                    "diffusion_steps": args.diffusion_steps,
                    "length_adjust": args.length_adjust,
                    "inference_cfg_rate": args.inference_cfg_rate,
                    "auto_f0_adjust": bool(args.auto_f0_adjust),
                    "semi_tone_shift": int(args.semi_tone_shift),
                    "elapsed_s": round(time.time() - t_item, 4),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()

                if processed % 10 == 0:
                    print(f"[{idx}/{len(input_files)}] processed={processed} skipped={skipped} failed={failed} (last {rec['elapsed_s']}s)")

            except Exception as e:
                failed += 1
                rec = {
                    "source": str(inp),
                    "reference": str(ref),
                    "output": str(out_path),
                    "error": repr(e),
                    "f0_condition": bool(args.f0_condition),
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                mf.flush()
                print(f"[{idx}/{len(input_files)}] FAILED source={inp.name} ref={ref.name}: {e}", file=sys.stderr)

    print("")
    print(f"Done. processed={processed}, skipped={skipped}, failed={failed}")
    print(f"Manifest: {manifest_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


