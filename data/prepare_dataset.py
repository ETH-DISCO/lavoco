import argparse
import io
import os
import random
import gc
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from functools import wraps

import numpy as np
import torch
import soundfile as sf
import librosa
from datasets import Dataset, Features, Audio as AudioFeature, Value, load_dataset
from huggingface_hub import HfApi
from requests.exceptions import ReadTimeout, ConnectionError as ReqConnectionError


def retry_with_backoff(fn, max_retries=7, base_delay=5, max_delay=300, description="operation"):
    """Retry a callable with exponential backoff on network errors."""
    for attempt in range(max_retries):
        try:
            return fn()
        except StopIteration:
            raise
        except (ReadTimeout, ReqConnectionError, OSError, TimeoutError, Exception) as e:
            err_name = type(e).__name__
            if attempt == max_retries - 1:
                print(f"❌ {description} failed after {max_retries} attempts: {err_name}: {e}")
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 2), max_delay)
            print(f"⚠️  {description} attempt {attempt + 1} failed ({err_name}). Retrying in {delay:.0f}s...")
            time.sleep(delay)


class XCodec2:
    def __init__(self, device=None):
        from xcodec2.modeling_xcodec2 import XCodec2Model
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"📥 Loading XCodec2 on {self.device}...")
        self.model = XCodec2Model.from_pretrained("HKUSTAudio/xcodec2")
        self.model.to(self.device).eval()
        self.sr = 16000

    @torch.no_grad()
    def encode(self, audio_array: np.ndarray) -> str:
        if audio_array.size == 0: return ""
        audio_tensor = torch.from_numpy(audio_array).float().unsqueeze(0).to(self.device)
        vq_code = self.model.encode_code(input_waveform=audio_tensor)
        if isinstance(vq_code, torch.Tensor):
            vq = vq_code.cpu().numpy()
        else:
            vq = np.array(vq_code)
        token_ids = vq.flatten().astype(int).tolist()
        return "".join([f"<|s_{tid}|>" for tid in token_ids])

class SpeakerPool:
    def __init__(self, cache_dir: str):
        print("📥 Pre-indexing LibriSpeech speaker pool...")
        ds = load_dataset("openslr/librispeech_asr", "other", split="train.500", cache_dir=cache_dir)
        self.dataset = ds
        self.speaker_to_indices = {}
        for idx, speaker_id in enumerate(ds['speaker_id']):
            if speaker_id not in self.speaker_to_indices:
                self.speaker_to_indices[speaker_id] = []
            self.speaker_to_indices[speaker_id].append(idx)
        self.speaker_ids = list(self.speaker_to_indices.keys())
        print(f"✅ Indexed {len(self.speaker_ids)} speakers.")

    def get_random_reference(self) -> Dict[str, Any]:
        spk_id = random.choice(self.speaker_ids)
        idx = random.choice(self.speaker_to_indices[spk_id])
        return self.dataset[idx]

def array_to_wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format='WAV')
    return buf.getvalue()

def split_audio_random(audio: np.ndarray, sr: int = 16000,
                       ref_duration: float = None, min_tgt_duration: float = None):
    """
    Split audio into ref (from center) and target (the rest).

    The reference is extracted from the middle of the audio to avoid
    silence at the beginning/end. The target is the concatenation of
    the left and right portions surrounding the ref.

    Args:
        audio: Audio array
        sr: Sample rate
        ref_duration: Duration for reference audio (in seconds). If None, uses random 20-40% of audio.
        min_tgt_duration: Minimum duration for target audio (in seconds). If None, uses remaining audio.

    Returns:
        (ref_audio, tgt_audio) or None if constraints can't be met
    """
    total_dur = len(audio) / sr

    # Determine ref_duration if not specified
    if ref_duration is None:
        # Random between 20-40% of total duration
        ref_duration = random.uniform(0.2, 0.4) * total_dur

    # Determine min_tgt_duration if not specified
    if min_tgt_duration is None:
        min_tgt_duration = 1.0  # Default minimum 1 second for target

    # Check if audio is long enough
    if total_dur < ref_duration + min_tgt_duration:
        return None

    ref_samples = int(ref_duration * sr)
    total_samples = len(audio)

    # Extract ref from the center of the audio
    mid = total_samples // 2
    half_ref = ref_samples // 2
    ref_start = mid - half_ref
    ref_end = ref_start + ref_samples

    # Clamp to valid range (shouldn't be needed but safety)
    ref_start = max(0, ref_start)
    ref_end = min(total_samples, ref_end)

    ref_audio = audio[ref_start:ref_end]
    # Target = left part + right part (everything except the ref)
    tgt_audio = np.concatenate([audio[:ref_start], audio[ref_end:]])

    return ref_audio, tgt_audio

def upload_batch_with_retry(batch_samples, batch_idx, args, api, temp_dir, max_retries=5):
    """Upload batch with unique filename and retry logic."""
    feat_dict = {
        "id": Value("string"),
        "ref_xcodec2": Value("string"),
        "target_xcodec2_orig": Value("string"),
        "target_xcodec2_seedvc": Value("string"),
    }
    if args.store_audios:
        feat_dict["ref_audio"] = AudioFeature(sampling_rate=16000)
        feat_dict["target_audio_orig"] = AudioFeature(sampling_rate=16000)
        feat_dict["target_audio_seedvc"] = AudioFeature(sampling_rate=16000)
    
    features = Features(feat_dict)
    ds_batch = Dataset.from_list(batch_samples, features=features)
    parquet_name = f"range_{args.start_idx:08d}_batch_{batch_idx:05d}.parquet"
    local_path = temp_dir / parquet_name
    ds_batch.to_parquet(str(local_path))
    
    for attempt in range(max_retries):
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=f"data/{parquet_name}",
                repo_id=args.output_repo,
                repo_type="dataset"
            )
            os.remove(local_path)
            del ds_batch
            gc.collect()
            return parquet_name
        except Exception as e:
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            print(f"⚠️ Upload attempt {attempt + 1} failed: {e}. Retrying in {wait_time:.1f}s...")
            time.sleep(wait_time)
    
    print(f"❌ Failed to upload {parquet_name} after {max_retries} attempts. File kept locally.")
    del ds_batch
    gc.collect()
    return None

def extract_audio_from_sample(sample):
    """Extract audio array and sample rate from a dataset sample."""
    audio_info = sample.get('audio', {})
    
    # Handle bytes format (parquet style)
    if isinstance(audio_info, dict) and audio_info.get('bytes'):
        audio_data, sr = sf.read(io.BytesIO(audio_info['bytes']))
        return audio_data, sr
    
    # Handle HF datasets Audio format (streaming style)
    if isinstance(audio_info, dict) and 'array' in audio_info:
        return audio_info['array'], audio_info['sampling_rate']
    
    # Handle path-based audio
    if isinstance(audio_info, dict) and 'path' in audio_info and audio_info['path']:
        audio_data, sr = sf.read(audio_info['path'])
        return audio_data, sr
    
    raise ValueError(f"Could not extract audio from sample: {type(audio_info)}")

def process_sample(sample, global_idx, xcodec, seedvc, pool, args):
    try:
        audio_data, sr = extract_audio_from_sample(sample)
    except Exception as e:
        print(f"⚠️ Could not extract audio for idx {global_idx}: {e}")
        return None
    
    total_dur = len(audio_data) / sr
    
    # Check minimum duration based on constraints
    ref_dur = getattr(args, 'ref_duration', None)
    min_tgt_dur = getattr(args, 'min_tgt_duration', None)
    
    min_required_dur = 2.5  # Default minimum
    if ref_dur is not None and min_tgt_dur is not None:
        min_required_dur = ref_dur + min_tgt_dur
    
    if total_dur < min_required_dur:
        return None

    if sr != 16000:
        audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=16000)
        sr = 16000

    # Split audio randomly
    split_result = split_audio_random(audio_data, sr, ref_duration=ref_dur, min_tgt_duration=min_tgt_dur)
    if not split_result:
        return None
    ref_audio, tgt_audio = split_result

    ref_speaker_sample = pool.get_random_reference()
    ref_speaker_wav = ref_speaker_sample['audio']['array']
    ref_speaker_sr = ref_speaker_sample['audio']['sampling_rate']
    
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_src, \
             tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_ref:
            sf.write(f_src.name, tgt_audio, 16000)
            sf.write(f_ref.name, ref_speaker_wav, ref_speaker_sr)
            
            out_sr, augmented_tgt_audio = seedvc.convert_voice_npy(
                source=f_src.name,
                target=f_ref.name,
                diffusion_steps=args.diffusion_steps
            )
            os.remove(f_src.name)
            os.remove(f_ref.name)
            
            if out_sr != 16000:
                augmented_tgt_audio = librosa.resample(augmented_tgt_audio, orig_sr=out_sr, target_sr=16000)
    except Exception as e:
        print(f"⚠️ Seed-VC failed for idx {global_idx}: {e}")
        return None

    ref_tokens = xcodec.encode(ref_audio)
    tgt_orig_tokens = xcodec.encode(tgt_audio)
    tgt_seedvc_tokens = xcodec.encode(augmented_tgt_audio.astype(np.float32))

    row = {
        "id": sample.get("id", f"idx_{global_idx}"),
        "ref_xcodec2": ref_tokens,
        "target_xcodec2_orig": tgt_orig_tokens,
        "target_xcodec2_seedvc": tgt_seedvc_tokens,
    }

    if args.store_audios:
        row["ref_audio"] = {"path": None, "bytes": array_to_wav_bytes(ref_audio.astype(np.float32))}
        row["target_audio_orig"] = {"path": None, "bytes": array_to_wav_bytes(tgt_audio.astype(np.float32))}
        row["target_audio_seedvc"] = {"path": None, "bytes": array_to_wav_bytes(augmented_tgt_audio.astype(np.float32))}

    return row

def main():
    parser = argparse.ArgumentParser(description="Process audio datasets with Seed-VC in streaming mode")
    parser.add_argument("--source_dataset", type=str, required=True,
                        help="HuggingFace dataset to stream from (needs an audio column)")
    parser.add_argument("--source_subset", type=str, default=None,
                        help="Dataset subset/config name (e.g., 'english')")
    parser.add_argument("--source_split", type=str, default="train",
                        help="Dataset split to use (default: train)")
    parser.add_argument("--output_repo", type=str, required=True,
                        help="HuggingFace repo to push the processed dataset to")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token (or set HF_TOKEN in the environment)")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--store_audios", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seedvc_root", type=str, required=True)
    parser.add_argument("--temp_dir", type=str, default="./temp_parquet")
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start index in the streaming dataset (skip first N samples)")
    parser.add_argument("--end_idx", type=int, default=None,
                        help="End index in the streaming dataset (None = process all)")
    parser.add_argument("--diffusion_steps", type=int, default=30, 
                        help="Seed-VC diffusion steps (lower=faster, try 10-15)")
    parser.add_argument("--ref_duration", type=float, default=None, 
                        help="Exact duration for reference audio in seconds (e.g., 1.0). If set, requires --min_tgt_duration.")
    parser.add_argument("--min_tgt_duration", type=float, default=None,
                        help="Minimum duration for target audio in seconds (e.g., 2.0). If set, requires --ref_duration.")
    args = parser.parse_args()
    
    # Validate duration arguments
    if (args.ref_duration is not None) != (args.min_tgt_duration is not None):
        parser.error("--ref_duration and --min_tgt_duration must be specified together")
    
    if args.ref_duration is not None and args.ref_duration <= 0:
        parser.error("--ref_duration must be positive")
    
    if args.min_tgt_duration is not None and args.min_tgt_duration <= 0:
        parser.error("--min_tgt_duration must be positive")

    api = HfApi(token=args.hf_token)
    retry_with_backoff(
        lambda: api.create_repo(args.output_repo, repo_type="dataset", exist_ok=True),
        description="create_repo",
    )

    xcodec = XCodec2(device=args.device)

    sys.path.insert(0, args.seedvc_root)
    from seed_vc_wrapper import SeedVCWrapper
    seedvc = SeedVCWrapper(device=torch.device(args.device))

    pool = SpeakerPool(args.cache_dir)

    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset in streaming mode
    print(f"📥 Loading dataset in streaming mode: {args.source_dataset}")
    if args.source_subset:
        print(f"   Subset: {args.source_subset}")
    print(f"   Split: {args.source_split}")

    dataset = retry_with_backoff(
        lambda: load_dataset(
            args.source_dataset,
            args.source_subset,
            split=args.source_split,
            streaming=True,
            cache_dir=args.cache_dir,
        ),
        description="load_dataset",
    )

    print(f"🚀 Processing samples starting from index {args.start_idx}")
    if args.end_idx is not None:
        print(f"   Will stop at index {args.end_idx}")
    if args.ref_duration is not None and args.min_tgt_duration is not None:
        print(f"   Duration constraints: ref={args.ref_duration}s (exact), target≥{args.min_tgt_duration}s")
        print(f"   Minimum source audio duration: {args.ref_duration + args.min_tgt_duration:.1f}s")
    else:
        print(f"   Duration constraints: flexible (default)")

    batch_samples = []
    output_batch_idx = args.start_idx // args.batch_size
    processed_count = 0
    skipped_count = 0
    global_idx = 0

    iterator = iter(dataset)
    while True:
        # Fetch next sample with retry (streaming can timeout)
        try:
            sample = retry_with_backoff(
                lambda: next(iterator),
                max_retries=5, base_delay=10,
                description=f"fetch sample {global_idx}",
            )
        except StopIteration:
            break
        except Exception as e:
            print(f"⚠️  Skipping sample {global_idx} after persistent fetch error: {e}")
            global_idx += 1
            skipped_count += 1
            continue

        # Skip samples before start_idx
        if global_idx < args.start_idx:
            global_idx += 1
            continue

        # Stop at end_idx if specified
        if args.end_idx is not None and global_idx >= args.end_idx:
            break

        row = process_sample(sample, global_idx, xcodec, seedvc, pool, args)

        if row is None:
            skipped_count += 1
        else:
            batch_samples.append(row)
            processed_count += 1

            if len(batch_samples) >= args.batch_size:
                pq_name = upload_batch_with_retry(batch_samples, output_batch_idx, args, api, temp_dir)
                if pq_name:
                    print(f"✅ Uploaded {pq_name} (processed: {processed_count}, skipped: {skipped_count})")
                batch_samples = []
                output_batch_idx += 1
                gc.collect()

        global_idx += 1

        # Progress update every 1000 samples
        if global_idx % 1000 == 0:
            print(f"   Progress: {global_idx} samples checked, {processed_count} processed, {skipped_count} skipped")

    if batch_samples:
        pq_name = upload_batch_with_retry(batch_samples, output_batch_idx, args, api, temp_dir)
        if pq_name:
            print(f"✅ Uploaded final {pq_name} (processed: {processed_count}, skipped: {skipped_count})")

    print(f"🎉 Done! Processed: {processed_count}, Skipped: {skipped_count}")

if __name__ == "__main__":
    main()
