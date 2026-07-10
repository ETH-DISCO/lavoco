"""
LaVoco inference: convert one utterance into a target voice.

Usage:
    python inference.py \
        --model_dir disco-eth/lavoco \
        --source_audio source.wav \
        --reference_audio reference.wav \
        --output_audio converted.wav
"""

import argparse
import os
import torch
import numpy as np
import soundfile as sf
from transformers import AutoTokenizer

from train import (
    LaVocoModel, 
    XCODEC2_FRAME_RATE,
    SpeechOnlyLogitsProcessor,
    greedy_generate_with_embeds,
)


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    """Load audio file and resample to target sample rate."""
    import librosa
    audio, sr = librosa.load(path, sr=target_sr)
    return audio.astype(np.float32)


def extract_xcodec2_from_generated(tokenizer, token_ids: list) -> list:
    """Extract XCodec2 token IDs from generated token IDs."""
    xcodec2_ids = []
    for tid in token_ids:
        token = tokenizer.convert_ids_to_tokens(tid)
        if token and token.startswith("<|s_") and token.endswith("|>"):
            try:
                xcodec2_ids.append(int(token[4:-2]))
            except ValueError:
                pass
    return xcodec2_ids


def main():
    parser = argparse.ArgumentParser(description="LaVoco Inference")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to trained model")
    parser.add_argument("--source_audio", type=str, required=True, help="Source audio (content to convert)")
    parser.add_argument("--reference_audio", type=str, required=True, help="Reference audio (target voice)")
    parser.add_argument("--output_audio", type=str, default="output.wav", help="Output audio path")
    parser.add_argument("--max_new_tokens", type=int, default=500, help="Max tokens to generate")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--verbose", action="store_true", help="Print each generated token")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (1.0=greedy, higher=more diverse)")
    parser.add_argument("--repetition_penalty", type=float, default=1.2, help="Repetition penalty (1.0=off, 1.2=default)")
    parser.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling top-p (1.0=off)")
    parser.add_argument("--repetition_window", type=int, default=5, help="Look at last N tokens for repetition (default=5)")
    parser.add_argument("--hf_token", type=str, default=None, help="HuggingFace token (for downloading models)")
    parser.add_argument("--cache_dir", type=str, default=None, help="Cache directory for model downloads")
    args = parser.parse_args()
    
    # Validate file paths
    if not args.source_audio or not os.path.exists(args.source_audio):
        print(f"❌ ERROR: Source audio file not found: '{args.source_audio}'")
        print(f"   Current directory: {os.getcwd()}")
        return
    
    if not args.reference_audio or not os.path.exists(args.reference_audio):
        print(f"❌ ERROR: Reference audio file not found: '{args.reference_audio}'")
        print(f"   Current directory: {os.getcwd()}")
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    
    # Set up cache directory if provided
    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = args.cache_dir
        os.environ["TRANSFORMERS_CACHE"] = args.cache_dir
        print(f"📁 Using cache directory: {args.cache_dir}")

    print(f"\n📥 Loading model from {args.model_dir}...")
    
    # Set HF_TOKEN environment variable if provided
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
    
    model = LaVocoModel.from_pretrained(
        args.model_dir, 
        device=str(device),
        cache_dir=args.cache_dir,
    )
    model = model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        token=args.hf_token,
        cache_dir=args.cache_dir,
    )
    
    model.set_special_token_ids(tokenizer)
    print(f"✅ Model loaded")
    
    print(f"\n🔍 Checking tokenizer for speech tokens...")
    vocab = tokenizer.get_vocab()
    speech_tokens = [t for t in vocab if t.startswith("<|s_") and t.endswith("|>")]
    print(f"   Found {len(speech_tokens)} speech tokens in vocabulary")
    
    special_tokens = ["<|SPEECH_GENERATION_START|>", "<|SPEECH_GENERATION_END|>"]
    for tok in special_tokens:
        if tok in vocab:
            tid = vocab[tok]
            print(f"   ✅ {tok}: ID={tid}")
        else:
            print(f"   ❌ {tok}: NOT IN VOCAB!")

    print(f"\n📥 Loading audio files...")
    source_wav = load_audio(args.source_audio)
    reference_wav = load_audio(args.reference_audio)
    print(f"   Source: {len(source_wav)/16000:.2f}s")
    print(f"   Reference: {len(reference_wav)/16000:.2f}s")

    print(f"\n🔄 Encoding reference audio with XCodec2...")
    # EXACTLY like training callback
    with torch.no_grad():
        xcodec_device = next(model.xcodec.parameters()).device
        ref_tensor_audio = torch.from_numpy(reference_wav).float().unsqueeze(0).to(xcodec_device)
        ref_codes = model.xcodec.encode_code(input_waveform=ref_tensor_audio)
        
        print(f"   DEBUG: ref_codes shape = {ref_codes.shape if isinstance(ref_codes, torch.Tensor) else 'not tensor'}")
        
        # Extract raw codes
        if isinstance(ref_codes, torch.Tensor):
            ref_codes_np = ref_codes.cpu().numpy()
        else:
            ref_codes_np = np.array(ref_codes)
        ref_xcodec_ids = ref_codes_np.flatten().astype(int).tolist()
        
        if not ref_xcodec_ids:
            print(f"   ❌ ERROR: No reference codes extracted!")
            return
    
    # Convert XCodec2 codes to tokenizer IDs (EXACTLY like training dataset)
    ref_token_str = "".join([f"<|s_{rid}|>" for rid in ref_xcodec_ids])
    ref_tokenizer_ids = tokenizer(ref_token_str, add_special_tokens=False)["input_ids"]
    ref_ids = torch.tensor(ref_tokenizer_ids, dtype=torch.long, device=device).unsqueeze(0)
    ref_length = len(ref_tokenizer_ids)
    print(f"   Reference encoded to {ref_length} XCodec2 tokens (as tokenizer IDs)")

    print(f"\n🔄 Encoding source audio with XCodec2...")
    # EXACTLY like training callback processes seedvc_ids
    with torch.no_grad():
        xcodec_device = next(model.xcodec.parameters()).device
        source_tensor_audio = torch.from_numpy(source_wav).float().unsqueeze(0).to(xcodec_device)
        source_codes = model.xcodec.encode_code(input_waveform=source_tensor_audio)
        
        print(f"   DEBUG: source_codes shape = {source_codes.shape if isinstance(source_codes, torch.Tensor) else 'not tensor'}")
        
        # Extract raw codes
        if isinstance(source_codes, torch.Tensor):
            source_codes_np = source_codes.cpu().numpy()
        else:
            source_codes_np = np.array(source_codes)
        source_xcodec_ids = source_codes_np.flatten().astype(int).tolist()
        
        if not source_xcodec_ids:
            print(f"   ❌ ERROR: No source codes extracted!")
            return
    
    # Convert to tokenizer IDs
    source_token_str = "".join([f"<|s_{rid}|>" for rid in source_xcodec_ids])
    source_tokenizer_ids = tokenizer(source_token_str, add_special_tokens=False)["input_ids"]
    seedvc_ids = torch.tensor(source_tokenizer_ids, dtype=torch.long, device=device).unsqueeze(0)
    seedvc_length = len(source_tokenizer_ids)
    
    # NOW decode seedvc_ids back to audio (EXACTLY like training callback)
    with torch.no_grad():
        xcodec_codes = model._tokenizer_ids_to_xcodec_codes(seedvc_ids)
        codes = xcodec_codes.unsqueeze(1).to(xcodec_device)
        wav = model.xcodec.decode_code(codes)
        if len(wav.shape) == 3:
            wav = wav.squeeze(1)
        num_samples_audio = int(seedvc_length / XCODEC2_FRAME_RATE * 16000)
        num_samples_audio = min(num_samples_audio, wav.shape[-1])
        source_wav_processed = wav[0, :num_samples_audio].cpu().numpy()
    
    print(f"   Source: {len(source_wav)/16000:.2f}s → {len(source_wav_processed)/16000:.2f}s after processing")
    
    print(f"\n🎤 Generating voice conversion...")
    print(f"   Using EXACT same logic as training callback")
    
    # Debug: Log input details (EXACTLY like training callback)
    first_ref_tokens = tokenizer.convert_ids_to_tokens(ref_ids[0, :5].cpu().tolist())
    print(f"   [Inference Script]:")
    print(f"     wav_np: shape={source_wav_processed.shape}, dtype={source_wav_processed.dtype}")
    print(f"     ref_ids: shape={ref_ids.shape}, first 5 tokens={first_ref_tokens}")
    print(f"     ref_length={ref_length}, max_new_tokens={args.max_new_tokens}")
    
    # Generate with backward compatibility for old models
    with torch.no_grad():
        import inspect
        gen_sig = inspect.signature(model.generate)
        gen_params = gen_sig.parameters
        
        gen_kwargs = {
            'max_new_tokens': args.max_new_tokens,
            'tokenizer': tokenizer,
            'verbose': args.verbose,
        }
        
        # Add new anti-repetition params only if model supports them
        if 'temperature' in gen_params:
            gen_kwargs['temperature'] = args.temperature
        if 'repetition_penalty' in gen_params:
            gen_kwargs['repetition_penalty'] = args.repetition_penalty
        if 'top_p' in gen_params:
            gen_kwargs['top_p'] = args.top_p
        if 'repetition_window' in gen_params:
            gen_kwargs['repetition_window'] = args.repetition_window
        
        # Log what we're using
        if 'repetition_penalty' in gen_kwargs and gen_kwargs['repetition_penalty'] > 1.0:
            print(f"   Using anti-repetition: penalty={gen_kwargs['repetition_penalty']}, window={gen_kwargs.get('repetition_window', 'N/A')}")
        
        generated_token_ids = model.generate(
            source_wav_processed,
            ref_ids,
            ref_length,
            **gen_kwargs
        )

    gen_xcodec_ids = extract_xcodec2_from_generated(tokenizer, generated_token_ids)

    if not gen_xcodec_ids:
        print("❌ No audio tokens generated!")
        print(f"   Raw generated IDs: {generated_token_ids[:20]}...")
        return

    print(f"   Generated {len(gen_xcodec_ids)} XCodec2 tokens ({len(gen_xcodec_ids)/XCODEC2_FRAME_RATE:.2f}s expected)")

    print(f"\n🔊 Decoding to audio...")
    with torch.no_grad():
        xcodec_device = next(model.xcodec.parameters()).device
        codes = torch.tensor(gen_xcodec_ids, device=xcodec_device).unsqueeze(0).unsqueeze(0)
        output_wav = model.xcodec.decode_code(codes)
        
        if len(output_wav.shape) == 3:
            output_wav = output_wav[0, 0, :].cpu().numpy()
        elif len(output_wav.shape) == 2:
            output_wav = output_wav[0, :].cpu().numpy()
        else:
            output_wav = output_wav.cpu().numpy()

    sf.write(args.output_audio, output_wav, 16000)
    print(f"✅ Saved to {args.output_audio} ({len(output_wav)/16000:.2f}s)")


if __name__ == "__main__":
    main()
