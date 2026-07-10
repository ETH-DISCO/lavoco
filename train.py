"""
Train LaVoco: autoregressive zero-shot voice conversion.

The model wraps a LLASA language-model backbone with a frozen Whisper encoder for
source content and a trainable projection into the LLASA embedding space. It learns
to generate XCodec2 tokens for the target speaker given Whisper content tokens and a
short reference clip.

Engineering notes:
- Flash Attention 2 for the LLASA backbone and the Whisper encoder
- Gradient checkpointing (use_reentrant=False for DDP compatibility)
- low_cpu_mem_usage=True on all from_pretrained() calls
- DataLoader with num_workers=4 and pin_memory=True

Architecture:
"Convert " + [Whisper soft tokens] + " into speech using this speaker: " + <|U_START|> + [Ref XCodec2] + <|U_END|> + <|G_START|> → [Target XCodec2] + <|G_END|>

Where:
- <|U_START|> = <|SPEECH_UNDERSTANDING_START|> (marks input speech for understanding)
- <|U_END|> = <|SPEECH_UNDERSTANDING_END|>
- <|G_START|> = <|SPEECH_GENERATION_START|> (marks speech to generate)
- <|G_END|> = <|SPEECH_GENERATION_END|>

The Whisper embeddings tell WHAT to say (content/prosody from Seed-VC augmented speech).
The Reference XCodec2 tokens tell HOW the voice sounds (timbre from original speaker).
The model learns to generate target XCodec2 tokens that combine both.

Pipeline:
1. Data prep (prepare_vc_audio_dataset.py):
   - Split audio into ref/target at word boundaries
   - Apply Seed-VC to target (timbre augmentation)
   - Encode all segments with XCodec2

2. Training:
   - Decode Seed-VC'd XCodec2 tokens → waveform → Whisper → soft embeddings
   - Feed: "Convert " + [soft] + " using this speaker: " + <|U_START|> + [ref] + <|U_END|> + <|G_START|>
   - Predict: [target] + <|G_END|>
   - Loss only on target tokens

3. Inference:
   - Source audio → Whisper → soft tokens
   - Reference audio → XCodec2 → tokens
   - Generate target XCodec2 tokens → decode to audio
"""

import os
import re
import gc
import time
import argparse
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

# ── Hard-limit ALL thread/process spawning BEFORE any library import ──
# SLURM allocates --cpus-per-task but Python sees ALL node CPUs.
# Every library then defaults to cpu_count() → 64+ threads → OOM.
_MAX_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
os.environ.update({
    "OMP_NUM_THREADS": str(_MAX_THREADS),
    "MKL_NUM_THREADS": str(_MAX_THREADS),
    "OPENBLAS_NUM_THREADS": str(_MAX_THREADS),
    "VECLIB_MAXIMUM_THREADS": str(_MAX_THREADS),
    "NUMEXPR_MAX_THREADS": str(_MAX_THREADS),
    "TOKENIZERS_PARALLELISM": "false",
})

import numpy as np
import torch
# Lock PyTorch threads before anything else touches it
torch.set_num_threads(_MAX_THREADS)
torch.set_num_interop_threads(1)

# Enable TF32 for Ampere+ GPUs (~10-15% speedup, negligible precision loss)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import torch.nn as nn
import wandb
import datasets
datasets.config.IN_MEMORY_MAX_SIZE = 0  # Force Arrow memory-mapping
from datasets import load_dataset, concatenate_datasets
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperModel,
    WhisperFeatureExtractor,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


WHISPER_FRAME_RATE = 50  # Whisper outputs 50 frames per second
XCODEC2_FRAME_RATE = 50  # XCodec2 outputs 50 tokens per second


class SpeechOnlyLogitsProcessor:
    """Only allow XCodec2 speech tokens and custom EOS."""
    
    def __init__(self, tokenizer, eos_id: int):
        self.allowed = torch.zeros(len(tokenizer), dtype=torch.bool)
        vocab = tokenizer.get_vocab()
        pat = re.compile(r"^<\|s_\d+\|>$")
        for t, tid in vocab.items():
            if pat.match(t):
                self.allowed[tid] = True
        self.allowed[eos_id] = True
    
    def __call__(self, input_ids, scores):
        mask = self.allowed.to(scores.device)
        return scores.masked_fill(~mask, float("-inf"))


def apply_repetition_penalty(logits: torch.Tensor, generated_ids: List[int], penalty: float = 1.2, window: int = 5):
    """
    Apply repetition penalty ONLY to recently repeated tokens.
    
    Args:
        logits: [1, vocab_size] logits
        generated_ids: List of all generated token IDs
        penalty: Penalty factor (1.0 = off, >1.0 = penalize repetition)
        window: Only look at last N tokens for repetition (default=5)
    
    Returns:
        Modified logits with penalty applied to tokens that appear multiple times in recent window
    """
    if penalty == 1.0 or len(generated_ids) < 2:
        return logits
    
    # Only look at recent tokens
    recent_tokens = generated_ids[-window:] if len(generated_ids) >= window else generated_ids
    
    # Count occurrences of each token in the recent window
    token_counts = {}
    for token_id in recent_tokens:
        token_counts[token_id] = token_counts.get(token_id, 0) + 1
    
    # Only penalize tokens that appear MORE THAN ONCE in recent window
    for token_id, count in token_counts.items():
        if count > 1:
            # Apply penalty based on how many times it appeared
            effective_penalty = penalty ** (count - 1)  # penalty^(count-1)
            
            if logits[0, token_id] > 0:
                logits[0, token_id] /= effective_penalty
            else:
                logits[0, token_id] *= effective_penalty
    
    return logits


def sample_with_temperature_and_top_p(logits: torch.Tensor, temperature: float = 1.0, top_p: float = 0.9):
    """Sample token with temperature scaling and nucleus (top-p) sampling."""
    if temperature != 1.0:
        logits = logits / temperature
    
    probs = torch.softmax(logits, dim=-1)
    
    if top_p < 1.0:
        # Nucleus sampling
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Remove tokens with cumulative probability above top_p
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        
        # Zero out probabilities for removed tokens
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        probs = probs.masked_fill(indices_to_remove, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    
    # Sample from the distribution
    next_token_id = torch.multinomial(probs, num_samples=1).item()
    return next_token_id


def greedy_generate_with_embeds(
    model,
    inputs_embeds: torch.Tensor,
    embed_layer,
    logits_processor,
    max_new_tokens: int,
    eos_token_id: int,
    pad_token_id: int = 0,
    verbose: bool = False,
    tokenizer=None,
    temperature: float = 1.0,
    repetition_penalty: float = 1.2,
    top_p: float = 0.9,
    repetition_window: int = 5,
) -> List[int]:
    """
    KV-cache enabled greedy generation starting from inputs_embeds.
    
    This handles the case where we have soft tokens (continuous embeddings)
    as prefix, which can't use standard input_ids-based generation.
    
    Args:
        model: The language model (must support use_cache=True)
        inputs_embeds: [1, seq_len, hidden_size] initial embeddings
        embed_layer: Token embedding layer for converting generated IDs to embeds
        logits_processor: Constrains generation to valid tokens
        max_new_tokens: Maximum tokens to generate
        eos_token_id: Stop when this token is generated
        pad_token_id: Padding token ID
        verbose: Print each generated token
        tokenizer: For verbose mode token display
    
    Returns:
        generated_ids: List of generated token IDs
    """
    device = inputs_embeds.device
    generated = []
    past_key_values = None
    
    cur_embeds = inputs_embeds
    dummy_input_ids = torch.zeros(1, inputs_embeds.shape[1], dtype=torch.long, device=device)
    
    with torch.no_grad():
        outputs = model(
            inputs_embeds=cur_embeds,
            use_cache=True,
            return_dict=True,
        )
        logits = outputs.logits[:, -1, :]
        past_key_values = outputs.past_key_values
    
    logits = logits_processor(dummy_input_ids, logits)
    
    # Apply repetition penalty (only for recent consecutive tokens)
    logits = apply_repetition_penalty(logits, generated, repetition_penalty, repetition_window)
    
    if temperature == 1.0 and top_p == 1.0:
        # Greedy decoding
        next_token_id = torch.argmax(logits, dim=-1).item()
    else:
        # Sampling with temperature and top-p
        next_token_id = sample_with_temperature_and_top_p(logits, temperature, top_p)
    
    if verbose and tokenizer:
        next_token_str = tokenizer.decode([next_token_id])
        print(f"   step 1: generated '{next_token_str}' (id={next_token_id})")
    
    generated.append(next_token_id)
    
    if next_token_id == eos_token_id:
        return generated
    
    for step in range(1, max_new_tokens):
        new_token_embed = embed_layer(torch.tensor([[next_token_id]], device=device))
        
        with torch.no_grad():
            outputs = model(
                inputs_embeds=new_token_embed,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
            logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values
        
        dummy_input_ids = torch.cat([
            dummy_input_ids, 
            torch.tensor([[next_token_id]], device=device)
        ], dim=1)
        logits = logits_processor(dummy_input_ids, logits)
        
        # Apply repetition penalty (only for recent consecutive tokens)
        logits = apply_repetition_penalty(logits, generated, repetition_penalty, repetition_window)
        
        if temperature == 1.0 and top_p == 1.0:
            # Greedy decoding
            next_token_id = torch.argmax(logits, dim=-1).item()
        else:
            # Sampling with temperature and top-p
            next_token_id = sample_with_temperature_and_top_p(logits, temperature, top_p)
        
        if verbose and tokenizer:
            next_token_str = tokenizer.decode([next_token_id])
            print(f"   step {step+1}: generated '{next_token_str}' (id={next_token_id})")
        
        generated.append(next_token_id)
        
        if next_token_id == eos_token_id:
            break
    
    return generated


def extract_token_ids(token_str: str) -> List[int]:
    """Extract XCodec2 token IDs from string like '<|s_123|><|s_456|>...'"""
    return [int(m) for m in re.findall(r"<\|s_(\d+)\|>", token_str)]


def ids_to_token_string(ids: List[int]) -> str:
    """Convert token IDs back to string format."""
    return "".join([f"<|s_{i}|>" for i in ids])


class LaVocoModel(nn.Module):
    """
    LaVoco wrapper that combines:
    - Whisper encoder (frozen) for soft token extraction
    - XCodec2 (frozen) for audio encoding/decoding
    - Projection layer (trainable) to map Whisper → LLASA space
    - LLASA backbone (trainable) for sequence modeling
    """

    def __init__(
        self,
        llasa_path: str,
        whisper_model: str = "openai/whisper-small",
        xcodec2_model: str = "HKUSTAudio/xcodec2",
        freeze_whisper: bool = True,
        freeze_xcodec: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        
        print(f"📥 Loading LLASA from {llasa_path}...")
        self.llasa = AutoModelForCausalLM.from_pretrained(
            llasa_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        )
        self.hidden_size = self.llasa.config.hidden_size

        print(f"📥 Loading Whisper encoder from {whisper_model}...")
        whisper_full = WhisperModel.from_pretrained(
            whisper_model,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
        )
        self.whisper = whisper_full.encoder
        self.whisper_dim = self.whisper.config.d_model  # 768 for whisper-small
        del whisper_full

        print(f"📥 Loading XCodec2 from {xcodec2_model}...")
        from xcodec2.modeling_xcodec2 import XCodec2Model
        self.xcodec = XCodec2Model.from_pretrained(xcodec2_model, low_cpu_mem_usage=True)
        self.xcodec.eval()
        
        self.whisper_processor = WhisperFeatureExtractor.from_pretrained(whisper_model)
        
        print(f"📐 Creating projection layer: {self.whisper_dim} → {self.hidden_size}")
        self.projection = nn.Linear(self.whisper_dim, self.hidden_size)
        
        if freeze_whisper:
            print("🧊 Freezing Whisper encoder")
            for param in self.whisper.parameters():
                param.requires_grad = False
            self.whisper.eval()
        
        if freeze_xcodec:
            print("🧊 Freezing XCodec2")
            for param in self.xcodec.parameters():
                param.requires_grad = False
            self.xcodec.eval()
        
        self.u_start_id: Optional[int] = None
        self.u_end_id: Optional[int] = None
        self.g_start_id: Optional[int] = None
        self.g_end_id: Optional[int] = None
        self.pad_id: int = 0
        
        self.prefix_ids: Optional[torch.Tensor] = None
        self.middle_ids: Optional[torch.Tensor] = None
        
        self._whisper_model_id = whisper_model
        self._xcodec_model_id = xcodec2_model

    def save_pretrained(self, save_dir: str):
        """
        Save all components needed to reconstruct LaVocoModel.
        
        Saves:
        - llasa/ subfolder: LLASA backbone (HF format)
        - projection.pt: Projection layer weights
        - config.json: Model configuration (paths, special token IDs)
        """
        import json
        os.makedirs(save_dir, exist_ok=True)
        
        llasa_dir = os.path.join(save_dir, "llasa")
        self.llasa.save_pretrained(llasa_dir)
        print(f"✅ Saved LLASA backbone to {llasa_dir}")
        
        proj_path = os.path.join(save_dir, "projection.pt")
        torch.save(self.projection.state_dict(), proj_path)
        print(f"✅ Saved projection layer to {proj_path}")
        
        config = {
            "whisper_model": self._whisper_model_id,
            "xcodec_model": self._xcodec_model_id,
            "whisper_dim": self.whisper_dim,
            "hidden_size": self.hidden_size,
            "u_start_id": self.u_start_id,
            "u_end_id": self.u_end_id,
            "g_start_id": self.g_start_id,
            "g_end_id": self.g_end_id,
            "pad_id": self.pad_id,
            "instruction_prefix": "Convert ",
            "instruction_middle": " into speech using this speaker: ",
        }
        config_path = os.path.join(save_dir, "lavoco_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        print(f"✅ Saved config to {config_path}")
        
        print(f"\n📦 Model saved to {save_dir}")
        print(f"   To load: LaVocoModel.from_pretrained('{save_dir}')")

    def push_to_hub(
        self,
        repo_id: str,
        token: str,
        commit_message: str = "Upload LaVoco model",
        private: bool = False,
    ):
        """
        Push model to HuggingFace Hub.
        
        Uploads:
        - llasa/ subfolder as main model files
        - projection.pt
        - lavoco_config.json
        """
        import tempfile
        from huggingface_hub import HfApi, create_repo
        
        api = HfApi(token=token)
        
        try:
            create_repo(repo_id, exist_ok=True, private=private, token=token)
        except Exception as e:
            print(f"⚠️ Repo creation note: {e}")
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            self.save_pretrained(tmp_dir)
            
            api.upload_folder(
                folder_path=tmp_dir,
                repo_id=repo_id,
                repo_type="model",
                commit_message=commit_message,
            )
        
        print(f"✅ Pushed to https://huggingface.co/{repo_id}")

    @classmethod
    def from_pretrained(cls, load_dir_or_repo: str, device: str = "cuda", cache_dir: str = None):
        """
        Load a saved LaVocoModel from local directory or HuggingFace Hub.
        
        Args:
            load_dir_or_repo: Local directory or HuggingFace repo ID
            device: Device to load model on
            cache_dir: Cache directory for HF downloads
        
        Returns:
            Loaded LaVocoModel with all components
        """
        import json
        
        is_local = os.path.isdir(load_dir_or_repo)
        
        if is_local:
            config_path = os.path.join(load_dir_or_repo, "lavoco_config.json")
            if not os.path.exists(config_path):
                # Fall back to the pre-rename config filename
                config_path = os.path.join(load_dir_or_repo, "llasa_vc_config.json")
            proj_path = os.path.join(load_dir_or_repo, "projection.pt")
            llasa_path = os.path.join(load_dir_or_repo, "llasa")
        else:
            from huggingface_hub import hf_hub_download, snapshot_download
            print(f"📥 Downloading from HuggingFace: {load_dir_or_repo}")

            try:
                config_path = hf_hub_download(
                    repo_id=load_dir_or_repo,
                    filename="lavoco_config.json",
                    cache_dir=cache_dir,
                )
            except Exception:
                config_path = hf_hub_download(
                    repo_id=load_dir_or_repo,
                    filename="llasa_vc_config.json",
                    cache_dir=cache_dir,
                )
            proj_path = hf_hub_download(
                repo_id=load_dir_or_repo,
                filename="projection.pt",
                cache_dir=cache_dir,
            )
            llasa_path = snapshot_download(
                repo_id=load_dir_or_repo,
                allow_patterns=["llasa/*"],
                cache_dir=cache_dir,
            )
            llasa_path = os.path.join(llasa_path, "llasa")
        
        with open(config_path, "r") as f:
            config = json.load(f)
        
        model = cls(
            llasa_path=llasa_path,
            whisper_model=config["whisper_model"],
            xcodec2_model=config["xcodec_model"],
            device=device,
        )
        
        proj_state = torch.load(proj_path, map_location="cpu")
        model.projection.load_state_dict(proj_state)
        print(f"✅ Loaded projection layer")
        
        model.u_start_id = config.get("u_start_id")
        model.u_end_id = config.get("u_end_id")
        model.g_start_id = config["g_start_id"]
        model.g_end_id = config["g_end_id"]
        model.pad_id = config["pad_id"]
        
        return model

    def set_special_token_ids(self, tokenizer):
        """Set special token IDs and instruction text embeddings from tokenizer."""
        self.tokenizer = tokenizer
        self.u_start_id = tokenizer.convert_tokens_to_ids("<|SPEECH_UNDERSTANDING_START|>")
        self.u_end_id = tokenizer.convert_tokens_to_ids("<|SPEECH_UNDERSTANDING_END|>")
        self.g_start_id = tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
        self.g_end_id = tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_END|>")
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        
        prefix_text = "Convert "
        middle_text = " into speech using this speaker: "
        
        self.prefix_ids = tokenizer(prefix_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        self.middle_ids = tokenizer(middle_text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        
        # Build tokenizer-ID → XCodec2-code lookup table (avoids per-token string parsing)
        vocab = tokenizer.get_vocab()
        lookup = torch.zeros(len(vocab), dtype=torch.long)
        pat = re.compile(r"^<\|s_(\d+)\|>$")
        for token_str, token_id in vocab.items():
            m = pat.match(token_str)
            if m:
                lookup[token_id] = int(m.group(1))
        self.register_buffer("_tid_to_xcodec", lookup, persistent=False)

        print(f"✅ Special tokens: U_START={self.u_start_id}, U_END={self.u_end_id}, G_START={self.g_start_id}, G_END={self.g_end_id}")
        print(f"✅ Instruction prefix: '{prefix_text}' → {self.prefix_ids.shape[1]} tokens")
        print(f"✅ Instruction middle: '{middle_text}' → {self.middle_ids.shape[1]} tokens")
    
    def _tokenizer_ids_to_xcodec_codes(self, tokenizer_ids: torch.Tensor) -> torch.Tensor:
        """Convert LLASA tokenizer IDs back to raw XCodec2 codes (0-65535)."""
        lookup = self._tid_to_xcodec
        if lookup.device != tokenizer_ids.device:
            lookup = lookup.to(tokenizer_ids.device)
        return lookup[tokenizer_ids]

    def _compute_soft_tokens(
        self,
        seedvc_token_ids: torch.Tensor,
        seedvc_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Whisper soft tokens from Seed-VC XCodec2 tokenizer IDs.
        
        Args:
            seedvc_token_ids: [batch, max_seq_len] - padded LLASA tokenizer IDs for XCodec2 tokens
            seedvc_lengths: [batch] - actual lengths (unpadded)
        
        Returns:
            soft_tokens: [batch, max_whisper_frames, hidden_size] - projected embeddings
            soft_lengths: [batch] - actual frame counts per sample
        """
        device = seedvc_token_ids.device
        batch_size = seedvc_token_ids.shape[0]
        
        xcodec_codes = self._tokenizer_ids_to_xcodec_codes(seedvc_token_ids)
        
        xcodec_device = next(self.xcodec.parameters()).device
        
        with torch.no_grad():
            codes = xcodec_codes.unsqueeze(1).to(xcodec_device)
            wavs = self.xcodec.decode_code(codes)
            
            mel_list = []
            soft_frame_counts = []
            
            if len(wavs.shape) == 3:
                wavs = wavs.squeeze(1)
            
            for i in range(batch_size):
                num_tokens = min(seedvc_lengths[i].item(), 750)  # cap at 15s (750 tokens @ 50 tok/s)
                num_samples = int(num_tokens / XCODEC2_FRAME_RATE * 16000)
                num_samples = min(num_samples, wavs.shape[-1])
                wav_i = wavs[i, :num_samples].cpu().numpy()
                
                mel = self.whisper_processor(
                    wav_i,
                    sampling_rate=16000,
                    return_tensors="pt"
                ).input_features
                mel_list.append(mel)
                
                expected_frames = int(num_tokens)
                soft_frame_counts.append(expected_frames)
            
            mels = torch.cat(mel_list, dim=0).to(device)  # [batch, 80, 3000]
            whisper_out = self.whisper(mels).last_hidden_state  # [batch, 1500, whisper_dim]
        
        soft_tokens_full = self.projection(whisper_out)  # [batch, 1500, hidden_size]
        
        model_dtype = next(self.llasa.parameters()).dtype
        soft_tokens_full = soft_tokens_full.to(model_dtype)
        
        max_frames = max(soft_frame_counts)
        soft_tokens = torch.zeros(batch_size, max_frames, self.hidden_size, device=device, dtype=model_dtype)
        soft_lengths = torch.tensor(soft_frame_counts, device=device, dtype=torch.long)
        
        for i, n_frames in enumerate(soft_frame_counts):
            soft_tokens[i, :n_frames] = soft_tokens_full[i, :n_frames]
        
        return soft_tokens, soft_lengths

    def forward(
        self,
        ref_ids: torch.Tensor,
        ref_lengths: torch.Tensor,
        target_orig_ids: torch.Tensor,
        target_lengths: torch.Tensor,
        seedvc_ids: torch.Tensor,
        seedvc_lengths: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for training.
        
        Sequence: "Convert " + [soft_tokens] + " into speech using this speaker: " + [ref] + <G_START> + [target] + <G_END>
        Loss only on [target] + <G_END>
        """
        device = ref_ids.device
        batch_size = ref_ids.shape[0]
        
        soft_tokens, soft_lengths = self._compute_soft_tokens(seedvc_ids, seedvc_lengths)
        
        embed_layer = self.llasa.get_input_embeddings()
        
        prefix_emb = embed_layer(self.prefix_ids.to(device)).expand(batch_size, -1, -1)
        middle_emb = embed_layer(self.middle_ids.to(device)).expand(batch_size, -1, -1)
        u_start_emb = embed_layer(torch.full((batch_size, 1), self.u_start_id, device=device))
        u_end_emb = embed_layer(torch.full((batch_size, 1), self.u_end_id, device=device))
        g_start_emb = embed_layer(torch.full((batch_size, 1), self.g_start_id, device=device))
        g_end_emb = embed_layer(torch.full((batch_size, 1), self.g_end_id, device=device))
        
        prefix_len_fixed = self.prefix_ids.shape[1]
        middle_len_fixed = self.middle_ids.shape[1]
        
        ref_embeds = embed_layer(ref_ids)
        target_embeds = embed_layer(target_orig_ids)
        
        all_embeds = []
        all_labels = []
        all_lengths = []
        
        for i in range(batch_size):
            s_len = soft_lengths[i].item()
            r_len = ref_lengths[i].item()
            t_len = target_lengths[i].item()
            
            seq_embeds = torch.cat([
                prefix_emb[i],                    # "Convert " [prefix_len, H]
                soft_tokens[i, :s_len],           # [soft_tokens] [s_len, H]
                middle_emb[i],                    # " into speech using this speaker: " [middle_len, H]
                u_start_emb[i],                   # <|SPEECH_UNDERSTANDING_START|> [1, H]
                ref_embeds[i, :r_len],            # [ref] [r_len, H]
                u_end_emb[i],                     # <|SPEECH_UNDERSTANDING_END|> [1, H]
                g_start_emb[i],                   # <|SPEECH_GENERATION_START|> [1, H]
                target_embeds[i, :t_len],         # [target] [t_len, H]
                g_end_emb[i],                     # <|SPEECH_GENERATION_END|> [1, H]
            ], dim=0)
            
            context_len = prefix_len_fixed + s_len + middle_len_fixed + 1 + r_len + 1 + 1  # +3 for U_START, U_END, G_START
            target_labels = target_orig_ids[i, :t_len].clone()
            
            seq_labels = torch.cat([
                torch.full((context_len,), -100, device=device, dtype=torch.long),
                target_labels,
                torch.tensor([self.g_end_id], device=device, dtype=torch.long),
            ], dim=0)
            
            all_embeds.append(seq_embeds)
            all_labels.append(seq_labels)
            all_lengths.append(seq_embeds.shape[0])
        
        max_len = max(all_lengths)
        model_dtype = next(self.llasa.parameters()).dtype
        padded_embeds = torch.zeros(batch_size, max_len, self.hidden_size, device=device, dtype=model_dtype)
        padded_labels = torch.full((batch_size, max_len), -100, device=device, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        
        for i, (emb, lbl, length) in enumerate(zip(all_embeds, all_labels, all_lengths)):
            padded_embeds[i, :length] = emb.to(model_dtype)
            padded_labels[i, :length] = lbl
            attention_mask[i, :length] = 1
        
        outputs = self.llasa(
            inputs_embeds=padded_embeds,
            attention_mask=attention_mask,
            labels=padded_labels,
        )
        
        return outputs

    @torch.no_grad()
    def generate(
        self,
        wav_or_mel: np.ndarray,
        ref_ids: torch.Tensor,
        ref_length: int,
        max_new_tokens: int = 512,
        tokenizer=None,
        verbose: bool = False,
        debug: bool = False,
        temperature: float = 1.0,
        repetition_penalty: float = 1.2,
        top_p: float = 0.9,
        repetition_window: int = 5,
    ) -> List[int]:
        """
        Generate XCodec2 tokens given source audio and reference voice.
        
        Sequence: "Convert " + [soft_tokens] + " into speech using this speaker: " + [ref] + <G_START> → generate
        
        Uses custom greedy generation with KV-cache for efficiency.
        Constrains output to only valid XCodec2 speech tokens.
        
        Args:
            wav_or_mel: Source audio waveform (numpy array, 16kHz)
            ref_ids: [1, ref_len] Reference XCodec2 token IDs
            ref_length: Actual length of reference tokens
            max_new_tokens: Maximum tokens to generate
            tokenizer: Tokenizer for logits processor and verbose output
            verbose: Print each generated token
        
        Returns:
            List of generated XCodec2 token IDs
        """
        device = ref_ids.device
        
        model_dtype = next(self.llasa.parameters()).dtype
        
        mel = self.whisper_processor(wav_or_mel, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        whisper_out = self.whisper(mel).last_hidden_state
        
        audio_dur = len(wav_or_mel) / 16000
        num_frames = min(int(audio_dur * WHISPER_FRAME_RATE), 1500)
        soft_tokens = self.projection(whisper_out[:, :num_frames]).to(model_dtype)
        
        embed_layer = self.llasa.get_input_embeddings()
        
        prefix_emb = embed_layer(self.prefix_ids.to(device))
        middle_emb = embed_layer(self.middle_ids.to(device))
        u_start_emb = embed_layer(torch.tensor([[self.u_start_id]], device=device))
        u_end_emb = embed_layer(torch.tensor([[self.u_end_id]], device=device))
        g_start_emb = embed_layer(torch.tensor([[self.g_start_id]], device=device))
        
        ref_embeds = embed_layer(ref_ids[:, :ref_length])
        
        inputs_embeds = torch.cat([
            prefix_emb,
            soft_tokens,
            middle_emb,
            u_start_emb,
            ref_embeds,
            u_end_emb,
            g_start_emb,
        ], dim=1).to(model_dtype)
        
        if debug:
            print(f"\n[DEBUG generate()]")
            print(f"  prefix_emb: {prefix_emb.shape}")
            print(f"  soft_tokens: {soft_tokens.shape}")
            print(f"  middle_emb: {middle_emb.shape}")
            print(f"  u_start_emb: {u_start_emb.shape}")
            print(f"  ref_embeds: {ref_embeds.shape} (ref_length={ref_length})")
            print(f"  u_end_emb: {u_end_emb.shape}")
            print(f"  g_start_emb: {g_start_emb.shape}")
            print(f"  inputs_embeds total: {inputs_embeds.shape}")
            print(f"  max_new_tokens: {max_new_tokens}")
            print(f"  g_start_id={self.g_start_id}, g_end_id={self.g_end_id}")
        
        if tokenizer is not None:
            logits_processor = SpeechOnlyLogitsProcessor(tokenizer, self.g_end_id)
            
            generated = greedy_generate_with_embeds(
                model=self.llasa,
                inputs_embeds=inputs_embeds,
                embed_layer=embed_layer,
                logits_processor=logits_processor,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.g_end_id,
                pad_token_id=self.pad_id,
                verbose=verbose,
                tokenizer=tokenizer,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                top_p=top_p,
                repetition_window=repetition_window,
            )
            return generated
        else:
            outputs = self.llasa.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.pad_id,
                eos_token_id=self.g_end_id,
                do_sample=False,
            )
            return outputs[0].tolist()


class VCDataset(Dataset):
    """Dataset for LaVoco training."""

    def __init__(self, hf_dataset, tokenizer, split: str = "train", download_mode: str = None):
        self.tokenizer = tokenizer
        if isinstance(hf_dataset, str):
            print(f"📥 Loading dataset from {hf_dataset}...")
            
            # Always try with download_config to handle cache mismatches
            from datasets import DownloadConfig
            download_config = DownloadConfig(force_download=False, resume_download=True)
            
            try:
                # ADDED num_proc=1 to kill the 25 background processes
                ds_dict = load_dataset(hf_dataset, download_mode=download_mode, download_config=download_config, num_proc=1)
            except Exception as e:
                print(f"⚠️ Error loading dataset (cache mismatch): {e}")
                print(f"🔄 Retrying with verification_mode='no_checks' to bypass stale cache...")
                # ADDED num_proc=1 here as well
                ds_dict = load_dataset(hf_dataset, verification_mode="no_checks", num_proc=1)
            
            all_splits = []
            for split_name in ds_dict.keys():
                if split_name.startswith(split) or split == "all":
                    all_splits.append(ds_dict[split_name])
            if all_splits:
                self.ds = concatenate_datasets(all_splits)
            else:
                self.ds = ds_dict[list(ds_dict.keys())[0]]
            print(f"✅ Loaded {len(self.ds)} samples")
        else:
            self.ds = hf_dataset

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx) -> Dict[str, Any]:
        item = self.ds[idx]
        
        ref_ids = self.tokenizer(item["ref_xcodec2"], add_special_tokens=False)["input_ids"]
        target_orig_ids = self.tokenizer(item["target_xcodec2_orig"], add_special_tokens=False)["input_ids"]
        seedvc_ids = self.tokenizer(item["target_xcodec2_seedvc"], add_special_tokens=False)["input_ids"]
        
        return {
            "id": item.get("id", f"sample_{idx}"),
            "ref_ids": torch.tensor(ref_ids, dtype=torch.long),
            "target_orig_ids": torch.tensor(target_orig_ids, dtype=torch.long),
            "seedvc_ids": torch.tensor(seedvc_ids, dtype=torch.long),
        }

@dataclass
class VCCollator:
    """Collator that pads sequences and tracks lengths."""
    
    pad_id: int  # Should be tokenizer.pad_token_id

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        ref_ids = [b["ref_ids"] for b in batch]
        target_orig_ids = [b["target_orig_ids"] for b in batch]
        seedvc_ids = [b["seedvc_ids"] for b in batch]
        
        ref_lengths = torch.tensor([len(x) for x in ref_ids], dtype=torch.long)
        target_lengths = torch.tensor([len(x) for x in target_orig_ids], dtype=torch.long)
        seedvc_lengths = torch.tensor([len(x) for x in seedvc_ids], dtype=torch.long)
        
        def pad_sequences(seqs, pad_val):
            max_len = max(len(s) for s in seqs)
            padded = torch.full((len(seqs), max_len), pad_val, dtype=torch.long)
            for i, s in enumerate(seqs):
                padded[i, :len(s)] = s
            return padded
        
        return {
            "ref_ids": pad_sequences(ref_ids, self.pad_id),
            "ref_lengths": ref_lengths,
            "target_orig_ids": pad_sequences(target_orig_ids, self.pad_id),
            "target_lengths": target_lengths,
            "seedvc_ids": pad_sequences(seedvc_ids, self.pad_id),
            "seedvc_lengths": seedvc_lengths,
        }


class VCModelWrapper(nn.Module):
    """Wrapper to make LaVocoModel compatible with Trainer."""

    def __init__(self, model: LaVocoModel):
        super().__init__()
        self.model = model

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Forward gradient checkpointing to the LLASA backbone."""
        self.model.llasa.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )
        print("✅ Gradient checkpointing enabled on LLASA backbone (use_reentrant=False)")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing on the LLASA backbone."""
        self.model.llasa.gradient_checkpointing_disable()

    def forward(self, ref_ids, ref_lengths, target_orig_ids, target_lengths, seedvc_ids, seedvc_lengths, **kwargs):
        outputs = self.model(
            ref_ids=ref_ids,
            ref_lengths=ref_lengths,
            target_orig_ids=target_orig_ids,
            target_lengths=target_lengths,
            seedvc_ids=seedvc_ids,
            seedvc_lengths=seedvc_lengths,
        )
        
        # Debug: Print outputs structure during eval (first batch only)
        if not self.training and not hasattr(self, '_logged_eval_outputs'):
            self._logged_eval_outputs = True
            print(f"\n[DEBUG] Eval forward pass:")
            print(f"  outputs type: {type(outputs)}")
            print(f"  outputs keys: {outputs.keys() if hasattr(outputs, 'keys') else 'N/A'}")
            print(f"  has loss attr: {hasattr(outputs, 'loss')}")
            if hasattr(outputs, 'loss'):
                print(f"  loss value: {outputs.loss}")
                print(f"  loss is None: {outputs.loss is None}")
        
        # Return outputs - Trainer should extract .loss attribute
        return outputs


def run_preflight_checks(
    model: LaVocoModel,
    dataset: VCDataset,
    collator: VCCollator,
    num_samples: int = 2,
    device: str = "cuda",
) -> bool:
    """
    Run preflight checks to verify model can do forward/backward pass.
    
    Returns True if all checks pass, raises exception otherwise.
    """
    print(f"\n{'='*60}")
    print("🔍 PREFLIGHT CHECKS")
    print(f"{'='*60}")
    
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()
    
    print(f"\n1️⃣  Checking model parameters...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    print(f"   Frozen: {frozen_params:,} ({frozen_params/total_params*100:.1f}%)")
    
    if trainable_params == 0:
        raise ValueError("❌ CRITICAL: No trainable parameters!")
    print("   ✅ Parameters OK")
    
    print(f"\n2️⃣  Checking special token IDs and instruction embeddings...")
    for name, tid in [
        ("U_START", model.u_start_id),
        ("U_END", model.u_end_id),
        ("G_START", model.g_start_id),
        ("G_END", model.g_end_id),
        ("PAD", model.pad_id),
    ]:
        if tid is None:
            raise ValueError(f"❌ CRITICAL: {name} token ID is None!")
        print(f"   {name}: {tid}")
    
    if model.prefix_ids is None or model.middle_ids is None:
        raise ValueError("❌ CRITICAL: Instruction embeddings not set!")
    print(f"   Instruction prefix: {model.prefix_ids.shape[1]} tokens")
    print(f"   Instruction middle: {model.middle_ids.shape[1]} tokens")
    print("   ✅ Special tokens and instructions OK")
    
    print(f"\n3️⃣  Loading {num_samples} samples for forward pass test...")
    samples = [dataset[i] for i in range(min(num_samples, len(dataset)))]
    batch = collator(samples)
    
    for k, v in batch.items():
        batch[k] = v.to(device)
        print(f"   {k}: shape={v.shape}, dtype={v.dtype}")
    
    print(f"\n4️⃣  Running forward pass...")
    try:
        outputs = model(
            ref_ids=batch["ref_ids"],
            ref_lengths=batch["ref_lengths"],
            target_orig_ids=batch["target_orig_ids"],
            target_lengths=batch["target_lengths"],
            seedvc_ids=batch["seedvc_ids"],
            seedvc_lengths=batch["seedvc_lengths"],
        )
        loss = outputs.loss
        print(f"   Loss: {loss.item():.4f}")
        
        if torch.isnan(loss):
            raise ValueError("❌ CRITICAL: Loss is NaN!")
        if torch.isinf(loss):
            raise ValueError("❌ CRITICAL: Loss is Inf!")
        print("   ✅ Forward pass OK")
    except Exception as e:
        print(f"   ❌ Forward pass FAILED: {e}")
        raise
    
    print(f"\n5️⃣  Running backward pass...")
    try:
        loss.backward()
        
        grad_norms = []
        nan_grads = []
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                grad_norms.append(grad_norm)
                if torch.isnan(param.grad).any():
                    nan_grads.append(name)
        
        if nan_grads:
            raise ValueError(f"❌ CRITICAL: NaN gradients in {nan_grads[:5]}")
        
        avg_grad_norm = sum(grad_norms) / len(grad_norms) if grad_norms else 0
        max_grad_norm = max(grad_norms) if grad_norms else 0
        print(f"   Avg gradient norm: {avg_grad_norm:.4f}")
        print(f"   Max gradient norm: {max_grad_norm:.4f}")
        print("   ✅ Backward pass OK")
    except Exception as e:
        print(f"   ❌ Backward pass FAILED: {e}")
        raise
    
    model.zero_grad()
    
    print(f"\n6️⃣  Testing XCodec2 encode/decode round-trip...")
    try:
        with torch.no_grad():
            test_tokenizer_ids = batch["seedvc_ids"][0:1, :50]
            test_xcodec_codes = model._tokenizer_ids_to_xcodec_codes(test_tokenizer_ids)
            test_xcodec_codes = test_xcodec_codes.unsqueeze(1)
            xcodec_device = next(model.xcodec.parameters()).device
            test_xcodec_codes = test_xcodec_codes.to(xcodec_device)
            
            max_idx = test_xcodec_codes.max().item()
            min_idx = test_xcodec_codes.min().item()
            print(f"   Test XCodec2 codes range: [{min_idx}, {max_idx}]")
            
            wav = model.xcodec.decode_code(test_xcodec_codes)
            print(f"   Decoded {test_xcodec_codes.shape[-1]} tokens → {wav.shape} samples")
            
            if len(wav.shape) == 3:
                wav_for_encode = wav.squeeze(1)
            else:
                wav_for_encode = wav
            
            re_encoded = model.xcodec.encode_code(input_waveform=wav_for_encode)
            print(f"   Re-encoded → {re_encoded.shape}")
        print("   ✅ XCodec2 OK")
    except Exception as e:
        print(f"   ❌ XCodec2 FAILED: {e}")
        raise
    
    print(f"\n7️⃣  Testing Whisper encoding...")
    try:
        with torch.no_grad():
            if len(wav.shape) == 3:
                test_wav = wav[0, 0, :].cpu().numpy()
            else:
                test_wav = wav[0, :].cpu().numpy()
            mel = model.whisper_processor(test_wav, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            whisper_out = model.whisper(mel).last_hidden_state
            print(f"   Whisper output: {whisper_out.shape}")
            
            projected = model.projection(whisper_out)
            print(f"   Projected: {projected.shape}")
        print("   ✅ Whisper + Projection OK")
    except Exception as e:
        print(f"   ❌ Whisper FAILED: {e}")
        raise
    
    print(f"\n{'='*60}")
    print("✅ ALL PREFLIGHT CHECKS PASSED!")
    print(f"{'='*60}\n")
    
    return True


class GradientMonitoringCallback(TrainerCallback):
    """Monitor gradients for NaN/Inf and log eval loss."""
    
    def __init__(self, log_steps: int = 50):
        self.log_steps = log_steps
    
    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if logs is None:
            return control
        
        # Log training loss
        loss = logs.get('loss')
        if loss is not None:
            if not (loss == loss):  # NaN check
                print(f"\n❌ NaN loss at step {state.global_step}!")
                control.should_training_stop = True
            elif abs(loss) == float('inf'):
                print(f"\n❌ Inf loss at step {state.global_step}!")
                control.should_training_stop = True
        
        # Log eval loss explicitly
        eval_loss = logs.get('eval_loss')
        if eval_loss is not None:
            print(f"📊 Evaluation at step {state.global_step}: eval_loss={eval_loss:.4f}")
        
        return control


class EvalLossCallback(TrainerCallback):
    """Compute and log eval_loss explicitly since Trainer doesn't do it for custom models."""
    
    def __init__(self, eval_dataset, collator, tokenizer):
        self.eval_dataset = eval_dataset
        self.collator = collator
        self.tokenizer = tokenizer
        self.rank = int(os.environ.get('RANK', 0))
        # Check torch.distributed if available
        try:
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                self.rank = torch.distributed.get_rank()
        except:
            pass
    
    def on_evaluate(self, args, state, control, model=None, **kwargs):
        """Compute eval_loss manually and log to wandb."""
        if self.rank != 0 or model is None or self.eval_dataset is None:
            return control
        
        device = next(model.parameters()).device
        model.eval()
        
        # Sample a subset to compute loss (for speed)
        num_samples = min(50, len(self.eval_dataset))
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for i in range(0, num_samples, args.per_device_eval_batch_size):
                batch_indices = range(i, min(i + args.per_device_eval_batch_size, num_samples))
                samples = [self.eval_dataset[j] for j in batch_indices]
                batch = self.collator(samples)
                
                # Move to device
                batch = {k: v.to(device) for k, v in batch.items()}
                
                # Forward pass - use the wrapper's forward method
                # The wrapper handles the argument unpacking
                try:
                    # Check if model is DDP wrapped
                    if hasattr(model, 'module'):
                        outputs = model.module(**batch)
                    else:
                        outputs = model(**batch)
                except Exception as e:
                    print(f"⚠️ Error in eval forward pass: {e}")
                    continue
                
                if hasattr(outputs, 'loss') and outputs.loss is not None:
                    total_loss += outputs.loss.item()
                    num_batches += 1
        
        if num_batches > 0:
            avg_loss = total_loss / num_batches
            print(f"📊 Computed eval_loss: {avg_loss:.4f} (from {num_batches} batches)")
            
            # Log to wandb
            if wandb.run is not None:
                wandb.log({
                    "eval/loss": avg_loss,
                    "eval_loss": avg_loss,  # Also log as eval_loss for compatibility
                    "step": state.global_step,
                })
        
        model.train()
        return control


class OptimizerSyncCallback(TrainerCallback):
    """Save optimizer + scheduler state to persistent storage every N evals.
    Optionally load optimizer state on training start."""

    def __init__(self, save_dir, save_every_n_evals=5, load_path=None):
        self.save_dir = save_dir
        self.save_every_n_evals = save_every_n_evals
        self.load_path = load_path
        self.eval_count = 0
        self.loaded = False
        self.rank = int(os.environ.get('RANK', 0))

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if self.load_path and not self.loaded and optimizer is not None:
            opt_path = os.path.join(self.load_path, "optimizer.pt")
            if os.path.exists(opt_path):
                opt_state = torch.load(opt_path, map_location="cpu")
                optimizer.load_state_dict(opt_state)
                del opt_state
                gc.collect()
                print(f"✅ Loaded optimizer state from {opt_path}")
            sched_path = os.path.join(self.load_path, "scheduler.pt")
            if os.path.exists(sched_path) and lr_scheduler is not None:
                sched_state = torch.load(sched_path, map_location="cpu")
                lr_scheduler.load_state_dict(sched_state)
                del sched_state
                print(f"✅ Loaded scheduler state from {sched_path}")
            self.loaded = True
        return control

    def on_evaluate(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        self.eval_count += 1
        if self.eval_count % self.save_every_n_evals == 0 and optimizer is not None and self.rank == 0:
            import subprocess
            # Save to local scratch first (fast), then rsync to persistent storage
            local_tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "optimizer_sync")
            os.makedirs(local_tmp, exist_ok=True)
            torch.save(optimizer.state_dict(), os.path.join(local_tmp, "optimizer.pt"))
            if lr_scheduler is not None:
                torch.save(lr_scheduler.state_dict(), os.path.join(local_tmp, "scheduler.pt"))
            state.save_to_json(os.path.join(local_tmp, "trainer_state.json"))
            # rsync to persistent dir in background (doesn't block training)
            os.makedirs(self.save_dir, exist_ok=True)
            subprocess.Popen(
                ["rsync", "-a", local_tmp + "/", self.save_dir + "/"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            print(f"💾 Syncing optimizer to {self.save_dir} (eval #{self.eval_count}, step {state.global_step})")
        return control


class HuggingFaceUploadCallback(TrainerCallback):
    """Upload model to HuggingFace after each evaluation."""
    
    def __init__(
        self,
        model: LaVocoModel,
        tokenizer,
        repo_id: str,
        hf_token: str,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.repo_id = repo_id
        self.hf_token = hf_token
        # Get rank for multi-GPU training (only upload from rank 0)
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        # Also check torch.distributed if available
        try:
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                self.rank = torch.distributed.get_rank()
                self.local_rank = torch.distributed.get_rank() % torch.cuda.device_count()
        except:
            pass
        self._repo_created = False
    
    def _ensure_repo(self):
        if self._repo_created:
            return
        try:
            from huggingface_hub import create_repo
            create_repo(self.repo_id, exist_ok=True, token=self.hf_token)
            self._repo_created = True
        except Exception as e:
            print(f"⚠️ Could not create repo {self.repo_id}: {e}")
    
    def on_evaluate(self, args, state, control, **kwargs):
        if self.rank != 0:
            return control
        
        try:
            self._ensure_repo()
            
            eval_loss = None
            if state.log_history:
                for log in reversed(state.log_history):
                    if 'eval_loss' in log:
                        eval_loss = log['eval_loss']
                        break
            
            loss_str = f"{eval_loss:.4f}" if eval_loss else "N/A"
            
            print(f"\n📤 Uploading to HuggingFace: {self.repo_id} (step {state.global_step}, loss={loss_str})...")
            
            self.model.push_to_hub(
                self.repo_id,
                token=self.hf_token,
                commit_message=f"Step {state.global_step}, eval_loss={loss_str}",
            )
            
            self.tokenizer.push_to_hub(
                self.repo_id,
                token=self.hf_token,
            )
            
            print(f"✅ Uploaded to https://huggingface.co/{self.repo_id}")
            
        except Exception as e:
            print(f"⚠️ HF upload failed (non-fatal): {e}")
        
        return control


class AudioLoggingCallback(TrainerCallback):
    """Log generated audio samples to W&B during evaluation."""
    
    def __init__(
        self,
        model: LaVocoModel,
        val_dataset: VCDataset,
        tokenizer,
        num_samples: int = 3,
        max_new_tokens: int = 256,
    ):
        self.model = model
        self.val_dataset = val_dataset
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        # Get rank for multi-GPU training (only run on rank 0)
        self.rank = int(os.environ.get('RANK', 0))
        # Also check torch.distributed if available
        try:
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                self.rank = torch.distributed.get_rank()
        except:
            pass
    
    def on_evaluate(self, args, state, control, **kwargs):
        if self.rank != 0:
            return control
        
        device = next(self.model.parameters()).device
        self.model.eval()
        
        logs = {}
        num_samples = min(self.num_samples, len(self.val_dataset))
        
        for i in range(num_samples):
            try:
                sample = self.val_dataset[i]
                
                ref_ids = sample["ref_ids"].unsqueeze(0).to(device)
                ref_length = len(sample["ref_ids"])
                seedvc_ids = sample["seedvc_ids"].unsqueeze(0).to(device)
                seedvc_length = len(sample["seedvc_ids"])
                target_ids = sample["target_orig_ids"]
                
                # ✅ VERIFY: target_ids are ONLY used for comparison, NEVER passed to model.generate()
                # This ensures we're truly testing generation, not leaking ground truth
                
                with torch.no_grad():
                    xcodec_codes = self.model._tokenizer_ids_to_xcodec_codes(seedvc_ids)
                    codes = xcodec_codes.unsqueeze(1)
                    xcodec_device = next(self.model.xcodec.parameters()).device
                    codes = codes.to(xcodec_device)
                    wav = self.model.xcodec.decode_code(codes)
                    if len(wav.shape) == 3:
                        wav = wav.squeeze(1)
                    num_samples_audio = int(seedvc_length / XCODEC2_FRAME_RATE * 16000)
                    num_samples_audio = min(num_samples_audio, wav.shape[-1])
                    wav_np = wav[0, :num_samples_audio].cpu().numpy()
                
                # Debug: Log input details
                first_ref_tokens = self.tokenizer.convert_ids_to_tokens(ref_ids[0, :5].cpu().tolist())
                print(f"   [Training Callback] Sample {i}:")
                print(f"     wav_np: shape={wav_np.shape}, dtype={wav_np.dtype}")
                print(f"     ref_ids: shape={ref_ids.shape}, first 5 tokens={first_ref_tokens}")
                print(f"     ref_length={ref_length}, max_new_tokens={self.max_new_tokens}")
                
                generated_token_ids = self.model.generate(
                    wav_np,
                    ref_ids,
                    ref_length,
                    max_new_tokens=self.max_new_tokens,
                    tokenizer=self.tokenizer,
                )
                
                gen_xcodec_ids = []
                for tid in generated_token_ids:
                    token = self.tokenizer.convert_ids_to_tokens(tid)
                    if token and token.startswith("<|s_") and token.endswith("|>"):
                        try:
                            gen_xcodec_ids.append(int(token[4:-2]))
                        except ValueError:
                            pass
                
                if gen_xcodec_ids:
                    with torch.no_grad():
                        xcodec_device = next(self.model.xcodec.parameters()).device
                        codes = torch.tensor(gen_xcodec_ids, device=xcodec_device).unsqueeze(0).unsqueeze(0)
                        gen_wav = self.model.xcodec.decode_code(codes)
                        if len(gen_wav.shape) == 3:
                            gen_wav = gen_wav[0, 0, :].cpu().numpy()
                        else:
                            gen_wav = gen_wav[0, :].cpu().numpy()
                    
                    logs[f"inference/sample_{i}_generated"] = wandb.Audio(
                        gen_wav, sample_rate=16000, caption=f"Generated ({len(gen_xcodec_ids)} tokens)"
                    )
                
                with torch.no_grad():
                    target_codes = self.model._tokenizer_ids_to_xcodec_codes(target_ids.unsqueeze(0))
                    xcodec_device = next(self.model.xcodec.parameters()).device
                    codes = target_codes.unsqueeze(1).to(xcodec_device)
                    target_wav = self.model.xcodec.decode_code(codes)
                    if len(target_wav.shape) == 3:
                        target_wav = target_wav[0, 0, :].cpu().numpy()
                    else:
                        target_wav = target_wav[0, :].cpu().numpy()
                
                logs[f"inference/sample_{i}_target"] = wandb.Audio(
                    target_wav, sample_rate=16000, caption=f"Target ({len(target_ids)} tokens)"
                )
                
                logs[f"inference/sample_{i}_input_seedvc"] = wandb.Audio(
                    wav_np, sample_rate=16000, caption=f"Input Seed-VC ({seedvc_length} tokens)"
                )

                with torch.no_grad():
                    xcodec_codes_ref = self.model._tokenizer_ids_to_xcodec_codes(ref_ids[:, :ref_length])
                    codes_ref = xcodec_codes_ref.unsqueeze(1)
                    xcodec_device = next(self.model.xcodec.parameters()).device
                    codes_ref = codes_ref.to(xcodec_device)
                    ref_wav = self.model.xcodec.decode_code(codes_ref)
                    if len(ref_wav.shape) == 3:
                        ref_wav = ref_wav[0, 0, :].cpu().numpy()
                    else:
                        ref_wav = ref_wav[0, :].cpu().numpy()

                logs[f"inference/sample_{i}_reference"] = wandb.Audio(
                    ref_wav, sample_rate=16000, caption=f"Reference speaker ({ref_length} tokens)"
                )
                
                # Debug: Print token statistics
                print(f"   Sample {i}: Generated {len(gen_xcodec_ids)} tokens, " +
                      f"Target {len(target_ids)} tokens, " +
                      f"Input (Seed-VC) {seedvc_length} tokens")
                
            except Exception as e:
                print(f"⚠️ Error logging sample {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if logs:
            logs["step"] = state.global_step
            wandb.log(logs)
            print(f"✅ Logged {len(logs)} audio samples to W&B")
        
        self.model.train()
        return control


def main():
    parser = argparse.ArgumentParser(description="Train LaVoco")
    parser.add_argument("--dataset", type=str, nargs="+", default=None,
                        help="One or more HuggingFace dataset paths (space-separated). All are concatenated for training.")
    parser.add_argument("--llasa_model", type=str, default="HKUSTAudio/Llasa-1B", help="LLASA model path")
    parser.add_argument("--output_dir", type=str, default="./lavoco_output", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, help="Gradient accumulation")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--eval_steps", type=int, default=500, help="Evaluation interval")
    parser.add_argument("--save_steps", type=int, default=500, help="Checkpoint interval")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Warmup ratio")
    parser.add_argument("--max_eval_samples", type=int, default=100, help="Max eval samples")
    parser.add_argument("--wandb_project", type=str, default="lavoco", help="W&B project")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name")
    parser.add_argument("--wandb_token", type=str, default=None, help="Weights & Biases API token (or set WANDB_API_KEY env var)")
    parser.add_argument("--hf_token", type=str, default=None, help="HuggingFace token")
    parser.add_argument("--inference_samples", type=int, default=3, help="Samples for inference logging")
    parser.add_argument("--init_only", action="store_true", help="Initialize model, run preflight checks, save, and exit (no training)")
    parser.add_argument("--preflight_samples", type=int, default=2, help="Number of samples for preflight forward pass")
    parser.add_argument("--skip_preflight", action="store_true", help="Skip preflight checks (faster but riskier)")
    parser.add_argument("--push_to_hub", action="store_true", help="Push model to HuggingFace Hub after training/init")
    parser.add_argument("--hub_target_repo", type=str, default=None, help="HuggingFace repo to push to (e.g., 'username/lavoco-v1')")
    parser.add_argument("--auto_upload_eval", action="store_true", help="Auto-upload to HF after each evaluation")
    parser.add_argument("--cache_dir", type=str, default=None, help="Cache directory for HuggingFace downloads")
    parser.add_argument("--skip_steps", type=int, default=0,
                        help="Skip first N steps of data (N * effective_batch_size samples)")
    parser.add_argument("--run_from_optimizer", type=str, default=None,
                        help="Path to checkpoint dir containing optimizer.pt/scheduler.pt to resume optimizer state from")
    parser.add_argument("--optimizer_save_dir", type=str, default=None,
                        help="Persistent dir to save optimizer state every N evals")
    parser.add_argument("--optimizer_save_every", type=int, default=5,
                        help="Save optimizer to persistent dir every N evaluations (default: 5)")
    args = parser.parse_args()
    
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
        os.environ["HF_HOME"] = args.cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = args.cache_dir
        os.environ["TRANSFORMERS_CACHE"] = args.cache_dir
        print(f"📁 Using cache directory: {args.cache_dir}")
    
    if not args.init_only and args.dataset is None:
        parser.error("--dataset is required unless --init_only is set")

    # Get rank early for multi-GPU coordination
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    
    # Check if running under accelerate
    is_accelerate = os.environ.get('ACCELERATE_USE_CPU', 'false').lower() == 'true' or \
                    os.environ.get('ACCELERATE_USE_DEEPSPEED', 'false').lower() == 'true' or \
                    'ACCELERATE_CONFIG_FILE' in os.environ or \
                    world_size > 1
    
    if is_accelerate:
        print(f"🚀 Running under Accelerate: {world_size} process(es), rank {rank}, local_rank {local_rank}")
    
    if args.init_only:
        print(f"\n{'='*60}")
        print("🎯 INIT-ONLY MODE")
        print(f"{'='*60}")
        print("Will: Load model → Run preflight checks → Save → Exit")
        print("No training will be performed.\n")
    else:
        # Initialize Weights & Biases before training starts (only on rank 0)
        if rank == 0:
            # Provide your own entity and key via --wandb_token or the
            # WANDB_ENTITY / WANDB_API_KEY environment variables.
            wandb_token = args.wandb_token or os.environ.get('WANDB_API_KEY')
            if wandb_token:
                wandb.login(key=wandb_token)
                print("✅ Logged in to Weights & Biases")
            
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or f"lavoco_{time.strftime('%Y%m%d_%H%M%S')}",
                config=vars(args),
            )
        else:
            # Other ranks: disable wandb
            os.environ['WANDB_MODE'] = 'disabled'
    
    print(f"\n{'='*60}")
    print("🎤 LaVoco " + ("Initialization" if args.init_only else "Training"))
    print(f"{'='*60}\n")
    
    print("📥 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.llasa_model, token=args.hf_token)
    
    special_tokens = [
        "<|SPEECH_GENERATION_START|>",
        "<|SPEECH_GENERATION_END|>",
    ]
    existing_special = tokenizer.additional_special_tokens or []
    new_special = [t for t in special_tokens if t not in tokenizer.get_vocab()]
    if new_special:
        tokenizer.add_special_tokens({"additional_special_tokens": existing_special + new_special})
        print(f"✅ Added {len(new_special)} special tokens")
    
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({"pad_token": "<|PAD|>"})
        print("✅ Added pad token")
    
    print("\n📥 Loading model...")
    
    is_lavoco_checkpoint = False
    try:
        from huggingface_hub import hf_hub_download
        try:
            config_path = hf_hub_download(
                repo_id=args.llasa_model,
                filename="lavoco_config.json",
                cache_dir=args.cache_dir,
            )
        except Exception:
            config_path = hf_hub_download(
                repo_id=args.llasa_model,
                filename="llasa_vc_config.json",
                cache_dir=args.cache_dir,
            )
        is_lavoco_checkpoint = True
        print(f"✅ Detected LaVoco checkpoint format")
    except Exception:
        pass
    
    # For accelerate: load on CPU, let Trainer/accelerate handle device placement
    # For single GPU: use device parameter as before
    if is_accelerate:
        device_for_loading = "cpu"  # Load on CPU, Trainer/accelerate will move to GPU
        print(f"📱 Model will be loaded on CPU (Accelerate will handle device placement)")
    else:
        device_for_loading = "cuda" if torch.cuda.is_available() else "cpu"
    
    if is_lavoco_checkpoint:
        model = LaVocoModel.from_pretrained(
            args.llasa_model,
            device=device_for_loading,
            cache_dir=args.cache_dir,
        )
        model.set_special_token_ids(tokenizer)
    else:
        model = LaVocoModel(
            llasa_path=args.llasa_model,
            device=device_for_loading,
        )
        
        if len(tokenizer) > model.llasa.get_input_embeddings().weight.shape[0]:
            model.llasa.resize_token_embeddings(len(tokenizer))
            print(f"✅ Resized embeddings to {len(tokenizer)}")
        
        model.set_special_token_ids(tokenizer)
    
    collator = VCCollator(pad_id=tokenizer.pad_token_id or 0)
    
    if args.init_only:
        print("\n🎯 INIT-ONLY MODE: Loading minimal dataset for preflight checks...")
        
        if args.dataset:
            train_dataset = VCDataset(args.dataset[0], tokenizer, split="train")
            print(f"✅ Loaded {len(train_dataset)} samples from {args.dataset[0]}")
        else:
            print("⚠️  No dataset provided. Creating synthetic test data for preflight...")
            dummy_samples = []
            for i in range(args.preflight_samples):
                dummy_samples.append({
                    "id": f"synthetic_{i}",
                    "ref_xcodec2": "".join([f"<|s_{j}|>" for j in range(50)]),
                    "target_xcodec2_orig": "".join([f"<|s_{j+100}|>" for j in range(100)]),
                    "target_xcodec2_seedvc": "".join([f"<|s_{j+200}|>" for j in range(100)]),
                })
            from datasets import Dataset as HFDataset
            train_dataset = VCDataset(HFDataset.from_list(dummy_samples), tokenizer)
            print(f"✅ Created {len(train_dataset)} synthetic samples")
        
        if not args.skip_preflight:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            run_preflight_checks(
                model=model,
                dataset=train_dataset,
                collator=collator,
                num_samples=args.preflight_samples,
                device=device,
            )
        else:
            print("⏭️  Skipping preflight checks (--skip_preflight)")
        
        print("\n💾 Saving initialized model...")
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        
        if args.push_to_hub and args.hub_target_repo:
            print(f"\n📤 Uploading to HuggingFace: {args.hub_target_repo}...")
            model.push_to_hub(
                args.hub_target_repo,
                token=args.hf_token,
                commit_message="Initial model (init_only)",
            )
            tokenizer.push_to_hub(args.hub_target_repo, token=args.hf_token)
            print(f"✅ Uploaded to https://huggingface.co/{args.hub_target_repo}")
        
        print(f"\n{'='*60}")
        print("✅ INIT-ONLY COMPLETE!")
        print(f"{'='*60}")
        print(f"Model saved to: {args.output_dir}")
        if args.push_to_hub and args.hub_target_repo:
            print(f"Model uploaded to: https://huggingface.co/{args.hub_target_repo}")
        print(f"\nTo train, run:")
        print(f"  python train_vc.py --dataset YOUR_DATASET --llasa_model {args.output_dir}/llasa ...")
        print(f"\nTo load for inference:")
        print(f"  model = LaVocoModel.from_pretrained('{args.output_dir}')")
        print(f"\n🚪 Exiting (no training performed)")
        return
    
    # Load and concatenate all datasets
    def _load_all_datasets(dataset_paths, tokenizer_obj):
        """Load one or more HF datasets and concatenate into a single VCDataset."""
        all_ds = []
        for ds_path in dataset_paths:
            print(f"  📥 Loading: {ds_path}")
            ds = VCDataset(ds_path, tokenizer_obj, split="train")
            all_ds.append(ds)
            print(f"     -> {len(ds)} samples")
        if len(all_ds) == 1:
            return all_ds[0]
        # Concatenate underlying arrow datasets, wrap in VCDataset
        combined = concatenate_datasets([d.ds for d in all_ds])
        merged = VCDataset(combined, tokenizer_obj)
        print(f"  ✅ Combined: {len(merged)} total samples from {len(all_ds)} datasets")
        return merged

    # Synchronize dataset loading: rank 0 downloads/prepares first, then others use cache.
    # We use a file-lock instead of torch.distributed.barrier() because the process
    # group is not initialized yet (accelerate/Trainer does that later).
    dataset_list = args.dataset  # already a list from nargs="+"
    print(f"\n📥 Loading {len(dataset_list)} dataset(s)...")
    if world_size > 1:
        lock_file = os.path.join(args.output_dir or "/tmp", f".dataset_ready_{os.environ.get('SLURM_JOB_ID', 'local')}")
        os.makedirs(os.path.dirname(lock_file), exist_ok=True)
        if rank == 0:
            print("[Rank 0] Loading and preparing datasets...")
            train_dataset = _load_all_datasets(dataset_list, tokenizer)
            with open(lock_file, "w") as f:
                f.write("ready")
            print(f"✅ [Rank 0] Dataset ready, signaled other ranks")
        else:
            print(f"⏳ [Rank {rank}] Waiting for rank 0 to prepare dataset...")
            while not os.path.exists(lock_file):
                time.sleep(2)
            print(f"📥 [Rank {rank}] Loading datasets from cache...")
            train_dataset = _load_all_datasets(dataset_list, tokenizer)
    else:
        train_dataset = _load_all_datasets(dataset_list, tokenizer)
    gc.collect()

    eval_size = min(args.max_eval_samples, int(len(train_dataset) * 0.05))
    if eval_size > 0:
        indices = list(range(len(train_dataset)))
        eval_indices = indices[:eval_size]
        train_indices = indices[eval_size:]

        from datasets import Dataset as HFDataset
        eval_ds_items = [train_dataset.ds[i] for i in eval_indices]
        eval_dataset = VCDataset(HFDataset.from_list(eval_ds_items), tokenizer)
        # Use select() instead of materializing a full list to avoid copying data into RAM
        train_dataset_new = VCDataset(train_dataset.ds.select(train_indices), tokenizer)
        del train_dataset
        train_dataset = train_dataset_new
        gc.collect()
        print(f"✅ Split: {len(train_dataset)} train, {len(eval_dataset)} eval")
    else:
        eval_dataset = None
    
    model_wrapper = VCModelWrapper(model)
    
    callbacks = [GradientMonitoringCallback()]
    
    if eval_dataset is not None:
        # Add explicit eval loss computation callback
        eval_loss_callback = EvalLossCallback(
            eval_dataset=eval_dataset,
            collator=collator,
            tokenizer=tokenizer,
        )
        callbacks.append(eval_loss_callback)
        
        audio_callback = AudioLoggingCallback(
            model=model,
            val_dataset=eval_dataset,
            tokenizer=tokenizer,
            num_samples=args.inference_samples,
        )
        callbacks.append(audio_callback)
    
    if args.auto_upload_eval and args.hub_target_repo and args.hf_token:
        hf_callback = HuggingFaceUploadCallback(
            model=model,
            tokenizer=tokenizer,
            repo_id=args.hub_target_repo,
            hf_token=args.hf_token,
        )
        callbacks.append(hf_callback)
        print(f"✅ Auto-upload enabled: will push to {args.hub_target_repo} after each eval")

    if args.optimizer_save_dir:
        optimizer_sync = OptimizerSyncCallback(
            save_dir=args.optimizer_save_dir,
            save_every_n_evals=args.optimizer_save_every,
            load_path=args.run_from_optimizer,
        )
        callbacks.append(optimizer_sync)
        print(f"✅ Optimizer sync: save to {args.optimizer_save_dir} every {args.optimizer_save_every} evals")
        if args.run_from_optimizer:
            print(f"✅ Will load optimizer state from {args.run_from_optimizer}")
    elif args.run_from_optimizer:
        # Load-only, no periodic saving
        optimizer_sync = OptimizerSyncCallback(
            save_dir="/dev/null",  # won't save (no evals will match)
            save_every_n_evals=999999,
            load_path=args.run_from_optimizer,
        )
        callbacks.append(optimizer_sync)
        print(f"✅ Will load optimizer state from {args.run_from_optimizer} (no periodic save)")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps" if eval_dataset else "no",
        eval_steps=args.eval_steps if eval_dataset else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        save_safetensors=False,
        bf16=torch.cuda.is_available(),
        report_to=["wandb"] if rank == 0 else [],
        remove_unused_columns=False,
        dataloader_drop_last=True,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    
    trainer = Trainer(
        model=model_wrapper,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )
    
    if args.skip_steps > 0:
        effective_bs = args.batch_size * args.gradient_accumulation_steps * world_size
        skip_samples = args.skip_steps * effective_bs
        print(f"\n⏭️ Skipping first {args.skip_steps} steps ({skip_samples} samples)...")
        if skip_samples < len(train_dataset):
            remaining = train_dataset.ds.select(range(skip_samples, len(train_dataset)))
            train_dataset = VCDataset(remaining, tokenizer)
            trainer.train_dataset = train_dataset
            print(f"✅ Dataset trimmed: {len(train_dataset)} samples remaining")
        else:
            print(f"⚠️ skip_steps covers entire dataset, training from start")

    print("\n🚀 Starting training...")
    trainer.train()
    
    print("\n💾 Saving final model...")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    if args.push_to_hub and args.hub_target_repo:
        print(f"\n📤 Final upload to HuggingFace: {args.hub_target_repo}...")
        model.push_to_hub(
            args.hub_target_repo,
            token=args.hf_token,
            commit_message="Final trained model",
        )
        tokenizer.push_to_hub(args.hub_target_repo, token=args.hf_token)
        print(f"✅ Final model uploaded to https://huggingface.co/{args.hub_target_repo}")
    
    print(f"\n✅ Training complete! Model saved to {args.output_dir}")
    if args.hub_target_repo:
        print(f"   HuggingFace: https://huggingface.co/{args.hub_target_repo}")
    print(f"\n📖 To load for inference:")
    print(f"   from train_vc import LaVocoModel")
    print(f"   model = LaVocoModel.from_pretrained('{args.output_dir}')")


if __name__ == "__main__":
    main()
