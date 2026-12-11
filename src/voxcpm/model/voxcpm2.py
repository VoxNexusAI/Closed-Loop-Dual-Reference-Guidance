"""
VoxCPM: A Tokenizer-free speech generation model

This module contains the main VoxCPM model implementation, including configuration classes
and the core VoxCPMModel for text-to-speech generation.

Copyright 2026 OpenBMB
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os
import sys
import time
import math
from typing import Tuple, Union, Generator, List, Optional

import torch
import torch.nn as nn
import warnings
import librosa
import numpy as np
from einops import rearrange
from pydantic import BaseModel

try:
    from safetensors.torch import load_file

    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
from tqdm import tqdm
from transformers import LlamaTokenizerFast

from ..modules.audiovae import AudioVAEV2, AudioVAEConfigV2
from ..modules.layers import ScalarQuantizationLayer
from ..modules.layers.lora import apply_lora_to_named_linear_modules
from ..modules.locdit import CfmConfig, UnifiedCFM, VoxCPMLocDiTV2
from ..modules.locenc import VoxCPMLocEnc
from ..modules.minicpm4 import MiniCPM4Config, MiniCPMModel
from .utils import (
    get_dtype,
    mask_multichar_chinese_tokens,
    next_and_close,
    pick_runtime_dtype,
    resolve_runtime_device,
)
from .sequence_layout import build_ref_continuation_prefix


def _resample_audio(signal: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Anti-aliased polyphase resampling used when librosa cannot load."""
    signal = np.asarray(signal, dtype=np.float32).reshape(-1)
    if int(source_rate) == int(target_rate) or signal.size == 0:
        return signal
    from scipy.signal import resample_poly

    source_rate, target_rate = int(source_rate), int(target_rate)
    divisor = math.gcd(source_rate, target_rate)
    up, down = target_rate // divisor, source_rate // divisor
    target_len = max(1, int(round(signal.size * float(target_rate) / float(source_rate))))
    result = np.asarray(resample_poly(signal, up, down), dtype=np.float32)
    if result.size > target_len:
        result = result[:target_len]
    elif result.size < target_len:
        result = np.pad(result, (0, target_len - result.size))
    return result


def _load_resampled_audio(wav_path: str, target_rate: int) -> np.ndarray:
    import soundfile as sf

    signal, source_rate = sf.read(wav_path, dtype="float32")
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    return _resample_audio(signal, int(source_rate), int(target_rate))


# A simple function to trim audio silence using VAD, not used default
def _trim_audio_silence_vad(audio: torch.Tensor, sample_rate: int, max_silence_ms: float = 200.0, top_db: float = 35.0) -> torch.Tensor:
    if audio.numel() == 0:
        return audio
    y = audio.squeeze(0).numpy()
    n = len(y)
    frame_length = 2048
    hop_length = 512
    ref = np.max(np.abs(y))
    if ref <= 0:
        return audio
    threshold = ref * (10.0 ** (-top_db / 20.0))

    try:
        _, (start, end) = librosa.effects.trim(
            y, top_db=top_db, ref=np.max, frame_length=frame_length, hop_length=hop_length
        )
    except Exception:
        start, end = 0, n

    # Find the last frame with continuous energy, trim the long pseudo-silence at the end (low energy background noise, etc.)
    n_frames = max(0, (n - frame_length) // hop_length + 1)
    last_voice_frame = -1
    for j in range(n_frames):
        idx = j * hop_length
        if idx + frame_length > n:
            break
        rms = np.sqrt(np.mean(y[idx : idx + frame_length] ** 2))
        if rms >= threshold:
            last_voice_frame = j
    if last_voice_frame >= 0:
        end_by_vad = min(n, (last_voice_frame + 1) * hop_length + (frame_length - hop_length))
        end = min(end, end_by_vad)

    max_silence_samples = int(max_silence_ms * sample_rate / 1000.0)
    new_start = max(0, start - max_silence_samples)
    new_end = min(n, end + max_silence_samples)
    return audio[:, new_start:new_end]


class VoxCPMEncoderConfig(BaseModel):
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: int = None


class VoxCPMDitConfig(BaseModel):
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: int = None
    dit_mean_mode: bool = False

    cfm_config: CfmConfig


class VoxCPMConfig(BaseModel):
    lm_config: MiniCPM4Config
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    scalar_quantization_latent_dim: int = 512
    scalar_quantization_scale: int = 9

    encoder_config: VoxCPMEncoderConfig
    dit_config: VoxCPMDitConfig
    audio_vae_config: Optional[AudioVAEConfigV2] = None

    max_length: int = 8192
    device: str = "cuda"
    dtype: str = "bfloat16"

    # Optional: use ECAPA-TDNN speaker embedding instead of AudioVAE for reference prefix.
    # This is used by B2-F and related experiments.
    use_ecapa_ref_prefix: bool = False
    ecapa_ref_prefix_dim: int = 192


class LoRAConfig(BaseModel):
    enable_lm: bool = False  # Legacy: Apply LoRA to base_lm + residual_lm
    enable_base_lm: bool = False  # Apply LoRA to base_lm (TSLM, content)
    enable_ralm: bool = False  # Apply LoRA to residual_lm (RALM, speaker residual)
    enable_dit: bool = False  # Apply LoRA to VoxCPMLocDiT
    enable_proj: bool = False  # Apply LoRA to projection Linear layers

    r: int = 8
    alpha: int = 16
    dropout: float = 0.0

    # Target linear layer names for LM & DiT (matched by attribute name)
    target_modules_lm: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]
    target_modules_dit: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]
    # Projection layer attribute names to find on VoxCPM2Model
    target_proj_modules: list[str] = ["enc_to_lm_proj", "lm_to_dit_proj", "res_to_dit_proj", "fusion_concat_proj"]


VoxCPMConfig.model_rebuild()


class SpkToFeatProjector(nn.Module):
    """Project L2-normalized ECAPA(192) to a single audio patch (P, D)."""

    def __init__(self, ecapa_dim: int, patch_size: int, latent_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.latent_dim = latent_dim
        self.proj = nn.Linear(ecapa_dim, patch_size * latent_dim)

    def forward(self, ecapa: torch.Tensor) -> torch.Tensor:
        """ecapa: [B, ECAPA_DIM] -> [B, P, D]."""
        return self.proj(ecapa).view(-1, self.patch_size, self.latent_dim)


class ECAPAExtractor:
    """Lazy wrapper around speechbrain ECAPA-TDNN."""

    def __init__(self, device: torch.device):
        self.device = device
        self._encoder = None
        self.last_resample_backend = "none"

    def _load(self):
        if self._encoder is None:
            import soundfile as sf
            from speechbrain.inference import EncoderClassifier
            print("[ECAPA] Loading speechbrain ECAPA-TDNN ...", file=sys.stderr)
            self._encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="~/.cache/speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": str(self.device)},
            )
            self._encoder.eval()
            for p in self._encoder.parameters():
                p.requires_grad = False
        return self._encoder

    @torch.no_grad()
    def extract(self, wav_path: str) -> torch.Tensor:
        import soundfile as sf
        signal, sr = sf.read(wav_path, dtype="float32")
        if signal.ndim > 1:
            signal = signal.mean(axis=1)
        if sr != 16000:
            signal = _resample_audio(signal, sr, 16000)
            self.last_resample_backend = "scipy.signal.resample_poly"
        else:
            self.last_resample_backend = "none"
        waveform = torch.from_numpy(signal).unsqueeze(0).to(self.device)
        embeddings = self._load().encode_batch(waveform)
        if isinstance(embeddings, tuple):
            embeddings = embeddings[0]
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings.squeeze().cpu()



class VoxCPM2Model(nn.Module):
    def __init__(
        self,
        config: VoxCPMConfig,
        tokenizer: LlamaTokenizerFast,
        audio_vae: AudioVAEV2,
        lora_config: LoRAConfig = None,
        device: str | None = None,
    ):
        super().__init__()
        self.config = config
        self.lora_config = lora_config
        self.feat_dim = config.feat_dim
        self.patch_size = config.patch_size
        self.device = resolve_runtime_device(device, config.device)
        self.config.device = self.device
        self._last_audio_resample_backend = "unknown"
        resolved_dtype = pick_runtime_dtype(self.device, self.config.dtype)
        if resolved_dtype != self.config.dtype:
            print(
                f"[voxcpm2] adjusted dtype {self.config.dtype} -> {resolved_dtype} for device {self.device}",
                file=sys.stderr,
            )
            self.config.dtype = resolved_dtype
        print(f"Running on device: {self.device}, dtype: {self.config.dtype}", file=sys.stderr)

        # Text-Semantic LM
        self.base_lm = MiniCPMModel(config.lm_config)
        self.base_lm.setup_cache(1, config.max_length, self.device, get_dtype(self.config.dtype))

        self.text_tokenizer = mask_multichar_chinese_tokens(tokenizer)
        self.audio_start_token = 101
        self.audio_end_token = 102
        self.ref_audio_start_token = 103
        self.ref_audio_end_token = 104

        # Residual Acoustic LM
        residual_lm_config = config.lm_config.model_copy(deep=True)
        residual_lm_config.num_hidden_layers = config.residual_lm_num_layers
        residual_lm_config.vocab_size = 0
        residual_lm_config.no_rope = config.residual_lm_no_rope
        self.residual_lm = MiniCPMModel(residual_lm_config)
        self.residual_lm.setup_cache(1, config.max_length, self.device, get_dtype(self.config.dtype))

        # Local Encoder
        encoder_config = config.lm_config.model_copy(deep=True)
        encoder_config.hidden_size = config.encoder_config.hidden_dim
        encoder_config.intermediate_size = config.encoder_config.ffn_dim
        encoder_config.num_attention_heads = config.encoder_config.num_heads
        encoder_config.num_hidden_layers = config.encoder_config.num_layers
        encoder_config.kv_channels = config.encoder_config.kv_channels
        encoder_config.vocab_size = 0
        self.feat_encoder = VoxCPMLocEnc(encoder_config, input_dim=config.feat_dim)

        # Local DiT
        decoder_config = config.lm_config.model_copy(deep=True)
        decoder_config.hidden_size = config.dit_config.hidden_dim
        decoder_config.intermediate_size = config.dit_config.ffn_dim
        decoder_config.num_attention_heads = config.dit_config.num_heads
        decoder_config.num_hidden_layers = config.dit_config.num_layers
        decoder_config.kv_channels = config.dit_config.kv_channels
        decoder_config.vocab_size = 0
        self.feat_decoder = UnifiedCFM(
            in_channels=config.feat_dim,
            cfm_params=config.dit_config.cfm_config,
            estimator=VoxCPMLocDiTV2(decoder_config, in_channels=config.feat_dim),
            mean_mode=config.dit_config.dit_mean_mode,
        )

        # Projection layers
        self.fsq_layer = ScalarQuantizationLayer(
            config.lm_config.hidden_size,
            config.lm_config.hidden_size,
            config.scalar_quantization_latent_dim,
            config.scalar_quantization_scale,
        )
        self.enc_to_lm_proj = nn.Linear(config.encoder_config.hidden_dim, config.lm_config.hidden_size)
        self.lm_to_dit_proj = nn.Linear(config.lm_config.hidden_size, config.dit_config.hidden_dim)
        self.res_to_dit_proj = nn.Linear(config.lm_config.hidden_size, config.dit_config.hidden_dim)
        self.fusion_concat_proj = nn.Linear(config.lm_config.hidden_size * 2, config.lm_config.hidden_size)

        # Stop Predictor
        self.stop_proj = nn.Linear(config.lm_config.hidden_size, config.lm_config.hidden_size)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(config.lm_config.hidden_size, 2, bias=False)
        self.stop_loss = nn.CrossEntropyLoss(reduction="none")

        # Optional A-line research module. It stays detached by default, so
        # public generation and existing checkpoints preserve exact behavior.
        self.prosody_plan = None
        self.prosody_plan_commit_token_id = -1
        self.prosody_plan_mode = "revisable"
        self.prosody_plan_patch_seconds = 0.16
        self.prosody_plan_budget_mode = "target_duration"
        self.prosody_plan_fixed_budget_sec = 0.16
        self._last_plan_diagnostics = None
        # local_e1_v0 stays detached unless a trainer sets context for one step.
        self.local_e1 = None
        self._local_e1_context = None

        # Audio VAE
        self.audio_vae = audio_vae
        self.chunk_size = audio_vae.chunk_size
        self._decode_chunk_size = getattr(audio_vae, "decode_chunk_size", audio_vae.chunk_size)
        self._encode_sample_rate = audio_vae.sample_rate
        self.sample_rate = getattr(audio_vae, "out_sample_rate", audio_vae.sample_rate)

        # Optional ECAPA-based reference prefix (used by B2-F experiments)
        self.spk_to_feat = None
        self._ecapa_extractor = None
        if getattr(config, "use_ecapa_ref_prefix", False):
            self.spk_to_feat = SpkToFeatProjector(
                getattr(config, "ecapa_ref_prefix_dim", 192),
                config.patch_size,
                self.audio_vae.latent_dim,
            )
            self._ecapa_extractor = ECAPAExtractor(self.device)

        if self.lora_config is not None:
            self._apply_lora()

    def _apply_lora(self):
        """注入 LoRA 到 LM / DiT / 投影层"""
        cfg = self.lora_config
        lora_kwargs = dict(r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout)

        # Legacy enable_lm covers both base and residual LMs
        enable_base_lm = cfg.enable_lm or cfg.enable_base_lm
        enable_ralm = cfg.enable_lm or cfg.enable_ralm

        # base_lm (TSLM, content)
        if enable_base_lm:
            apply_lora_to_named_linear_modules(
                self.base_lm, target_submodule_names=cfg.target_modules_lm, **lora_kwargs
            )

        # residual_lm (RALM, speaker residual)
        if enable_ralm:
            apply_lora_to_named_linear_modules(
                self.residual_lm, target_submodule_names=cfg.target_modules_lm, **lora_kwargs
            )

        # DiT: feat_decoder.estimator
        if cfg.enable_dit:
            apply_lora_to_named_linear_modules(
                self.feat_decoder.estimator, target_submodule_names=cfg.target_modules_dit, **lora_kwargs
            )

        # 投影层
        if cfg.enable_proj:
            from ..modules.layers.lora import LoRALinear

            for attr_name in cfg.target_proj_modules:
                module = getattr(self, attr_name, None)
                if isinstance(module, nn.Linear):
                    setattr(self, attr_name, LoRALinear(base=module, **lora_kwargs))

    def attach_experimental_prosody_plan(
        self,
        module: nn.Module,
        *,
        commit_token_id: int,
        mode: str = "revisable",
        patch_seconds: float = 0.16,
        budget_mode: str = "target_duration",
        fixed_budget_sec: float = 0.16,
    ):
        """Attach the isolated A-line plan used by the formal L-data run.

        The packed L examples contain ``commit_text<commit>lookahead`` while
        their target audio ends at the commit boundary. The recurrent arm
        first summarizes text through ``<commit>`` and then the newly visible
        lookahead; the replace control sees only the latter summary. Plan
        conditioning is applied only where ``loss_mask`` marks target audio.

        ``budget_mode='target_duration'`` is the v1 training default: remaining
        budget equals ``loss_mask`` patch count times ``patch_seconds``.
        ``budget_mode='fixed'`` uses ``fixed_budget_sec`` so training can match
        the 160 ms inference feature. Default generation is unchanged.
        """
        if mode not in ("revisable", "replace"):
            raise ValueError("prosody plan mode must be 'revisable' or 'replace'")
        if budget_mode not in ("target_duration", "fixed"):
            raise ValueError("prosody plan budget_mode must be 'target_duration' or 'fixed'")
        self.prosody_plan = module
        self.prosody_plan_commit_token_id = int(commit_token_id)
        self.prosody_plan_mode = mode
        self.prosody_plan_patch_seconds = float(patch_seconds)
        self.prosody_plan_budget_mode = budget_mode
        self.prosody_plan_fixed_budget_sec = float(fixed_budget_sec)
        self._last_plan_diagnostics = None
        return self

    def _apply_experimental_prosody_plan(
        self,
        dit_hidden: torch.Tensor,
        enc_outputs: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        plan = self.prosody_plan
        commit_token_id = self.prosody_plan_commit_token_id
        if plan is None or commit_token_id < 0:
            self._last_plan_diagnostics = None
            return dit_hidden

        text_valid = text_mask > 0
        commit_hits = text_valid & text_tokens.eq(commit_token_id)
        has_commit = commit_hits.any(dim=1)
        if not bool(has_commit.any()):
            self._last_plan_diagnostics = None
            return dit_hidden

        batch, steps = text_tokens.shape
        positions = torch.arange(steps, device=text_tokens.device).unsqueeze(0).expand(batch, -1)
        sentinel = torch.full_like(positions, steps)
        commit_positions = torch.where(commit_hits, positions, sentinel).min(dim=1).values
        prefix_valid = text_valid & positions.le(commit_positions.unsqueeze(1))

        def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            weights = mask.to(hidden).unsqueeze(-1)
            return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        prefix_summary = masked_mean(enc_outputs, prefix_valid)
        current_summary = masked_mean(enc_outputs, text_valid)
        target_duration = loss_mask.sum(dim=1).to(current_summary) * self.prosody_plan_patch_seconds
        if self.prosody_plan_budget_mode == "fixed":
            budget = torch.full_like(target_duration, self.prosody_plan_fixed_budget_sec)
        else:
            budget = target_duration
        # A v1 holds the event axis fixed to CONTINUE (id 0).
        event = torch.zeros(batch, device=text_tokens.device, dtype=torch.long)
        state = plan.initial_state(batch, device=current_summary.device, dtype=current_summary.dtype)
        state = plan.update(
            prefix_summary,
            event,
            budget,
            state,
            available_text_version=0,
            mode=self.prosody_plan_mode,
        )
        prefix_diag = dict(getattr(plan, "last_diagnostics", {}) or {})
        state = plan.update(
            current_summary,
            event,
            budget,
            state,
            available_text_version=1,
            mode=self.prosody_plan_mode,
        )
        current_diag = dict(getattr(plan, "last_diagnostics", {}) or {})
        conditioned = plan.condition_future(dit_hidden, state)
        apply_mask = (loss_mask > 0) & has_commit.unsqueeze(1)
        delta = (conditioned - dit_hidden).float()
        self._last_plan_diagnostics = {
            "budget_mode": self.prosody_plan_budget_mode,
            "applied_budget_mean": float(budget.float().mean().item()),
            "applied_budget_min": float(budget.float().min().item()),
            "applied_budget_max": float(budget.float().max().item()),
            "target_duration_mean": float(target_duration.float().mean().item()),
            "target_duration_min": float(target_duration.float().min().item()),
            "target_duration_max": float(target_duration.float().max().item()),
            "loss_mask_patches_mean": float(loss_mask.sum(dim=1).float().mean().item()),
            "prefix_plan_norm": prefix_diag.get("value_norm"),
            "prefix_gate_mean": prefix_diag.get("gate_mean"),
            "current_plan_norm": current_diag.get("value_norm"),
            "current_gate_mean": current_diag.get("gate_mean"),
            "current_proposal_norm": current_diag.get("proposal_norm"),
            "condition_delta_norm": float(delta.norm(dim=-1).mean().item()),
            "to_dit_weight_norm": float(plan.to_dit.weight.detach().float().norm().item()),
        }
        return torch.where(apply_mask.unsqueeze(-1), conditioned, dit_hidden)

    def attach_local_e1(self, module: nn.Module):
        """Attach local_e1_v0. Public generate is a no-op until an isolated runner sets context."""
        self.local_e1 = module
        self._local_e1_context = None
        return self

    def _apply_local_e1(self, dit_hidden: torch.Tensor, loss_mask: torch.Tensor | None = None) -> torch.Tensor:
        ctx = getattr(self, "_local_e1_context", None)
        if getattr(self, "local_e1", None) is None or not ctx or ctx.get("dit_add") is None:
            return dit_hidden
        extra = ctx["dit_add"].to(device=dit_hidden.device, dtype=dit_hidden.dtype)
        if extra.dim() == 2 and dit_hidden.dim() == 3:
            extra = extra.unsqueeze(1)
        elif extra.dim() == 3 and dit_hidden.dim() == 2:
            extra = extra.squeeze(1)
        if extra.dim() == 3 and extra.size(1) == 1 and dit_hidden.dim() == 3 and dit_hidden.size(1) != 1:
            extra = extra.expand(-1, dit_hidden.size(1), -1)
        if loss_mask is not None:
            mask = loss_mask.unsqueeze(-1).to(dit_hidden)
            if extra.dim() == 2:
                extra = extra.unsqueeze(1)
            extra = extra * mask
        out = dit_hidden + extra
        ctx["applied"] = True
        ctx["inject_calls"] = int(ctx.get("inject_calls", 0)) + 1
        delta_norm = float((out - dit_hidden).detach().float().norm(dim=-1).mean().item())
        ctx["last_delta_norm"] = delta_norm
        ctx.setdefault("first_delta_norm", delta_norm)
        return out

    def optimize(self, disable: bool = False):
        if disable:
            return self
        try:
            if self.device != "cuda":
                raise ValueError("VoxCPMModel can only be optimized on CUDA device")
            try:
                import triton  # noqa: F401
            except ImportError:
                raise ValueError("triton is not installed")
            self.base_lm.forward_step = torch.compile(self.base_lm.forward_step, mode="reduce-overhead", fullgraph=True)
            self.residual_lm.forward_step = torch.compile(
                self.residual_lm.forward_step, mode="reduce-overhead", fullgraph=True
            )
            self._feat_encoder_raw = self.feat_encoder
            self.feat_encoder = torch.compile(self.feat_encoder, mode="reduce-overhead", fullgraph=True)
            self.feat_decoder.estimator = torch.compile(
                self.feat_decoder.estimator, mode="reduce-overhead", fullgraph=True
            )
        except Exception as e:
            print(f"Warning: torch.compile disabled - {e}", file=sys.stderr)
        return self

    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        progress: float = 0.0,
        sample_generate: bool = False,
        return_per_sample: bool = False,
    ):
        del position_ids  # not used yet

        text_tokens = text_tokens.to(self.device, dtype=torch.long)
        text_mask = text_mask.to(self.device, dtype=self._dtype())
        audio_feats = audio_feats.to(self.device, dtype=self._dtype())
        audio_mask = audio_mask.to(self.device, dtype=self._dtype())
        loss_mask = loss_mask.to(self.device, dtype=self._dtype())
        labels = labels.to(self.device, dtype=torch.long)

        B, T, P, D = audio_feats.shape
        feat_embed = self.feat_encoder(audio_feats)
        feat_embed = self.enc_to_lm_proj(feat_embed)

        scale_emb = getattr(self.config.lm_config, "scale_emb", 1.0)
        if not getattr(self.config.lm_config, "use_mup", False):
            scale_emb = 1.0
        text_embed = self.base_lm.embed_tokens(text_tokens) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

        enc_outputs, _ = self.base_lm(inputs_embeds=combined_embed, is_causal=True)
        enc_outputs = enc_outputs.to(self._dtype())
        enc_outputs = self.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
        lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

        residual_inputs = self.fusion_concat_proj(
            torch.cat((enc_outputs, audio_mask.unsqueeze(-1) * feat_embed), dim=-1)
        )
        residual_outputs, _ = self.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
        residual_outputs = residual_outputs.to(self._dtype())
        residual_hidden = torch.cat(
            (torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]),
            dim=1,
        )

        dit_hidden = torch.cat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1)
        dit_hidden = self._apply_experimental_prosody_plan(
            dit_hidden,
            enc_outputs,
            text_tokens,
            text_mask,
            loss_mask,
        )
        dit_hidden = self._apply_local_e1(dit_hidden, loss_mask)
        dit_hidden = rearrange(dit_hidden, "b t c -> (b t) c")

        # Keep diffusion inputs in the same dtype as the model (e.g., bfloat16)
        target_dtype = self._dtype()

        feat_gt = rearrange(audio_feats.to(target_dtype), "b t p d -> (b t) p d")
        feat_cond = torch.cat(
            (torch.zeros_like(audio_feats[:, 0:1, ...]), audio_feats[:, :-1, ...]),
            dim=1,
        )
        feat_cond = rearrange(feat_cond.to(target_dtype), "b t p d -> (b t) p d")

        loss_seq_mask = loss_mask.unsqueeze(-1).repeat(1, 1, self.patch_size)
        loss_seq_mask = rearrange(loss_seq_mask, "b t p -> (b t) p 1").to(target_dtype)

        if return_per_sample:
            diff_loss, diff_per_sample = self.feat_decoder.compute_loss(
                feat_gt.transpose(1, 2).contiguous(),
                dit_hidden,
                cond=feat_cond.transpose(1, 2).contiguous(),
                tgt_mask=loss_seq_mask.transpose(1, 2).contiguous(),
                progress=progress,
                return_per_sample=True,
            )
        else:
            diff_loss = self.feat_decoder.compute_loss(
                feat_gt.transpose(1, 2).contiguous(),
                dit_hidden,
                cond=feat_cond.transpose(1, 2).contiguous(),
                tgt_mask=loss_seq_mask.transpose(1, 2).contiguous(),
                progress=progress,
            )

        stop_logits = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden)))
        stop_losses = self.stop_loss(stop_logits.transpose(1, 2), labels)
        denom = torch.clamp(loss_mask.sum(), min=1.0)
        stop_loss = (stop_losses * loss_mask).sum() / denom
        stop_per_sample = None
        if return_per_sample:
            # compute_loss 的 per_sample 是 frame 级 [B*T]，按 loss_mask 归约回样本级 [B]
            B = audio_feats.size(0)
            frames = audio_feats.size(1)
            frame_valid = loss_seq_mask.view(B, frames, self.patch_size).sum(dim=-1) > 0
            per_frame = diff_per_sample.view(B, frames)
            diff_per_sample = (
                (per_frame * frame_valid).sum(dim=-1) / frame_valid.sum(dim=-1).clamp(min=1.0)
            )
            stop_mask_valid = loss_mask.sum(dim=-1) > 0
            stop_per_sample = (
                (stop_losses * loss_mask).sum(dim=-1)
                / torch.clamp(loss_mask.sum(dim=-1), min=1.0)
            ) * stop_mask_valid

        feat_pred = None
        if sample_generate:
            feat_cond_for_sample = feat_cond.transpose(1, 2).contiguous()
            feat_pred_seq = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=feat_cond_for_sample,
                n_timesteps=10,
            )
            feat_pred = rearrange(feat_pred_seq, "(b t) d p -> b d (t p)", b=B, p=self.patch_size)

        feat_gt_tensor = rearrange(feat_gt, "(b t) p d -> b d (t p)", b=B, p=self.patch_size)

        return {
            "loss/diff": diff_loss,
            "loss/stop": stop_loss,
            "feat_gt": feat_gt_tensor,
            "feat_pred": feat_pred,
            **({"loss/diff_per_sample": diff_per_sample, "loss/stop_per_sample": stop_per_sample} if return_per_sample else {}),
        }

    def _dtype(self):
        return get_dtype(self.config.dtype)

    def _encode_wav(
        self,
        wav_path: str,
        padding_mode: str = "right",
        trim_silence_vad: bool = False,
    ) -> torch.Tensor:
        """Load, trim, pad and encode an audio file.

        For reference audio (padding_mode='right') with use_ecapa_ref_prefix=True,
        encode via ECAPA-TDNN + learned projector instead of AudioVAE.
        Otherwise use the original AudioVAE encoding.

        Args:
            wav_path: path to the audio file.
            padding_mode: "right" (default) or "left" padding for alignment.
            trim_silence_vad: whether to apply VAD-based silence trimming.

        Returns:
            audio_feat: (T, P, D) tensor of latent patches.
        """
        if padding_mode == "right" and getattr(self.config, "use_ecapa_ref_prefix", False) and self.spk_to_feat is not None:
            return self._encode_wav_ecapa(wav_path)

        try:
            audio, _ = librosa.load(wav_path, sr=self._encode_sample_rate, mono=True)
            self._last_audio_resample_backend = "librosa"
        except Exception:
            audio = _load_resampled_audio(wav_path, self._encode_sample_rate)
            self._last_audio_resample_backend = "scipy.signal.resample_poly"
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)
        if trim_silence_vad:
            audio = _trim_audio_silence_vad(audio, self._encode_sample_rate, max_silence_ms=200.0)
        patch_len = self.patch_size * self.chunk_size
        if audio.size(1) % patch_len != 0:
            padding_size = patch_len - audio.size(1) % patch_len
            pad = (padding_size, 0) if padding_mode == "left" else (0, padding_size)
            audio = torch.nn.functional.pad(audio, pad)
        feat = self.audio_vae.encode(audio.to(self.device), self._encode_sample_rate).cpu()
        return feat.view(self.audio_vae.latent_dim, -1, self.patch_size).permute(1, 2, 0)

    def _encode_wav_ecapa(self, wav_path: str) -> torch.Tensor:
        """Encode reference audio via ECAPA-TDNN + spk_to_feat projector.

        Returns a single-patch reference feature [1, P, D].
        """
        ecapa = self._ecapa_extractor.extract(wav_path).to(
            device=self.spk_to_feat.proj.weight.device,
            dtype=self.spk_to_feat.proj.weight.dtype,
        )
        self._last_audio_resample_backend = self._ecapa_extractor.last_resample_backend
        if ecapa.ndim == 1:
            ecapa = ecapa.unsqueeze(0)
        with torch.no_grad():
            feat = self.spk_to_feat(ecapa)  # [1, P, D]
        return feat.cpu()

    def _make_ref_prefix(self, ref_feat: torch.Tensor, device: torch.device):
        """Build the [ref_start ref_audio ref_end] prefix segments.

        Returns:
            tokens, feats, text_mask, audio_mask  (all 1-D / 2-D tensors)
        """
        ref_len = ref_feat.size(0)
        z1 = torch.zeros((1, self.patch_size, self.audio_vae.latent_dim), dtype=torch.float32, device=device)
        tokens = torch.cat(
            [
                torch.tensor([self.ref_audio_start_token], dtype=torch.int32, device=device),
                torch.zeros(ref_len, dtype=torch.int32, device=device),
                torch.tensor([self.ref_audio_end_token], dtype=torch.int32, device=device),
            ]
        )
        feats = torch.cat([z1, ref_feat, z1], dim=0)
        t_mask = torch.cat(
            [
                torch.tensor([1], dtype=torch.int32),
                torch.zeros(ref_len, dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            ]
        ).to(device)
        a_mask = torch.cat(
            [
                torch.tensor([0], dtype=torch.int32),
                torch.ones(ref_len, dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
            ]
        ).to(device)
        return tokens, feats, t_mask, a_mask

    def generate(self, *args, **kwargs) -> torch.Tensor:
        return next_and_close(self._generate(*args, streaming=False, **kwargs))

    def generate_streaming(self, *args, **kwargs) -> Generator[torch.Tensor, None, None]:
        return self._generate(*args, streaming=True, **kwargs)

    @torch.inference_mode()
    def _generate(
        self,
        target_text: str,
        prompt_text: str = "",
        prompt_wav_path: str = "",
        reference_wav_path: str = "",
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        temperature: float = 1.0,
        retry_badcase: bool = False,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        trim_silence_vad: bool = False,
        streaming: bool = False,
        streaming_prefix_len: int = 4,
        use_cfg_zero_star: bool = True,
        experimental_trace: dict | None = None,
        experimental_condition_controller: object | None = None,
    ) -> Generator[torch.Tensor, None, None]:
        if retry_badcase and streaming:
            warnings.warn("Retry on bad cases is not supported in streaming mode, setting retry_badcase=False.")
            retry_badcase = False

        if reference_wav_path and prompt_wav_path:
            # Combined mode: reference isolation prefix + continuation suffix
            text = prompt_text + target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            ref_feat = self._encode_wav(
                reference_wav_path,
                padding_mode="right",
                trim_silence_vad=trim_silence_vad,
            )
            prompt_feat = self._encode_wav(prompt_wav_path, padding_mode="left", trim_silence_vad=trim_silence_vad)
            prompt_audio_length = prompt_feat.size(0)

            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = self._make_ref_prefix(ref_feat, text_token.device)

            prompt_pad_token = torch.zeros(prompt_audio_length, dtype=torch.int32, device=text_token.device)
            text_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )

            text_token = torch.cat([ref_tokens, text_token, prompt_pad_token])
            audio_feat = torch.cat([ref_feats, text_pad_feat, prompt_feat], dim=0)
            text_mask = torch.cat(
                [
                    ref_t_mask,
                    torch.ones(text_length, dtype=torch.int32).to(text_token.device),
                    torch.zeros(prompt_audio_length, dtype=torch.int32).to(text_token.device),
                ]
            )
            audio_mask = torch.cat(
                [
                    ref_a_mask,
                    torch.zeros(text_length, dtype=torch.int32).to(text_token.device),
                    torch.ones(prompt_audio_length, dtype=torch.int32).to(text_token.device),
                ]
            )

        elif reference_wav_path:
            # Reference-only mode (prompt isolation)
            text = target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            ref_feat = self._encode_wav(
                reference_wav_path,
                padding_mode="right",
                trim_silence_vad=trim_silence_vad,
            )
            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = self._make_ref_prefix(ref_feat, text_token.device)

            text_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_token = torch.cat([ref_tokens, text_token])
            audio_feat = torch.cat([ref_feats, text_pad_feat], dim=0)
            text_mask = torch.cat(
                [
                    ref_t_mask,
                    torch.ones(text_length, dtype=torch.int32).to(text_token.device),
                ]
            )
            audio_mask = torch.cat(
                [
                    ref_a_mask,
                    torch.zeros(text_length, dtype=torch.int32).to(text_token.device),
                ]
            )

        elif len(prompt_wav_path) == 0:
            # Zero-shot mode
            text = target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            audio_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_mask = torch.ones(text_length, dtype=torch.int32).to(text_token.device)
            audio_mask = torch.zeros(text_length, dtype=torch.int32).to(text_token.device)

        else:
            # Continuation-only mode
            text = prompt_text + target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            prompt_feat = self._encode_wav(prompt_wav_path, padding_mode="left", trim_silence_vad=trim_silence_vad)
            prompt_audio_length = prompt_feat.size(0)
            prompt_pad_token = torch.zeros(prompt_audio_length, dtype=torch.int32, device=text_token.device)
            text_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_token = torch.cat([text_token, prompt_pad_token])
            audio_feat = torch.cat([text_pad_feat, prompt_feat], dim=0)
            text_mask = torch.cat(
                [
                    torch.ones(text_length, dtype=torch.int32),
                    torch.zeros(prompt_audio_length, dtype=torch.int32),
                ]
            ).to(text_token.device)
            audio_mask = torch.cat(
                [
                    torch.zeros(text_length, dtype=torch.int32),
                    torch.ones(prompt_audio_length, dtype=torch.int32),
                ]
            ).to(text_token.device)

        text_token = text_token.unsqueeze(0).to(self.device)
        text_mask = text_mask.unsqueeze(0).to(self.device)
        audio_feat = audio_feat.unsqueeze(0).to(self.device).to(get_dtype(self.config.dtype))
        audio_mask = audio_mask.unsqueeze(0).to(self.device)

        target_text_length = len(self.text_tokenizer(target_text))

        retry_badcase_times = 0
        while retry_badcase_times < retry_badcase_max_times:
            inference_result = self._inference(
                text_token,
                text_mask,
                audio_feat,
                audio_mask,
                min_len=min_len,
                max_len=min(int(target_text_length * retry_badcase_ratio_threshold + 10), max_len),
                inference_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                temperature=temperature,
                streaming=streaming,
                streaming_prefix_len=streaming_prefix_len,
                use_cfg_zero_star=use_cfg_zero_star,
                experimental_trace=experimental_trace,
                experimental_condition_controller=experimental_condition_controller,
            )
            if streaming:
                with self.audio_vae.streaming_decode() as vae_dec:
                    for latent_pred, _, _ctx in inference_result:
                        decode_audio = vae_dec.decode_chunk(latent_pred.to(torch.float32))
                        decode_audio = decode_audio.squeeze(1).cpu()
                        yield decode_audio
                break
            else:
                latent_pred, pred_audio_feat, context_len = next_and_close(inference_result)
                if retry_badcase:
                    if pred_audio_feat.shape[0] >= target_text_length * retry_badcase_ratio_threshold:
                        print(
                            f"  Badcase detected, audio_text_ratio={pred_audio_feat.shape[0] / target_text_length}, retrying...",
                            file=sys.stderr,
                        )
                        retry_badcase_times += 1
                        continue
                    else:
                        break
                else:
                    break

        if not streaming:
            decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32))
            decode_patch_len = self.patch_size * self._decode_chunk_size
            if context_len > 0:
                decode_audio = decode_audio[..., decode_patch_len * context_len:].squeeze(1).cpu()
            else:
                decode_audio = decode_audio.squeeze(1).cpu()
            yield decode_audio

    @torch.inference_mode()
    def build_prompt_cache(
        self,
        prompt_text: str = None,
        prompt_wav_path: str = None,
        reference_wav_path: str = None,
        trim_silence_vad: bool = False,
    ):
        """
        Build prompt cache for subsequent generation.

        Supports the same parameter combinations as ``generate()``:
        - ``reference_wav_path`` only -> reference mode (voice cloning, isolated)
        - ``prompt_text`` + ``prompt_wav_path`` -> continuation mode
        - all three -> combined ref + continuation mode

        Args:
            prompt_text: prompt text for continuation mode.
                Must be paired with ``prompt_wav_path``.
            prompt_wav_path: prompt audio path for continuation mode.
                Must be paired with ``prompt_text``.
            reference_wav_path: reference audio path for voice cloning
                (structurally isolated via ref_audio tokens).
            trim_silence_vad: whether to apply VAD-based silence trimming
                before encoding prompt/reference audio.

        Returns:
            prompt_cache: dict used by ``_generate_with_prompt_cache``.
        """
        if (prompt_wav_path is None) != (prompt_text is None):
            raise ValueError("prompt_wav_path and prompt_text must both be provided or both be None")
        if prompt_wav_path is None and reference_wav_path is None:
            raise ValueError("At least one of prompt_wav_path or reference_wav_path must be provided")

        cache = {}

        if reference_wav_path:
            cache["ref_audio_feat"] = self._encode_wav(
                reference_wav_path,
                padding_mode="right",
                trim_silence_vad=trim_silence_vad,
            )

        if prompt_wav_path and prompt_text is not None:
            cache["prompt_text"] = prompt_text
            cache["audio_feat"] = self._encode_wav(
                prompt_wav_path,
                padding_mode="left",
                trim_silence_vad=trim_silence_vad,
            )

        has_ref = "ref_audio_feat" in cache
        has_prompt = "audio_feat" in cache
        if has_ref and has_prompt:
            cache["mode"] = "ref_continuation"
        elif has_ref:
            cache["mode"] = "reference"
        else:
            cache["mode"] = "continuation"

        return cache

    def merge_prompt_cache(
        self,
        original_cache: dict,
        new_text: str,
        new_audio_feat: torch.Tensor,
    ):
        """
        Merge original prompt cache with newly generated content to stabilize voice.

        Args:
            original_cache: original prompt cache (any mode)
            new_text: newly generated text
            new_audio_feat: newly generated audio features

        Returns:
            merged_cache: merged cache with prompt_text and audio_feat
        """
        if original_cache is None:
            return {
                "prompt_text": new_text,
                "audio_feat": new_audio_feat,
                "mode": "continuation",
            }
        merged = {}
        if "ref_audio_feat" in original_cache:
            merged["ref_audio_feat"] = original_cache["ref_audio_feat"]
        merged["prompt_text"] = original_cache.get("prompt_text", "") + new_text
        old_feat = original_cache.get("audio_feat", new_audio_feat.new_empty(0, *new_audio_feat.shape[1:]))
        merged["audio_feat"] = torch.cat([old_feat, new_audio_feat], dim=0)
        merged["mode"] = "ref_continuation" if "ref_audio_feat" in merged else "continuation"
        return merged

    def generate_with_prompt_cache(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return next_and_close(self._generate_with_prompt_cache(*args, streaming=False, **kwargs))

    def generate_with_prompt_cache_streaming(
        self, *args, **kwargs
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]], None, None]:
        return self._generate_with_prompt_cache(*args, streaming=True, **kwargs)

    @torch.inference_mode()
    def _materialize_prefix(self, target_text: str, prompt_cache: dict | None):
        """Build (text_token, text_mask, audio_feat, audio_mask) for one prompt cache."""
        if prompt_cache is None:
            mode = "zero_shot"
            text = target_text
        else:
            mode = prompt_cache.get("mode", "continuation")
            if mode in ("continuation", "ref_continuation"):
                prompt_text = prompt_cache.get("prompt_text", "")
                text = prompt_text + target_text
            else:
                text = target_text

        text_token = torch.LongTensor(self.text_tokenizer(text))
        text_token = torch.cat(
            [
                text_token,
                torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
            ],
            dim=-1,
        )
        text_length = text_token.shape[0]

        if mode in ("zero_shot", "continuation"):
            prompt_audio_feat = (
                prompt_cache["audio_feat"]
                if prompt_cache
                else torch.empty((0, self.patch_size, self.audio_vae.latent_dim), dtype=torch.float32)
            )
            audio_length = prompt_audio_feat.size(0)
            text_pad_token = torch.zeros(audio_length, dtype=torch.int32, device=text_token.device)
            text_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_token = torch.cat([text_token, text_pad_token])
            audio_feat = torch.cat([text_pad_feat, prompt_audio_feat], dim=0)
            text_mask = torch.cat(
                [torch.ones(text_length, dtype=torch.int32), torch.zeros(audio_length, dtype=torch.int32)]
            ).to(text_token.device)
            audio_mask = torch.cat(
                [torch.zeros(text_length, dtype=torch.int32), torch.ones(audio_length, dtype=torch.int32)]
            ).to(text_token.device)

        elif mode == "reference":
            ref_audio_feat = prompt_cache["ref_audio_feat"]
            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = self._make_ref_prefix(ref_audio_feat, text_token.device)
            text_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_token = torch.cat([ref_tokens, text_token])
            audio_feat = torch.cat([ref_feats, text_pad_feat], dim=0)
            text_mask = torch.cat([ref_t_mask, torch.ones(text_length, dtype=torch.int32).to(text_token.device)])
            audio_mask = torch.cat([ref_a_mask, torch.zeros(text_length, dtype=torch.int32).to(text_token.device)])

        else:
            ref_audio_feat = prompt_cache["ref_audio_feat"]
            prompt_audio_feat = prompt_cache["audio_feat"]
            text_ids = text_token[:-1]
            text_token, audio_feat, text_mask, audio_mask = build_ref_continuation_prefix(
                text_ids.to(dtype=torch.int32),
                ref_audio_feat,
                prompt_audio_feat,
            )

        text_token = text_token.unsqueeze(0).to(self.device)
        text_mask = text_mask.unsqueeze(0).to(self.device)
        audio_feat = audio_feat.unsqueeze(0).to(self.device).to(get_dtype(self.config.dtype))
        audio_mask = audio_mask.unsqueeze(0).to(self.device)
        return text_token, text_mask, audio_feat, audio_mask

    def _generate_with_prompt_cache(
        self,
        target_text: str,
        prompt_cache: dict,
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        temperature: float = 1.0,
        retry_badcase: bool = False,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        streaming: bool = False,
        streaming_prefix_len: int = 4,
        cf_prompt_cache: dict | None = None,
        dual_context_lambda: float = 0.0,
        t_window_frac: float | None = None,
        dual_mix_site: str = "velocity",
        open_kv: bool = False,
        use_cfg_zero_star: bool = True,
        experimental_trace: dict | None = None,
        experimental_step_controller: object | None = None,
        experimental_condition_controller: object | None = None,
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, Union[torch.Tensor, List[torch.Tensor]]], None, None]:
        """
        Generate audio using pre-built prompt cache.

        Args:
            target_text: Text to convert to speech
            prompt_cache: Cache built by ``build_prompt_cache()``. Can be None
                for zero-shot generation.
            min_len: Minimum audio length to avoid very short audio
            max_len: Maximum audio length
            inference_timesteps: Number of diffusion sampling steps
            cfg_value: Classifier-free guidance value
            temperature: Diffusion sampling noise scale (CFM temperature)
            retry_badcase: Whether to retry on bad cases
            retry_badcase_max_times: Maximum retry attempts
            retry_badcase_ratio_threshold: Threshold for audio-to-text ratio
            streaming: Whether to return a generator of audio chunks
            streaming_prefix_len: Number of prefix audio patches to use for streaming mode

        Returns:
            Generator of Tuple containing:
                - Decoded audio tensor for the current step if ``streaming=True``, else final decoded audio tensor
                - Tensor of new text tokens
                - New audio features up to the current step as a List if ``streaming=True``, else as a concatenated Tensor
        """
        if retry_badcase and streaming:
            warnings.warn("Retry on bad cases is not supported in streaming mode, setting retry_badcase=False.")
            retry_badcase = False
        if streaming and float(dual_context_lambda) != 0.0:
            raise ValueError("dual_context_lambda is not supported in streaming mode")

        text_token, text_mask, audio_feat, audio_mask = self._materialize_prefix(target_text, prompt_cache)
        cf_tensors = None
        if float(dual_context_lambda) != 0.0:
            cf_tensors = self._materialize_prefix(target_text, cf_prompt_cache)

        target_text_token = torch.LongTensor(self.text_tokenizer(target_text))
        target_text_length = len(self.text_tokenizer(target_text))
        retry_badcase_times = 0
        while retry_badcase_times < retry_badcase_max_times:
            inference_result = self._inference(
                text_token,
                text_mask,
                audio_feat,
                audio_mask,
                min_len=min_len,
                max_len=min(int(target_text_length * retry_badcase_ratio_threshold + 10), max_len),
                inference_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                temperature=temperature,
                streaming=streaming,
                streaming_prefix_len=streaming_prefix_len,
                cf_prefix=cf_tensors,
                dual_lambda=float(dual_context_lambda),
                t_window_frac=t_window_frac,
                dual_mix_site=dual_mix_site,
                open_kv=open_kv,
                use_cfg_zero_star=use_cfg_zero_star,
                experimental_trace=experimental_trace,
                experimental_step_controller=experimental_step_controller,
                experimental_condition_controller=experimental_condition_controller,
            )
            if streaming:
                with self.audio_vae.streaming_decode() as vae_dec:
                    for latent_pred, pred_audio_feat, _ctx in inference_result:
                        decode_audio = vae_dec.decode_chunk(latent_pred.to(torch.float32))
                        decode_audio = decode_audio.squeeze(1).cpu()
                        yield (decode_audio, target_text_token, pred_audio_feat)
                break
            else:
                latent_pred, pred_audio_feat, context_len = next_and_close(inference_result)
                if retry_badcase:
                    if pred_audio_feat.shape[0] >= target_text_length * retry_badcase_ratio_threshold:
                        print(
                            f"  Badcase detected, audio_text_ratio={pred_audio_feat.shape[0] / target_text_length}, retrying...",
                            file=sys.stderr,
                        )
                        retry_badcase_times += 1
                        continue
                    else:
                        break
                else:
                    break
        if not streaming:
            decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32))
            decode_patch_len = self.patch_size * self._decode_chunk_size
            if context_len > 0:
                decode_audio = decode_audio[..., decode_patch_len * context_len:].squeeze(1).cpu()
            else:
                decode_audio = decode_audio.squeeze(1).cpu()
            yield (decode_audio.detach(), target_text_token, pred_audio_feat)

    def inference(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_pred, generated_feat, _ = next_and_close(self._inference(*args, streaming=False, **kwargs))
        return feat_pred, generated_feat

    def inference_streaming(self, *args, **kwargs) -> Generator[Tuple[torch.Tensor, List[torch.Tensor]], None, None]:
        for feat_pred, pred_feat_seq, _ in self._inference(*args, streaming=True, **kwargs):
            yield feat_pred, pred_feat_seq

    @torch.inference_mode()
    def _inference(
        self,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        feat: torch.Tensor,
        feat_mask: torch.Tensor,
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        temperature: float = 1.0,
        streaming: bool = False,
        streaming_prefix_len: int = 4,
        cf_prefix: tuple | None = None,
        dual_lambda: float = 0.0,
        t_window_frac: float | None = None,
        dual_mix_site: str = "velocity",
        open_kv: bool = False,
        use_cfg_zero_star: bool = True,
        experimental_plan_initial_prefix: tuple | None = None,
        experimental_plan_budget_sec: float = 0.16,
        experimental_trace: dict | None = None,
        experimental_step_controller: object | None = None,
        experimental_condition_controller: object | None = None,
        experimental_branch_controller: object | None = None,
    ) -> Generator[Tuple[torch.Tensor, Union[torch.Tensor, List[torch.Tensor]]], None, None]:
        """Core inference method for audio generation.

        This is the main inference loop that generates audio features
        using the language model and diffusion transformer.

        Args:
            text: Input text tokens
            text_mask: Mask for text tokens
            feat: Input audio features
            feat_mask: Mask for audio features
            min_len: Minimum generation length
            max_len: Maximum generation length
            inference_timesteps: Number of diffusion steps
            cfg_value: Classifier-free guidance value
            streaming: Whether to yield each step latent feature or just the final result

        Returns:
            Generator of Tuple containing:
                - Predicted latent feature at the current step if ``streaming=True``, else final latent features
                - Predicted audio feature sequence so far as a List if ``streaming=True``, else as a concatenated Tensor
        """
        B, T, P, D = feat.shape
        use_dual = cf_prefix is not None and float(dual_lambda) != 0.0
        if dual_mix_site not in ("velocity", "mu"):
            raise ValueError(f"dual_mix_site must be 'velocity' or 'mu', got {dual_mix_site!r}")
        if use_dual and dual_mix_site == "mu" and open_kv:
            raise ValueError("dual_mix_site='mu' and open_kv=True are mutually exclusive")

        if self.config.lm_config.use_mup:
            scale_emb = self.config.lm_config.scale_emb
        else:
            scale_emb = 1.0

        def prefill_into(text_t, text_m, feat_t, feat_m, base_cache, res_cache):
            prefill_encoder = getattr(self, "_feat_encoder_raw", self.feat_encoder)
            feat_embed = self.enc_to_lm_proj(prefill_encoder(feat_t))
            text_embed = self.base_lm.embed_tokens(text_t) * scale_emb
            combined_embed = text_m.unsqueeze(-1) * text_embed + feat_m.unsqueeze(-1) * feat_embed
            enc_outputs, kv_tuple = self.base_lm(inputs_embeds=combined_embed, is_causal=True)
            base_cache.fill_caches(kv_tuple)
            enc_outputs = self.fsq_layer(enc_outputs) * feat_m.unsqueeze(-1) + enc_outputs * text_m.unsqueeze(-1)
            lm_h = enc_outputs[:, -1, :]
            residual_in = self.fusion_concat_proj(
                torch.cat((enc_outputs, feat_m.unsqueeze(-1) * feat_embed), dim=-1)
            )
            residual_enc, residual_kv = self.residual_lm(inputs_embeds=residual_in, is_causal=True)
            res_cache.fill_caches(residual_kv)
            text_weights = text_m.to(enc_outputs).unsqueeze(-1)
            text_summary = (enc_outputs * text_weights).sum(dim=1) / text_weights.sum(dim=1).clamp(min=1.0)
            return lm_h, residual_enc[:, -1, :], text_summary

        def summarize_plan_prefix(prefix):
            text_t, text_m, feat_t, feat_m = prefix
            prefill_encoder = getattr(self, "_feat_encoder_raw", self.feat_encoder)
            feat_embed = self.enc_to_lm_proj(prefill_encoder(feat_t))
            text_embed = self.base_lm.embed_tokens(text_t) * scale_emb
            combined_embed = text_m.unsqueeze(-1) * text_embed + feat_m.unsqueeze(-1) * feat_embed
            enc_outputs, _ = self.base_lm(inputs_embeds=combined_embed, is_causal=True)
            enc_outputs = self.fsq_layer(enc_outputs) * feat_m.unsqueeze(-1) + enc_outputs * text_m.unsqueeze(-1)
            weights = text_m.to(enc_outputs).unsqueeze(-1)
            return (enc_outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        def _snapshot_cache(cache):
            """Copy only the populated prefix of a static cache for an experiment retry."""
            length = int(cache.current_length)
            values = cache.kv_cache[..., :length, :].clone()
            return length, values

        def _restore_cache(cache, snapshot):
            length, values = snapshot
            if values.numel() > 0:
                cache.kv_cache[..., :length, :] = values
            cache.current_length = length

        def step_pair(curr_embed, base_cache, res_cache, step_index=None):
            """Run one autoregressive step, optionally replaying it after a rollback request.

            ``experimental_step_controller`` is deliberately opt-in.  It is used by the
            research preview to make rollback measurements causal: both the base and
            residual KV caches are snapshotted before the token, and a requested retry
            restores both snapshots before the same token is evaluated again.
            """
            controller = experimental_step_controller
            retry_count = 0
            while True:
                base_snapshot = _snapshot_cache(base_cache) if controller is not None else None
                res_snapshot = _snapshot_cache(res_cache) if controller is not None else None
                if controller is not None and hasattr(controller, "begin_step"):
                    controller.begin_step(step_index, retry_count)

                old_b, old_r = self.base_lm.kv_cache, self.residual_lm.kv_cache
                self.base_lm.kv_cache = base_cache
                self.residual_lm.kv_cache = res_cache
                try:
                    pos_b = torch.tensor([base_cache.step()], device=curr_embed.device)
                    lm_h = self.base_lm.forward_step(curr_embed[:, 0, :], pos_b).clone()
                    lm_h = self.fsq_layer(lm_h)
                    res_in = self.fusion_concat_proj(torch.cat((lm_h, curr_embed[:, 0, :]), dim=-1))
                    pos_r = torch.tensor([res_cache.step()], device=curr_embed.device)
                    res_h = self.residual_lm.forward_step(res_in, pos_r).clone()
                finally:
                    self.base_lm.kv_cache = old_b
                    self.residual_lm.kv_cache = old_r

                should_retry = False
                if controller is not None and hasattr(controller, "end_step"):
                    should_retry = bool(
                        controller.end_step(
                            step_index,
                            retry_count,
                            lm_h,
                            res_h,
                            base_snapshot,
                            res_snapshot,
                        )
                    )

                max_retries = int(getattr(controller, "max_retries", 0)) if controller is not None else 0
                if should_retry and retry_count < max_retries:
                    _restore_cache(base_cache, base_snapshot)
                    _restore_cache(res_cache, res_snapshot)
                    retry_count += 1
                    if controller is not None and hasattr(controller, "prepare_retry"):
                        controller.prepare_retry(step_index, retry_count)
                    continue

                if controller is not None and hasattr(controller, "finish_step"):
                    controller.finish_step(step_index, retry_count)
                return lm_h, res_h

        prefix_feat_cond = feat[:, -1, ...]
        has_continuation_audio = feat_mask[0, -1].item() == 1
        context_len = 0
        if has_continuation_audio:
            audio_indices = feat_mask.squeeze(0).nonzero(as_tuple=True)[0]
            context_len = min(streaming_prefix_len - 1, len(audio_indices))
            last_audio_indices = audio_indices[-context_len:]
            pred_feat_seq = list(feat[:, last_audio_indices, :, :].split(1, dim=1))
        else:
            pred_feat_seq = []

        def _mark(slot: str) -> None:
            if experimental_trace is None:
                return
            if torch.cuda.is_available() and str(getattr(self, "device", "")).startswith("cuda"):
                torch.cuda.synchronize()
            experimental_trace.setdefault("_timing_marks_s", {})[slot] = time.perf_counter()

        _mark("inference_start")
        cross_base_cache = self.base_lm.kv_cache
        cross_res_cache = self.residual_lm.kv_cache
        lm_hidden, residual_hidden, current_text_summary = prefill_into(
            text, text_mask, feat, feat_mask, cross_base_cache, cross_res_cache
        )
        if experimental_branch_controller is not None:
            initialize = getattr(experimental_branch_controller, "initialize", None)
            if initialize is None:
                raise TypeError("experimental_branch_controller must provide initialize")
            initialize(lm_hidden, residual_hidden, cross_base_cache, cross_res_cache)
        _mark("prefill_done")

        if experimental_trace is not None:
            experimental_trace["max_len_patches"] = int(max_len)
            experimental_trace["min_len_patches"] = int(min_len)
            experimental_trace["stop_reason"] = "max_len"
            experimental_trace.pop("stop_trigger_patch", None)

        plan_state = None
        plan_enabled = self.prosody_plan is not None and experimental_plan_initial_prefix is not None
        if plan_enabled:
            initial_text_summary = summarize_plan_prefix(experimental_plan_initial_prefix)
            batch = int(current_text_summary.shape[0])
            event = torch.zeros(batch, device=current_text_summary.device, dtype=torch.long)
            budget = torch.full(
                (batch,), float(experimental_plan_budget_sec), device=current_text_summary.device,
                dtype=current_text_summary.dtype,
            )
            plan_state = self.prosody_plan.initial_state(
                batch, device=current_text_summary.device, dtype=current_text_summary.dtype
            )
            plan_state = self.prosody_plan.update(
                initial_text_summary,
                event,
                budget,
                plan_state,
                available_text_version=0,
                mode=self.prosody_plan_mode,
            )
            initial_plan_norm = float(plan_state.value.float().norm(dim=-1).mean().item())
            prefix_diag = dict(getattr(self.prosody_plan, "last_diagnostics", {}) or {})
            plan_state = self.prosody_plan.update(
                current_text_summary,
                event,
                budget,
                plan_state,
                available_text_version=1,
                mode=self.prosody_plan_mode,
            )
            current_diag = dict(getattr(self.prosody_plan, "last_diagnostics", {}) or {})
            if experimental_trace is not None:
                experimental_trace.update(
                    {
                        "plan_enabled": True,
                        "plan_mode": self.prosody_plan_mode,
                        "plan_budget_sec": float(experimental_plan_budget_sec),
                        "plan_budget_mode": self.prosody_plan_budget_mode,
                        "plan_initial_version": 0,
                        "plan_current_version": 1,
                        "initial_text_summary_norm": float(initial_text_summary.float().norm(dim=-1).mean().item()),
                        "current_text_summary_norm": float(current_text_summary.float().norm(dim=-1).mean().item()),
                        "initial_plan_norm": initial_plan_norm,
                        "current_plan_norm": float(plan_state.value.float().norm(dim=-1).mean().item()),
                        "prefix_gate_mean": prefix_diag.get("gate_mean"),
                        "current_gate_mean": current_diag.get("gate_mean"),
                        "current_proposal_norm": current_diag.get("proposal_norm"),
                        "to_dit_weight_norm": float(self.prosody_plan.to_dit.weight.detach().float().norm().item()),
                        "injection_calls": 0,
                    }
                )
        elif experimental_trace is not None:
            experimental_trace.update({"plan_enabled": False, "injection_calls": 0})
        _mark("plan_done")

        cf_lm_hidden = cf_res_hidden = None
        cf_base_cache = cf_res_cache = None
        if use_dual:
            cf_text, cf_text_mask, cf_feat, cf_feat_mask = cf_prefix
            cf_base_cache = self.base_lm.make_cache(
                1, cross_base_cache.max_length, feat.device, get_dtype(self.config.dtype)
            )
            cf_res_cache = self.residual_lm.make_cache(
                1, cross_res_cache.max_length, feat.device, get_dtype(self.config.dtype)
            )
            cf_lm_hidden, cf_res_hidden, _ = prefill_into(
                cf_text, cf_text_mask, cf_feat, cf_feat_mask, cf_base_cache, cf_res_cache
            )

        def _record_causal_state(patch_index: int, lm_h: torch.Tensor, res_h: torch.Tensor) -> None:
            """Save the causal state available immediately before a patch is decoded.

            This is opt-in because copying hidden states to CPU adds overhead.  The
            state for patch ``i`` is recorded before the LocDiT call for that patch,
            so labels attached to an error first appearing in patch ``i`` cannot use
            information from the patch that already contains the error.
            """
            if experimental_trace is None or not experimental_trace.get("record_causal_states", False):
                return
            if lm_h.ndim != 2 or res_h.ndim != 2:
                raise RuntimeError(
                    f"Expected [batch, hidden] causal states, got {tuple(lm_h.shape)} and {tuple(res_h.shape)}"
                )
            state = {
                "patch_index": int(patch_index),
                "generated_prefix_patches": int(patch_index),
                "lm_hidden": lm_h.detach().float().cpu().clone(),
                "residual_hidden": res_h.detach().float().cpu().clone(),
            }
            if lm_h.shape[0] == 1:
                stop_logits = self.stop_head(self.stop_actn(self.stop_proj(lm_h)))[0].detach().float().cpu()
                state["stop_logits"] = stop_logits.clone()
                state["stop_probability"] = float(torch.softmax(stop_logits, dim=-1)[1].item())
            experimental_trace.setdefault("_causal_states", []).append(state)

        for i in tqdm(range(max_len)):
            _record_causal_state(i, lm_hidden, residual_hidden)
            if experimental_branch_controller is not None:
                observe_stop = getattr(experimental_branch_controller, "observe_stop_signal", None)
                if observe_stop is not None:
                    stop_logits_before_patch = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden))).detach()
                    observe_stop(i, stop_logits_before_patch)
            dit_hidden = torch.cat(
                (self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden)), dim=-1
            )
            if plan_state is not None:
                unconditioned = dit_hidden
                dit_hidden = self.prosody_plan.condition_future(dit_hidden, plan_state)
                if experimental_trace is not None:
                    delta = (dit_hidden - unconditioned).float()
                    experimental_trace["injection_calls"] += 1
                    delta_norm = float(delta.norm(dim=-1).mean().item())
                    experimental_trace.setdefault("first_delta_condition_norm", delta_norm)
                    experimental_trace["last_delta_condition_norm"] = delta_norm
                    experimental_trace["max_delta_condition_norm"] = max(
                        float(experimental_trace.get("max_delta_condition_norm", 0.0)), delta_norm
                    )
                    experimental_trace["condition_norm_before"] = float(
                        unconditioned.float().norm(dim=-1).mean().item()
                    )
                    experimental_trace["condition_norm_after"] = float(
                        dit_hidden.float().norm(dim=-1).mean().item()
                    )
            dit_hidden = self._apply_local_e1(dit_hidden)
            if experimental_branch_controller is not None:
                before_patch = getattr(experimental_branch_controller, "before_patch", None)
                if before_patch is None:
                    raise TypeError("experimental_branch_controller must provide before_patch")
                dit_hidden, prefix_feat_cond = before_patch(dit_hidden, prefix_feat_cond, i)
            if experimental_condition_controller is not None:
                override = getattr(experimental_condition_controller, "override", None)
                if override is None:
                    raise TypeError("experimental_condition_controller must provide override(mu, cond, patch_index)")
                dit_hidden, prefix_feat_cond = override(dit_hidden, prefix_feat_cond, i)
            mu_cf = None
            if use_dual:
                mu_cf = torch.cat(
                    (self.lm_to_dit_proj(cf_lm_hidden), self.res_to_dit_proj(cf_res_hidden)), dim=-1
                )
            if use_dual and dual_mix_site == "mu":
                lam = float(dual_lambda)
                mu_mix = (1.0 - lam) * dit_hidden + lam * mu_cf
                pred_feat = self.feat_decoder(
                    mu=mu_mix,
                    patch_size=self.patch_size,
                    cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                    temperature=temperature,
                    mu_cf=None,
                    dual_lambda=0.0,
                    t_window_frac=None,
                    use_cfg_zero_star=use_cfg_zero_star,
                ).transpose(1, 2)
            else:
                pred_feat = self.feat_decoder(
                    mu=dit_hidden,
                    patch_size=self.patch_size,
                    cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                    temperature=temperature,
                    mu_cf=mu_cf,
                    dual_lambda=float(dual_lambda) if use_dual else 0.0,
                    t_window_frac=t_window_frac if use_dual else None,
                    use_cfg_zero_star=use_cfg_zero_star,
                ).transpose(1, 2)

            if use_dual and open_kv:
                fr_feat = self.feat_decoder(
                    mu=dit_hidden,
                    patch_size=self.patch_size,
                    cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                    temperature=temperature,
                    mu_cf=None,
                    dual_lambda=0.0,
                    t_window_frac=None,
                    use_cfg_zero_star=use_cfg_zero_star,
                ).transpose(1, 2)
                en_feat = self.feat_decoder(
                    mu=mu_cf,
                    patch_size=self.patch_size,
                    cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                    n_timesteps=inference_timesteps,
                    cfg_value=cfg_value,
                    temperature=temperature,
                    mu_cf=None,
                    dual_lambda=0.0,
                    t_window_frac=None,
                    use_cfg_zero_star=use_cfg_zero_star,
                ).transpose(1, 2)
                curr_embed_fr = self.enc_to_lm_proj(self.feat_encoder(fr_feat.unsqueeze(1)))
                curr_embed_en = self.enc_to_lm_proj(self.feat_encoder(en_feat.unsqueeze(1)))

            pred_feat_seq.append(pred_feat.unsqueeze(1))
            prefix_feat_cond = pred_feat
            if i == 0:
                _mark("first_patch_done")

            if streaming:
                feat_pred = rearrange(pred_feat.unsqueeze(1), "b t p d -> b d (t p)", b=B, p=self.patch_size)
                yield feat_pred, pred_feat_seq, context_len
                if len(pred_feat_seq) > streaming_prefix_len:
                    pred_feat_seq = pred_feat_seq[-streaming_prefix_len:]

            stop_flag = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden))).argmax(dim=-1)[0].cpu().item()
            if i > min_len and stop_flag == 1:
                if experimental_trace is not None:
                    experimental_trace["stop_trigger_patch"] = i + 1
                    experimental_trace["stop_reason"] = "stop_head"
                break

            if use_dual and open_kv:
                lm_hidden, residual_hidden = step_pair(curr_embed_fr, cross_base_cache, cross_res_cache, i)
                cf_lm_hidden, cf_res_hidden = step_pair(curr_embed_en, cf_base_cache, cf_res_cache, i)
            else:
                curr_embed = self.enc_to_lm_proj(self.feat_encoder(pred_feat.unsqueeze(1)))
                lm_hidden, residual_hidden = step_pair(curr_embed, cross_base_cache, cross_res_cache, i)
                if use_dual:
                    cf_lm_hidden, cf_res_hidden = step_pair(curr_embed, cf_base_cache, cf_res_cache, i)
                if experimental_branch_controller is not None:
                    after_patch = getattr(experimental_branch_controller, "after_patch", None)
                    if after_patch is None:
                        raise TypeError("experimental_branch_controller must provide after_patch")
                    lm_hidden, residual_hidden = after_patch(
                        lm_hidden,
                        residual_hidden,
                        cross_base_cache,
                        cross_res_cache,
                        i + 1,
                    )

        if not streaming:
            pred_feat_seq = torch.cat(pred_feat_seq, dim=1)  # b, t, p, d
            feat_pred = rearrange(pred_feat_seq, "b t p d -> b d (t p)", b=B, p=self.patch_size)
            generated_feat = pred_feat_seq[:, context_len:, :, :].squeeze(0).cpu()
            if experimental_trace is not None:
                experimental_trace["generated_patches"] = int(generated_feat.shape[0])
                experimental_trace["context_patches"] = int(context_len)
                if experimental_trace.get("record_generated_features", False):
                    # Keep the generated latent sequence separate from the JSON
                    # trace.  Runners can persist this tensor for causal onset
                    # annotation without rerunning the autoregressive model.
                    experimental_trace["_generated_features"] = generated_feat.detach().float().clone()
                _mark("loop_done")
                marks = experimental_trace.pop("_timing_marks_s", {})
                start = marks.get("inference_start")
                prefill = marks.get("prefill_done")
                plan = marks.get("plan_done")
                first = marks.get("first_patch_done")
                loop = marks.get("loop_done")
                n_new = int(generated_feat.shape[0])
                subsequent_patches = max(0, n_new - 1)
                subsequent_s = None if first is None or loop is None else loop - first
                experimental_trace["timing"] = {
                    "prefill_ms": None if start is None or prefill is None else 1000.0 * (prefill - start),
                    "plan_ms": None if prefill is None or plan is None else 1000.0 * (plan - prefill),
                    "first_patch_ms": None if plan is None or first is None else 1000.0 * (first - plan),
                    "subsequent_patches_ms": None if subsequent_s is None else 1000.0 * subsequent_s,
                    "subsequent_per_patch_ms": None
                    if subsequent_s is None or subsequent_patches <= 0
                    else 1000.0 * subsequent_s / subsequent_patches,
                    "generate_loop_ms": None if plan is None or loop is None else 1000.0 * (loop - plan),
                    "n_generated_patches": n_new,
                    "n_subsequent_patches": subsequent_patches,
                    "cuda_synchronized": True,
                    "software_play_start_ms": None,
                }
            yield feat_pred, generated_feat, context_len

    @classmethod
    def from_local(
        cls,
        path: str,
        optimize: bool = True,
        training: bool = False,
        device: str | None = None,
        lora_config: LoRAConfig = None,
    ):
        with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as _cfg_f:
            config = VoxCPMConfig.model_validate_json(_cfg_f.read())
        tokenizer = LlamaTokenizerFast.from_pretrained(path)
        audio_vae_config = getattr(config, "audio_vae_config", None)
        audio_vae = AudioVAEV2(config=audio_vae_config) if audio_vae_config else AudioVAEV2()
        # Try to load AudioVAE from safetensors first, fallback to pytorch
        audiovae_safetensors_path = os.path.join(path, "audiovae.safetensors")
        audiovae_pth_path = os.path.join(path, "audiovae.pth")
        if os.path.exists(audiovae_safetensors_path) and SAFETENSORS_AVAILABLE:
            print(f"Loading AudioVAE from safetensors: {audiovae_safetensors_path}", file=sys.stderr)
            vae_state_dict = load_file(audiovae_safetensors_path, device="cpu")
        elif os.path.exists(audiovae_pth_path):
            print(f"Loading AudioVAE from pytorch: {audiovae_pth_path}", file=sys.stderr)
            checkpoint = torch.load(
                audiovae_pth_path,
                map_location="cpu",
                weights_only=True,
            )
            vae_state_dict = checkpoint.get("state_dict", checkpoint)
        else:
            raise FileNotFoundError(
                f"AudioVAE checkpoint not found. Expected either {audiovae_safetensors_path} or {audiovae_pth_path}"
            )

        # Try to load from safetensors first, fallback to pytorch_model.bin
        safetensors_path = os.path.join(path, "model.safetensors")
        pytorch_model_path = os.path.join(path, "pytorch_model.bin")

        if os.path.exists(safetensors_path) and SAFETENSORS_AVAILABLE:
            print(f"Loading model from safetensors: {safetensors_path}", file=sys.stderr)
            model_state_dict = load_file(safetensors_path)
        elif os.path.exists(pytorch_model_path):
            print(f"Loading model from pytorch_model.bin: {pytorch_model_path}", file=sys.stderr)
            checkpoint = torch.load(
                pytorch_model_path,
                map_location="cpu",
                weights_only=True,
            )
            model_state_dict = checkpoint.get("state_dict", checkpoint)
        else:
            raise FileNotFoundError(f"Model file not found. Expected either {safetensors_path} or {pytorch_model_path}")

        # Auto-detect ECAPA reference prefix checkpoint (B2-F experiments)
        has_spk_to_feat = any(k.startswith("spk_to_feat.") for k in model_state_dict.keys())
        if has_spk_to_feat:
            print("[from_local] Detected spk_to_feat weights; enabling ECAPA reference prefix.", file=sys.stderr)
            config.use_ecapa_ref_prefix = True

        model = cls(config, tokenizer, audio_vae, lora_config, device=device)
        if not training:
            lm_dtype = get_dtype(model.config.dtype)
            model = model.to(lm_dtype)
        else:  # training mode
            for name, param in model.named_parameters():
                if "audio_vae" in name:  # freeze VAE weights
                    param.requires_grad = False
                    continue
                if lora_config is not None:
                    if "lora" not in name:  # freeze non-LoRA weights
                        param.requires_grad = False
        model.audio_vae = model.audio_vae.to(torch.float32)

        for kw, val in vae_state_dict.items():
            model_state_dict[f"audio_vae.{kw}"] = val

        # LoRALinear keeps weight/bias compatible with nn.Linear but adds
        # lora_A/lora_B, which are absent from base pretrained checkpoints.
        model.load_state_dict(model_state_dict, strict=False)
        if training:
            return model
        return model.to(model.device).eval().optimize(disable=not optimize)

    # ------------------------------------------------------------------ #
    # LoRA Weight Management
    # ------------------------------------------------------------------ #
    def _iter_lora_modules(self):
        """Iterate over all LoRA modules."""
        from ..modules.layers.lora import LoRALinear

        for module in self.modules():
            if isinstance(module, LoRALinear):
                yield module

    def load_lora_weights(self, lora_path: str, device: str = None):
        """
        Load LoRA weights from file, supports calling after torch.compile.
        Uses named_parameters() to handle compile's _orig_mod wrapper.
        Supports both safetensors and pytorch formats.

        Args:
            lora_path: Checkpoint path (directory or .safetensors/.ckpt file)
            device: Target device, defaults to model's current device
        Returns:
            tuple: (loaded_keys, skipped_keys)
        """
        from pathlib import Path

        device = device or self.device
        lora_p = Path(lora_path)

        # Try safetensors first, then fallback to .ckpt
        if lora_p.is_dir():
            safetensors_file = lora_p / "lora_weights.safetensors"
            ckpt_file = lora_p / "lora_weights.ckpt"
        else:
            safetensors_file = lora_p if lora_p.suffix == ".safetensors" else None
            ckpt_file = lora_p if lora_p.suffix in [".ckpt", ".pth"] else None

        # Load from safetensors if available
        if safetensors_file and safetensors_file.exists() and SAFETENSORS_AVAILABLE:
            state_dict = load_file(str(safetensors_file), device=device)
        elif ckpt_file and ckpt_file.exists():
            ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
            state_dict = ckpt.get("state_dict", ckpt)
        else:
            raise FileNotFoundError(f"LoRA checkpoint not found. Expected either {safetensors_file} or {ckpt_file}")

        # Build param mapping (handle torch.compile's _orig_mod prefix)
        model_params = dict(self.named_parameters())
        key_mapping = {k.replace("._orig_mod.", "."): k for k in model_params if "._orig_mod." in k}

        loaded_keys, skipped_keys = [], []
        for key, value in state_dict.items():
            target_key = key if key in model_params else key_mapping.get(key)
            if target_key:
                model_params[target_key].data.copy_(value.to(device))
                loaded_keys.append(key)
            else:
                skipped_keys.append(key)

        from ..modules.layers.lora import extra_state_keys_from_lora_dir

        missing_extra = [k for k in extra_state_keys_from_lora_dir(lora_path) if k not in loaded_keys]
        if missing_extra:
            raise RuntimeError(
                f"checkpoint extra_state_keys were not loaded from {lora_path}: {missing_extra}. "
                "Training saved non-LoRA modules (e.g. stop_proj/stop_head) that eval must restore."
            )

        return loaded_keys, skipped_keys

    def set_lora_enabled(self, enabled: bool):
        """Enable/disable all LoRA layers."""
        for module in self._iter_lora_modules():
            module.set_enabled(enabled)

    def reset_lora_weights(self):
        """Reset all LoRA weights (A: kaiming, B: zeros), effectively unloading LoRA."""
        for module in self._iter_lora_modules():
            module.reset_lora_parameters()

    def get_lora_state_dict(self) -> dict:
        """Get all LoRA parameters (lora_A/lora_B)."""
        return {name: param.data.clone() for name, param in self.named_parameters() if "lora_" in name}
