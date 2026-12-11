"""Native D24 BETA acoustic backend.

The BETA backend replaces the VoxCPM2 AudioVAE with the frozen D24 decoder
and its ``mix-2k`` weights.  It is intentionally separate from ``c0a``:
there is no 48 kHz decode, resampler, or repair network in this path.

The binary delivery bundle is kept outside the Python package and selected by
``beta_bundle`` or ``VOXCPM_BETA_BUNDLE``.  This keeps the public API usable
with a normal VoxCPM checkout while making the large, frozen artifacts
explicit at the point where BETA is enabled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from .audiovae.audio_vae_v2 import AudioVAE, AudioVAEConfig

BETA_SAMPLE_RATE = 24_000
BETA_INPUT_SAMPLE_RATE = 16_000
BETA_LATENT_DIM = 64
BETA_PATCH_SIZE = 4
BETA_ENCODE_CHUNK_SIZE = 640
BETA_DECODE_CHUNK_SIZE = 960

ENV_BETA_BUNDLE = "VOXCPM_BETA_BUNDLE"
ENV_BETA_CKPT = "VOXCPM_BETA_CKPT"

DEFAULT_BETA_BUNDLE = (
    Path(__file__).resolve().parents[3] / "vae_zyz" / "delivery" / "beta_mix2k"
)

_D24_CONFIG = Path("payload") / "d24" / "config.json"
_D24_INIT = Path("payload") / "d24" / "audiovae_d24_init.pt"
_D24_MIGRATION = Path("payload") / "d24" / "beta_d24_migration_manifest.json"
_CANDIDATE_CKPT = Path("payload") / "beta_mix2k.pt"


def resolve_beta_bundle(explicit: str | Path | None = None) -> Path:
    """Resolve the BETA delivery directory without silently selecting a fallback."""

    raw = explicit if explicit is not None else os.environ.get(ENV_BETA_BUNDLE)
    bundle = Path(raw).expanduser() if raw else DEFAULT_BETA_BUNDLE
    bundle = bundle.resolve()
    if not bundle.is_dir():
        raise FileNotFoundError(
            f"BETA bundle not found: {bundle}. "
            f"Provide beta_bundle or set {ENV_BETA_BUNDLE}."
        )
    return bundle


def resolve_beta_ckpt(
    explicit: str | Path | None = None,
    *,
    bundle: str | Path | None = None,
) -> Path:
    """Resolve the candidate checkpoint; rollback weights must be selected explicitly."""

    if explicit is not None:
        ckpt = Path(explicit).expanduser().resolve()
    else:
        env_ckpt = os.environ.get(ENV_BETA_CKPT)
        ckpt = Path(env_ckpt).expanduser().resolve() if env_ckpt else None
        if ckpt is None:
            ckpt = resolve_beta_bundle(bundle) / _CANDIDATE_CKPT
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"BETA checkpoint not found: {ckpt}. "
            f"The default is the mix-2k candidate; set {ENV_BETA_CKPT} or pass beta_ckpt "
            "to select another D24 checkpoint explicitly."
        )
    return ckpt


def _bundle_file(bundle: Path, relative: Path) -> Path:
    path = bundle / relative
    if not path.is_file():
        raise FileNotFoundError(
            f"BETA bundle is incomplete: missing {path}. "
            "Run vae_zyz/scripts/build_beta_delivery.py or provide a complete bundle."
        )
    return path


def _state_dict(blob: Any) -> tuple[dict[str, torch.Tensor], int | None]:
    """Accept the frozen training blob, the slim inference export, and tools."""

    step = None
    if isinstance(blob, dict):
        for key in ("model", "state_dict"):
            candidate = blob.get(key)
            if isinstance(candidate, dict):
                raw_step = blob.get("step")
                step = None if raw_step is None else int(raw_step)
                return candidate, step
    if isinstance(blob, dict):
        return blob, step
    raise TypeError(f"unsupported BETA checkpoint object: {type(blob)!r}")


INFER_FORMAT = "beta_infer_v1"


def _validate_d24_config(config: dict[str, Any], vae: AudioVAE) -> None:
    vae_cfg = config.get("audio_vae_config") or {}
    expected = {
        "sample_rate": BETA_INPUT_SAMPLE_RATE,
        "out_sample_rate": BETA_SAMPLE_RATE,
        "latent_dim": BETA_LATENT_DIM,
        "encoder_rates": [2, 5, 8, 8],
        "decoder_rates": [4, 6, 5, 2, 2, 2],
    }
    for key, value in expected.items():
        actual = vae_cfg.get(key)
        if actual != value:
            raise ValueError(f"BETA D24 config mismatch for {key}: expected {value!r}, got {actual!r}")

    actual_vae = {
        "sample_rate": int(vae.sample_rate),
        "out_sample_rate": int(vae.out_sample_rate),
        "latent_dim": int(vae.latent_dim),
        "chunk_size": int(vae.chunk_size),
        "decode_chunk_size": int(vae.decode_chunk_size),
    }
    actual_expected = {
        "sample_rate": BETA_INPUT_SAMPLE_RATE,
        "out_sample_rate": BETA_SAMPLE_RATE,
        "latent_dim": BETA_LATENT_DIM,
        "chunk_size": BETA_ENCODE_CHUNK_SIZE,
        "decode_chunk_size": BETA_DECODE_CHUNK_SIZE,
    }
    if actual_vae != actual_expected:
        raise ValueError(f"loaded BETA VAE is not D24: expected {actual_expected}, got {actual_vae}")


def load_beta_vae(
    ckpt: str | Path | None = None,
    *,
    bundle: str | Path | None = None,
    device: str = "cpu",
) -> tuple[AudioVAE, dict[str, Any]]:
    """Load the D24 config plus an explicit BETA checkpoint.

    ``ckpt=None`` means the bundle's ``mix-2k`` candidate.  The BETA20k
    rollback artifact is not selected implicitly; pass its path as ``ckpt``.

    Two payload forms are accepted. The slim ``beta_infer_v1`` export is a
    complete D24 state dict and loads directly (the D24 init weights are not
    needed). Legacy full training checkpoints keep the documented init-first
    double load for backward compatibility.
    """

    bundle_path = resolve_beta_bundle(bundle)
    config_path = _bundle_file(bundle_path, _D24_CONFIG)
    migration_path = _bundle_file(bundle_path, _D24_MIGRATION)
    ckpt_path = resolve_beta_ckpt(ckpt, bundle=bundle_path)

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    vae_cfg = config.get("audio_vae_config") or {}
    # Build the VAE in fp32 regardless of any ambient default dtype (serving
    # stacks construct hosts under a bf16 default-dtype context). Decode is an
    # fp32 operation by product convention (see VoxCPM2Model decode call
    # sites); letting the module be created bf16 would silently downgrade the
    # freeze-validated D24 precision and later mismatch eager fp32 inputs.
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        vae = AudioVAE(config=AudioVAEConfig(**vae_cfg))
    finally:
        torch.set_default_dtype(prev_dtype)

    checkpoint_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state, step = _state_dict(checkpoint_blob)

    init_path: Path | None = None
    if isinstance(checkpoint_blob, dict) and checkpoint_blob.get("format") == INFER_FORMAT:
        # Slim inference export: the state dict is complete on its own, so the
        # init weights are not loaded (and not required in the bundle).
        vae.load_state_dict(state, strict=True)
    else:
        init_path = _bundle_file(bundle_path, _D24_INIT)
        init_state = torch.load(init_path, map_location="cpu", weights_only=True)
        vae.load_state_dict(init_state, strict=True)
        vae.load_state_dict(state, strict=True)
    _validate_d24_config(config, vae)
    vae.to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    info = {
        "bundle": str(bundle_path),
        "config_path": str(config_path),
        "init_path": str(init_path) if init_path is not None else None,
        "migration_manifest_path": str(migration_path),
        "ckpt_path": str(ckpt_path),
        "payload_format": (
            INFER_FORMAT
            if isinstance(checkpoint_blob, dict) and checkpoint_blob.get("format") == INFER_FORMAT
            else "full_checkpoint"
        ),
        "step": step,
        "sample_rate": int(vae.out_sample_rate),
        "input_sample_rate": int(vae.sample_rate),
        "latent_dim": int(vae.latent_dim),
        "chunk_size": int(vae.chunk_size),
        "decode_chunk_size": int(vae.decode_chunk_size),
    }
    return vae, info


class BetaAcousticBackend:
    """Native D24 VAE holder installed by :class:`voxcpm.core.VoxCPM`."""

    def __init__(self, vae: AudioVAE, info: dict[str, Any]):
        self.vae = vae
        self.info = dict(info)

    @classmethod
    def from_bundle(
        cls,
        *,
        bundle: str | Path | None = None,
        ckpt: str | Path | None = None,
        device: str = "cpu",
    ) -> "BetaAcousticBackend":
        vae, info = load_beta_vae(ckpt, bundle=bundle, device=device)
        return cls(vae, info)

    @property
    def sample_rate(self) -> int:
        return int(self.vae.out_sample_rate)
