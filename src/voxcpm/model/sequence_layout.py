"""Packed token / feature layout shared by VoxCPM2 inference and training.

Inference ``ref_continuation`` (``_materialize_prefix``) is:

    [103, ref, 104, text, 101, committed_prompt]

Training then appends the supervised tail:

    [..., target, 102]

with ``loss_mask=0`` on committed prompt and ``loss_mask=1`` on target.

Concatenating speaker-ref + commit into ``ref_audio`` is a different graph
(commit sits *before* text / ``audio_start``) and must not be used for S-cont.
"""

from __future__ import annotations

from typing import Optional

import torch

AUDIO_START_ID = 101
AUDIO_END_ID = 102
REF_START_ID = 103
REF_END_ID = 104


def _z(n: int, patch_size: int, feat_dim: int, *, dtype, device) -> torch.Tensor:
    return torch.zeros((n, patch_size, feat_dim), dtype=dtype, device=device)


def _ids(*values: int, device) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.int32, device=device)


def empty_feats(patch_size: int, feat_dim: int, *, dtype=torch.float32, device=None) -> torch.Tensor:
    device = device or torch.device("cpu")
    return _z(0, patch_size, feat_dim, dtype=dtype, device=device)


def build_ref_continuation_prefix(
    text_ids: torch.Tensor,
    ref_feats: torch.Tensor,
    prompt_feats: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match ``VoxCPM2Model._materialize_prefix(..., mode=ref_continuation)``.

    Args:
        text_ids: 1-D token ids for the text prefix. Must **not** include 101.
        ref_feats: ``[R, P, D]`` speaker-reference VAE patches (not commit).
        prompt_feats: ``[C, P, D]`` committed audio after ``audio_start``.
            Use a 0-length tensor when there is no continuation prompt.

    Returns:
        text_tokens, audio_feats, text_mask, audio_mask (all unbatched).
        Layout::

            tokens: [103, 0×R, 104, text, 101, 0×C]
            feats:  [0,   ref,  0,   0×T,  0,   prompt]
    """
    if text_ids.ndim != 1:
        raise ValueError(f"text_ids must be 1-D, got {tuple(text_ids.shape)}")
    if ref_feats.ndim != 3:
        raise ValueError(f"ref_feats must be [R,P,D], got {tuple(ref_feats.shape)}")
    if prompt_feats.ndim != 3:
        raise ValueError(f"prompt_feats must be [C,P,D], got {tuple(prompt_feats.shape)}")

    device = text_ids.device
    dtype = ref_feats.dtype
    patch_size, feat_dim = int(ref_feats.size(-2)), int(ref_feats.size(-1))
    ref_len = int(ref_feats.size(0))
    prompt_len = int(prompt_feats.size(0))
    text_len = int(text_ids.numel())
    text_ids = text_ids.to(device=device, dtype=torch.int32)
    ref_feats = ref_feats.to(device=device, dtype=dtype)
    prompt_feats = prompt_feats.to(device=device, dtype=dtype)

    z1 = _z(1, patch_size, feat_dim, dtype=dtype, device=device)
    tokens = torch.cat(
        [
            _ids(REF_START_ID, device=device),
            torch.zeros(ref_len, dtype=torch.int32, device=device),
            _ids(REF_END_ID, device=device),
            text_ids,
            _ids(AUDIO_START_ID, device=device),
            torch.zeros(prompt_len, dtype=torch.int32, device=device),
        ]
    )
    audio_feats = torch.cat(
        [
            z1,
            ref_feats,
            z1,
            _z(text_len, patch_size, feat_dim, dtype=dtype, device=device),
            z1,
            prompt_feats,
        ],
        dim=0,
    )
    text_mask = torch.cat(
        [
            torch.ones(1, dtype=torch.int32, device=device),
            torch.zeros(ref_len, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
            torch.ones(text_len, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
            torch.zeros(prompt_len, dtype=torch.int32, device=device),
        ]
    )
    audio_mask = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(ref_len, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(text_len, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.ones(prompt_len, dtype=torch.int32, device=device),
        ]
    )
    return tokens, audio_feats, text_mask, audio_mask


def append_target_audio(
    text_tokens: torch.Tensor,
    audio_feats: torch.Tensor,
    text_mask: torch.Tensor,
    audio_mask: torch.Tensor,
    target_feats: torch.Tensor,
    *,
    target_loss: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append ``[target, 102]`` after an inference-compatible prefix.

    Loss is 0 on the whole prefix (including committed prompt) and 1 on target
    patches when ``target_loss`` is true. Stop label sits on the last target
    patch (index ``-2``).
    """
    if target_feats.ndim != 3:
        raise ValueError(f"target_feats must be [A,P,D], got {tuple(target_feats.shape)}")
    device = text_tokens.device
    dtype = audio_feats.dtype
    patch_size, feat_dim = int(audio_feats.size(-2)), int(audio_feats.size(-1))
    tgt_len = int(target_feats.size(0))
    prefix_len = int(text_tokens.numel())
    target_feats = target_feats.to(device=device, dtype=dtype)

    z1 = _z(1, patch_size, feat_dim, dtype=dtype, device=device)
    text_tokens = torch.cat(
        [
            text_tokens,
            torch.zeros(tgt_len, dtype=torch.int32, device=device),
            _ids(AUDIO_END_ID, device=device),
        ]
    )
    audio_feats = torch.cat([audio_feats, target_feats, z1], dim=0)
    text_mask = torch.cat(
        [
            text_mask,
            torch.zeros(tgt_len, dtype=torch.int32, device=device),
            torch.ones(1, dtype=torch.int32, device=device),
        ]
    )
    audio_mask = torch.cat(
        [
            audio_mask,
            torch.ones(tgt_len, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        ]
    )
    loss_on = torch.ones(tgt_len, dtype=torch.int32, device=device) if target_loss else torch.zeros(
        tgt_len, dtype=torch.int32, device=device
    )
    loss_mask = torch.cat(
        [
            torch.zeros(prefix_len, dtype=torch.int32, device=device),
            loss_on,
            torch.zeros(1, dtype=torch.int32, device=device),
        ]
    )
    labels = torch.zeros(text_tokens.numel(), dtype=torch.int32, device=device)
    if tgt_len > 0:
        labels[prefix_len + tgt_len - 1] = 1
    return text_tokens, audio_feats, text_mask, audio_mask, loss_mask, labels


def pack_ref_prompt_target(
    text_ids: torch.Tensor,
    ref_feats: torch.Tensor,
    target_feats: torch.Tensor,
    prompt_feats: Optional[torch.Tensor] = None,
    *,
    target_loss: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Training pack: inference prefix + supervised target.

    ``prompt_feats`` is committed audio after ``audio_start`` (S-cont). Omit it
    for ordinary clone TTS / S-full / L (loss on the whole target wav).
    """
    if prompt_feats is None:
        prompt_feats = empty_feats(
            int(ref_feats.size(-2)),
            int(ref_feats.size(-1)),
            dtype=ref_feats.dtype,
            device=text_ids.device,
        )
    prefix = build_ref_continuation_prefix(text_ids, ref_feats, prompt_feats)
    return append_target_audio(*prefix, target_feats, target_loss=target_loss)


def prefix_len_before_target(text_ids_len: int, ref_len: int, prompt_len: int) -> int:
    """Index of the first target patch = length of the inference prefix."""
    return 1 + ref_len + 1 + text_ids_len + 1 + prompt_len
