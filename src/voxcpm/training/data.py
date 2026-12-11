import math
import random
import time
from typing import Dict, List, Optional, Tuple

import argbind
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, Dataset, DatasetDict, load_dataset
from torch.utils.data import Dataset as TorchDataset

from ..model.voxcpm import VoxCPMConfig
from ..modules.audiovae import AudioVAE
from .packers import AudioFeatureProcessingPacker

DEFAULT_TEXT_COLUMN = "text"
DEFAULT_AUDIO_COLUMN = "audio"
DEFAULT_REF_AUDIO_COLUMN = "ref_audio"
DEFAULT_PROMPT_AUDIO_COLUMN = "prompt_audio"
DEFAULT_REF_AUDIO_CANDIDATES_COLUMN = "ref_audio_candidates"
DEFAULT_REF_AUDIO_CANDIDATE_DURATIONS_COLUMN = "ref_audio_candidate_durations"
DEFAULT_ID_COLUMN = "dataset_id"
DEFAULT_VIEW_COLUMN = "view"
DEFAULT_S_KIND_COLUMN = "s_kind"


def view_key(view: Optional[str], s_kind: Optional[str]) -> str:
    """Collapse manifest view/s_kind into s_full / s_cont / l / other."""
    v = (view or "").strip().lower()
    k = (s_kind or "").strip().lower()
    if v in ("s", "silence", "manifold"):
        if k in ("cont", "s-cont", "continuation"):
            return "s_cont"
        return "s_full"
    if v in ("l", "lookahead"):
        return "l"
    if k:
        return f"{v}_{k}" if v else k
    return v or "other"


def _load_audio_path(path: str, target_sr: int = 16_000) -> Tuple[np.ndarray, int]:
    """Load a single audio file to a (array, sr) dict compatible with HF Audio."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        try:
            import librosa
            audio = librosa.resample(audio.astype(np.float64), orig_sr=sr, target_sr=target_sr)
        except Exception:
            pass
    return audio.astype(np.float32), target_sr


@argbind.bind()
def load_audio_text_datasets(
    train_manifest: str,
    val_manifest: str = "",
    text_column: str = DEFAULT_TEXT_COLUMN,
    audio_column: str = DEFAULT_AUDIO_COLUMN,
    ref_audio_column: str = DEFAULT_REF_AUDIO_COLUMN,
    dataset_id_column: str = DEFAULT_ID_COLUMN,
    sample_rate: int = 16_000,
    num_proc: int = 1,
) -> Tuple[Dataset, Optional[Dataset]]:
    data_files = {"train": train_manifest}
    if val_manifest:
        data_files["validation"] = val_manifest

    dataset_dict: DatasetDict = load_dataset("json", data_files=data_files)

    def prepare(ds: Dataset) -> Dataset:
        if audio_column not in ds.column_names:
            raise ValueError(f"Expected '{audio_column}' column in manifest.")
        ds = ds.cast_column(audio_column, Audio(sampling_rate=sample_rate))
        if audio_column != DEFAULT_AUDIO_COLUMN:
            ds = ds.rename_column(audio_column, DEFAULT_AUDIO_COLUMN)
        if text_column != DEFAULT_TEXT_COLUMN:
            ds = ds.rename_column(text_column, DEFAULT_TEXT_COLUMN)

        # ref_audio is optional — cast to Audio if the column exists
        ref_col = ref_audio_column if ref_audio_column in ds.column_names else DEFAULT_REF_AUDIO_COLUMN
        if ref_col in ds.column_names:
            ds = ds.cast_column(ref_col, Audio(sampling_rate=sample_rate))
            if ref_col != DEFAULT_REF_AUDIO_COLUMN:
                ds = ds.rename_column(ref_col, DEFAULT_REF_AUDIO_COLUMN)

        if DEFAULT_PROMPT_AUDIO_COLUMN in ds.column_names:
            # Mixed S/L joint manifests have null prompt_audio on S-full/L.
            # Keep paths as strings; HFVoxCPMDataset loads and slices on getitem.
            pass

        # ref_audio_candidates is a list of file paths; keep as-is so the
        # dataset wrapper can dynamically pick one per sample.
        if DEFAULT_REF_AUDIO_CANDIDATES_COLUMN in ds.column_names:
            pass  # do not cast to Audio
        if DEFAULT_REF_AUDIO_CANDIDATE_DURATIONS_COLUMN in ds.column_names:
            pass  # keep as list of floats

        if dataset_id_column and dataset_id_column in ds.column_names:
            if dataset_id_column != DEFAULT_ID_COLUMN:
                ds = ds.rename_column(dataset_id_column, DEFAULT_ID_COLUMN)
        else:
            ds = ds.add_column(DEFAULT_ID_COLUMN, [0] * len(ds))
        return ds

    train_ds = prepare(dataset_dict["train"])
    val_ds = prepare(dataset_dict["validation"]) if "validation" in dataset_dict else None
    return train_ds, val_ds


def compute_sample_lengths(
    ds: Dataset,
    audio_vae_fps: int = 25,
    patch_size: int = 1,
) -> List[int]:
    """
    预估每个样本经过 packer 之后的大致序列长度（text+audio），用于过滤超长样本。

    逻辑与 AudioFeatureProcessingPacker / AudioVAE 一致：
    - 文本长度: len(text_ids)
    - 音频长度:
        duration(s) * audio_vae_fps -> 近似 VAE 帧数 t_vae
        t_seq = ceil(t_vae / patch_size)
    - 无 ref_audio: text_len + t_seq + 2
    - 有 ref_audio: text_len + t_seq + ref_seq + 4
    - 另有 prompt_audio（S-cont 已提交段）: 再加上 prompt_seq

    Optimized: Use batch column access instead of iterating item by item.
    """
    text_ids_list = ds["text_ids"]
    text_lens = [len(t) for t in text_ids_list]

    has_duration = "duration" in ds.column_names
    if has_duration:
        durations = ds["duration"]
    else:
        durations = []
        for i in range(len(ds)):
            audio = ds[i][DEFAULT_AUDIO_COLUMN]
            durations.append(len(audio["array"]) / float(audio["sampling_rate"]))

    has_ref_audio = DEFAULT_REF_AUDIO_COLUMN in ds.column_names
    has_prompt_audio = DEFAULT_PROMPT_AUDIO_COLUMN in ds.column_names
    has_ref_candidates = DEFAULT_REF_AUDIO_CANDIDATES_COLUMN in ds.column_names
    ref_duration_col = "ref_duration" if "ref_duration" in ds.column_names else None
    has_candidate_durations = DEFAULT_REF_AUDIO_CANDIDATE_DURATIONS_COLUMN in ds.column_names
    has_prompt_duration = "prompt_duration" in ds.column_names

    lengths = []
    for i, (text_len, duration) in enumerate(zip(text_lens, durations)):
        t_vae = math.ceil(float(duration) * audio_vae_fps)
        t_seq = math.ceil(t_vae / patch_size)

        ref_seq = 0
        if has_ref_candidates:
            # Use the longest candidate duration as a conservative estimate.
            if has_candidate_durations:
                cand_durs = ds[i].get(DEFAULT_REF_AUDIO_CANDIDATE_DURATIONS_COLUMN) or []
                ref_dur = max(cand_durs) if cand_durs else None
            else:
                ref_dur = None
            if ref_dur is not None and float(ref_dur) > 0:
                ref_vae = math.ceil(float(ref_dur) * audio_vae_fps)
                ref_seq = math.ceil(ref_vae / patch_size)
        elif has_ref_audio:
            # Estimate ref_audio length; ref_audio is None for samples without it
            if ref_duration_col:
                ref_dur = ds[i].get(ref_duration_col)
            else:
                ref_item = ds[i].get(DEFAULT_REF_AUDIO_COLUMN)
                ref_dur = len(ref_item["array"]) / float(ref_item["sampling_rate"]) if ref_item else None
            if ref_dur is not None and float(ref_dur) > 0:
                ref_vae = math.ceil(float(ref_dur) * audio_vae_fps)
                ref_seq = math.ceil(ref_vae / patch_size)

        # +2 for 101/102; +2 more for 103/104 when ref_audio present
        overhead = 4 if ref_seq > 0 else 2
        prompt_seq = 0
        if has_prompt_audio:
            prompt_dur = None
            if has_prompt_duration:
                prompt_dur = ds[i].get("prompt_duration")
            if prompt_dur is None or float(prompt_dur or 0) <= 0:
                prompt_item = ds[i].get(DEFAULT_PROMPT_AUDIO_COLUMN)
                if isinstance(prompt_item, dict) and prompt_item.get("array") is not None:
                    prompt_dur = len(prompt_item["array"]) / float(prompt_item["sampling_rate"])
            if prompt_dur is not None and float(prompt_dur) > 0:
                prompt_seq = math.ceil(math.ceil(float(prompt_dur) * audio_vae_fps) / patch_size)
        total_len = text_len + t_seq + ref_seq + prompt_seq + overhead
        lengths.append(total_len)

    return lengths


class HFVoxCPMDataset(TorchDataset):
    """
    Thin wrapper around a tokenized HuggingFace dataset that returns
    PyTorch-friendly samples.
    """

    _SENTINEL = [-100.0]

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.has_ref_audio = DEFAULT_REF_AUDIO_COLUMN in dataset.column_names
        self.has_prompt_audio = DEFAULT_PROMPT_AUDIO_COLUMN in dataset.column_names
        self.has_ref_candidates = DEFAULT_REF_AUDIO_CANDIDATES_COLUMN in dataset.column_names
        self.has_view = DEFAULT_VIEW_COLUMN in dataset.column_names
        self.has_s_kind = DEFAULT_S_KIND_COLUMN in dataset.column_names

    def __len__(self):
        return len(self.dataset)

    def _pick_candidate_ref(self, item: dict, idx: int) -> Optional[np.ndarray]:
        candidates = item.get(DEFAULT_REF_AUDIO_CANDIDATES_COLUMN)
        if not candidates:
            return None
        # Reseed per-call to avoid deterministic repeated choices across workers.
        random.seed(idx * 1234567 + int(time.time() * 1000) % (2 ** 31))
        path = random.choice(candidates)
        audio, sr = _load_audio_path(path, target_sr=item[DEFAULT_AUDIO_COLUMN]["sampling_rate"])
        return audio

    def _prompt_array(self, item: dict, target_sr: int) -> Optional[np.ndarray]:
        prompt = item.get(DEFAULT_PROMPT_AUDIO_COLUMN)
        arr = None
        sr = target_sr
        if isinstance(prompt, dict):
            arr = prompt.get("array")
            sr = int(prompt.get("sampling_rate") or target_sr)
        elif isinstance(prompt, str) and prompt:
            arr, sr = _load_audio_path(prompt, target_sr=target_sr)
        if arr is None:
            return None
        dur = item.get("prompt_duration")
        if dur is not None and float(dur) > 0:
            n = int(round(float(dur) * sr))
            if 0 < n < len(arr):
                arr = arr[:n]
        return arr

    def __getitem__(self, idx: int):
        item = self.dataset[idx]
        audio = item[DEFAULT_AUDIO_COLUMN]
        sample = {
            "text_ids": item["text_ids"],
            "audio_array": audio["array"],
            "audio_sampling_rate": audio["sampling_rate"],
            "dataset_id": item.get(DEFAULT_ID_COLUMN, 0),
            "is_prompt": item.get("is_prompt", False),
        }
        if self.has_ref_candidates:
            ref_array = self._pick_candidate_ref(item, idx)
            sample["ref_audio_array"] = ref_array if ref_array is not None else self._SENTINEL
        elif self.has_ref_audio:
            ref = item.get(DEFAULT_REF_AUDIO_COLUMN)
            sample["ref_audio_array"] = ref["array"] if ref else self._SENTINEL
        if self.has_prompt_audio:
            prompt_arr = self._prompt_array(item, sample["audio_sampling_rate"])
            sample["prompt_audio_array"] = prompt_arr if prompt_arr is not None else self._SENTINEL
        if self.has_view:
            sample["view"] = item.get(DEFAULT_VIEW_COLUMN) or ""
        if self.has_s_kind:
            sample["s_kind"] = item.get(DEFAULT_S_KIND_COLUMN) or ""
        return sample

    @staticmethod
    def pad_sequences(seqs: List[torch.Tensor], pad_value: float):
        if not seqs:
            return torch.empty(0)
        max_len = max(seq.shape[0] for seq in seqs)
        padded = []
        for seq in seqs:
            if seq.shape[0] < max_len:
                pad_width = (0, max_len - seq.shape[0])
                seq = torch.nn.functional.pad(seq, pad_width, value=pad_value)
            padded.append(seq)
        return torch.stack(padded)

    @classmethod
    def collate_fn(cls, batch: List[Dict]):
        text_tensors = [torch.tensor(sample["text_ids"], dtype=torch.int32) for sample in batch]
        audio_tensors = [torch.tensor(sample["audio_array"], dtype=torch.float32) for sample in batch]
        dataset_ids = torch.tensor([sample["dataset_id"] for sample in batch], dtype=torch.int32)
        is_prompts = [bool(sample.get("is_prompt", False)) for sample in batch]

        text_padded = cls.pad_sequences(text_tensors, pad_value=-100)
        audio_padded = cls.pad_sequences(audio_tensors, pad_value=-100.0)
        task_ids = torch.ones(text_padded.size(0), dtype=torch.int32)

        result = {
            "text_tokens": text_padded,
            "audio_tokens": audio_padded,
            "task_ids": task_ids,
            "dataset_ids": dataset_ids,
            "is_prompts": is_prompts,
        }

        if "ref_audio_array" in batch[0]:
            ref_tensors = [torch.tensor(s["ref_audio_array"], dtype=torch.float32) for s in batch]
            result["ref_audio_tokens"] = cls.pad_sequences(ref_tensors, pad_value=-100.0)

        if "prompt_audio_array" in batch[0]:
            prompt_tensors = [torch.tensor(s["prompt_audio_array"], dtype=torch.float32) for s in batch]
            result["prompt_audio_tokens"] = cls.pad_sequences(prompt_tensors, pad_value=-100.0)

        if "view" in batch[0] or "s_kind" in batch[0]:
            result["view_names"] = [view_key(s.get("view"), s.get("s_kind")) for s in batch]

        return result


class BatchProcessor:
    """
    Wraps ``AudioFeatureProcessingPacker`` so the training loop can mirror
    the minicpm-audio mechanics.
    """

    def __init__(
        self,
        *,
        config: VoxCPMConfig,
        audio_vae: AudioVAE,
        dataset_cnt: int,
        device: torch.device,
        ref_encoder: Optional[callable] = None,
        latent_vq: Optional[torch.nn.Module] = None,
    ):
        self.device = device
        self.dataset_cnt = dataset_cnt
        self.audio_vae = audio_vae
        self.audio_vae.to(device)
        if latent_vq is not None:
            latent_vq = latent_vq.to(device)
            latent_vq.eval()
        self.packer = AudioFeatureProcessingPacker(
            dataset_cnt=dataset_cnt,
            max_len=config.max_length,
            patch_size=config.patch_size,
            feat_dim=config.feat_dim,
            audio_vae=self.audio_vae,
            ref_encoder=ref_encoder,
            latent_vq=latent_vq,
        )

    def __call__(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        audio_tokens = batch["audio_tokens"].to(self.device)
        text_tokens = batch["text_tokens"].to(self.device)
        task_ids = batch["task_ids"].to(self.device)
        dataset_ids = batch["dataset_ids"].to(self.device)

        ref_audio_tokens = None
        if "ref_audio_tokens" in batch:
            ref_audio_tokens = batch["ref_audio_tokens"].to(self.device)

        prompt_audio_tokens = None
        if "prompt_audio_tokens" in batch:
            prompt_audio_tokens = batch["prompt_audio_tokens"].to(self.device)

        ref_ecapa = None
        if "ref_ecapa" in batch:
            ref_ecapa = batch["ref_ecapa"].to(self.device)

        packed = self.packer(
            audio_tokens=audio_tokens,
            text_tokens=text_tokens,
            task_ids=task_ids,
            dataset_ids=dataset_ids,
            is_prompts=batch["is_prompts"],
            ref_audio_tokens=ref_audio_tokens,
            ref_ecapa=ref_ecapa,
            prompt_audio_tokens=prompt_audio_tokens,
        )
        if "view_names" in batch:
            packed["view_names"] = batch["view_names"]
        return packed


class DistributedWeightedSampler(torch.utils.data.Sampler):
    """Weighted sampler for distributed training.

    Each rank samples ``num_samples`` indices with replacement according to
    ``weights``.  The generator is seeded by ``seed + epoch * num_replicas +
    rank`` so every rank draws a different subset each epoch.
    """

    def __init__(
        self,
        weights: List[float],
        num_replicas: int,
        rank: int,
        seed: int = 0,
        num_samples: Optional[int] = None,
    ):
        self.weights = weights
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.num_samples = num_samples or (len(weights) + num_replicas - 1) // num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * self.num_replicas + self.rank)
        indices = torch.multinomial(
            torch.tensor(self.weights, dtype=torch.float),
            self.num_samples,
            replacement=True,
            generator=g,
        ).tolist()
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch: int):
        self.epoch = epoch


def build_dataloader(
    hf_dataset: Dataset,
    *,
    accelerator,
    batch_size: int,
    num_workers: int,
    drop_last: bool = False,
    sampler: Optional[torch.utils.data.Sampler] = None,
) -> torch.utils.data.DataLoader:
    torch_dataset = HFVoxCPMDataset(hf_dataset)
    # Standard padding-based batching; Accelerator will attach DistributedSampler if needed.
    return accelerator.prepare_dataloader(
        torch_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        collate_fn=HFVoxCPMDataset.collate_fn,
        drop_last=drop_last,
        sampler=sampler,
    )
