"""GOP (Goodness of Pronunciation) Toolchain Spike (§4.11, §6.1).

Components:
  1. Aligner & Acoustic Model:
     - Acoustic model: `vitouphy/wav2vec2-xls-r-300m-phoneme` (Wav2Vec2 CTC phoneme model).
     - Frame-level log-posterior emission over ARPAbet phonemes.
  2. G2P Phoneme Dictionary:
     - `g2p_en` ARPAbet G2P tokenizer.
     - Maps English text to phoneme sequences, handles OOV by skipping and counting.
  3. CTC Forced Alignment:
     - Viterbi forced alignment matching target phonemes to acoustic emission frames.
     - Handles alignment failure by tracking fail rates and excluding invalid alignments.
  4. Scoring Formulation:
     - Log-Posterior Ratio (LPR / standard neural GOP):
         LPR(p_j) = (1 / |T_j|) sum_{t in T_j} [ log P(p_j | O_t) - max_{q != p_j} log P(q | O_t) ]
     - Phone Posterior Probability (PPP):
         PPP(p_j) = (1 / |T_j|) sum_{t in T_j} log P(p_j | O_t)
     - Utterance-level aggregate GOP score: average of LPR across valid phonemes.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torchaudio
from g2p_en import G2p
from transformers import AutoModelForCTC, AutoProcessor


# ARPAbet stress number remover (e.g. 'AA1' -> 'aa')
def clean_arpabet_phone(phone: str) -> str:
    cleaned = re.sub(r"\d+", "", phone).lower().strip()
    return cleaned


class GOPScorer:
    """Goodness of Pronunciation (GOP) scorer for English speech."""

    def __init__(
        self,
        model_id: str = "vitouphy/wav2vec2-xls-r-300m-phoneme",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.device = device
        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id).to(device)
        self.model.eval()

        self.g2p = G2p()
        self.vocab = self.processor.tokenizer.get_vocab()
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = self.processor.tokenizer.pad_token_id or 0

        # Build valid phoneme vocabulary set (excluding special tokens)
        self.valid_phonemes = {
            k: v for k, v in self.vocab.items()
            if not k.startswith("<") and not k.startswith("[") and k != "|"
        }

    def text_to_phonemes(self, text: str) -> Tuple[List[str], int, int]:
        """Convert text to list of valid ARPAbet phoneme tokens for the acoustic model.

        Returns:
            (phoneme_list, total_raw_phones, oov_count)
        """
        raw_phones = self.g2p(text)
        valid_phones = []
        oov_count = 0
        total_raw = 0

        for p in raw_phones:
            if not p.strip() or p in [" ", ".", ",", "!", "?", "-", "'", '"']:
                continue
            total_raw += 1
            cleaned = clean_arpabet_phone(p)
            if cleaned in self.vocab:
                valid_phones.append(cleaned)
            else:
                oov_count += 1

        return valid_phones, total_raw, oov_count

    def align_ctc(
        self,
        log_probs: torch.Tensor,
        phone_ids: List[int],
    ) -> Optional[List[Tuple[int, int, int]]]:
        """Vectorized Viterbi CTC forced alignment on CPU numpy.

        Args:
            log_probs: (T, V) frame log probabilities tensor.
            phone_ids: List of target phoneme token IDs (length L).

        Returns:
            List of (phone_id, start_frame, end_frame) tuples, or None if alignment fails.
        """
        lp_np = log_probs.detach().cpu().numpy().astype(np.float32)
        T, V = lp_np.shape
        L = len(phone_ids)
        if L == 0 or T < L:
            return None

        S = 2 * L + 1
        blank_id = self.pad_token_id

        state_tokens = np.full(S, blank_id, dtype=np.int64)
        for i, pid in enumerate(phone_ids):
            state_tokens[2 * i + 1] = pid

        # Skip blank mask for transition 3: state s >= 2, non-blank, and state_tokens[s] != state_tokens[s-2]
        skip_mask = np.zeros(S, dtype=bool)
        for s in range(2, S):
            if state_tokens[s] != blank_id and state_tokens[s] != state_tokens[s - 2]:
                skip_mask[s] = True

        alpha = np.full((T, S), -np.inf, dtype=np.float32)
        backtrack = np.zeros((T, S), dtype=np.int32)

        alpha[0, 0] = lp_np[0, blank_id]
        alpha[0, 1] = lp_np[0, state_tokens[1]]

        for t in range(1, T):
            prev_a = alpha[t - 1]
            emit = lp_np[t, state_tokens]

            # Candidate 0: stay (from s)
            cand0 = prev_a
            # Candidate 1: from s - 1
            cand1 = np.empty_like(prev_a)
            cand1[0] = -np.inf
            cand1[1:] = prev_a[:-1]
            # Candidate 2: from s - 2 (only if skip_mask is True)
            cand2 = np.full_like(prev_a, -np.inf)
            cand2[2:] = np.where(skip_mask[2:], prev_a[:-2], -np.inf)

            # Find best transition
            # Stack candidates: shape (3, S)
            stacked = np.stack([cand0, cand1, cand2], axis=0)
            best_idx = np.argmax(stacked, axis=0)  # 0, 1, or 2
            best_val = np.max(stacked, axis=0)

            alpha[t] = best_val + emit
            # Map best_idx to previous state:
            # 0 -> s, 1 -> s - 1, 2 -> s - 2
            backtrack[t] = np.arange(S, dtype=np.int32) - best_idx

        # Terminal state selection
        cand_states = [S - 1, S - 2] if S >= 2 else [S - 1]
        best_end_state = cand_states[int(np.argmax([alpha[T - 1, s] for s in cand_states]))]
        best_end_val = alpha[T - 1, best_end_state]

        if not np.isfinite(best_end_val) or best_end_val <= -1e20:
            return None

        # Traceback
        state_seq = np.zeros(T, dtype=np.int32)
        curr = best_end_state
        for t in range(T - 1, -1, -1):
            state_seq[t] = curr
            curr = backtrack[t, curr]

        # Extract phoneme segment spans
        segments: List[Tuple[int, int, int]] = []
        for i, pid in enumerate(phone_ids):
            target_state = 2 * i + 1
            frames = np.where(state_seq == target_state)[0]
            if len(frames) == 0:
                prev_end = segments[-1][2] if segments else 0
                t_fallback = min(prev_end + 1, T - 1)
                segments.append((pid, int(t_fallback), int(t_fallback)))
            else:
                segments.append((pid, int(frames[0]), int(frames[-1])))

        return segments

    def compute_gop(
        self,
        audio_path: str,
        text: str,
        audio_data: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Compute phoneme-level and utterance-level GOP scores for an audio.

        Args:
            audio_path: Path to input audio file.
            text: Target transcript.
            audio_data: Optional pre-loaded float32 mono audio.
            sample_rate: Sample rate if audio_data is provided.

        Returns:
            Dict containing GOP metrics:
              - ``gop_score``: average log-posterior ratio
              - ``posterior_score``: average phoneme posterior
              - ``alignment_success``: bool
              - ``phone_scores``: list of per-phoneme details
              - ``oov_count``, ``oov_rate``, ``total_phonemes``
        """
        # 1. Text to phonemes
        phones, total_raw, oov_count = self.text_to_phonemes(text)
        if not phones:
            return {
                "gop_score": None,
                "posterior_score": None,
                "alignment_success": False,
                "error": "No valid phonemes generated from text",
                "oov_count": oov_count,
                "total_phonemes": total_raw,
                "oov_rate": 1.0 if total_raw > 0 else 0.0,
            }

        phone_ids = [self.vocab[p] for p in phones]

        # 2. Load and resample audio
        if audio_data is None:
            data, sr = sf.read(audio_path, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
        else:
            data = audio_data
            sr = sample_rate

        if sr != 16000:
            tensor = torch.from_numpy(data).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            tensor_16k = resampler(tensor).squeeze(0)
            data = tensor_16k.numpy()

        input_values = self.processor(data, sampling_rate=16000, return_tensors="pt").input_values
        input_values = input_values.to(self.device)

        # 3. Acoustic model inference
        with torch.no_grad():
            logits = self.model(input_values).logits.squeeze(0)  # (T, V)
            log_probs = torch.log_softmax(logits, dim=-1)

        # 4. Alignment
        segments = self.align_ctc(log_probs, phone_ids)
        if segments is None:
            return {
                "gop_score": None,
                "posterior_score": None,
                "alignment_success": False,
                "error": "CTC forced alignment failed",
                "oov_count": oov_count,
                "total_phonemes": len(phones),
                "oov_rate": round(oov_count / max(total_raw, 1), 4),
            }

        # 5. Compute per-phoneme GOP (LPR) and posterior
        phone_results = []
        lpr_scores = []
        post_scores = []

        for i, (pid, t_s, t_e) in enumerate(segments):
            p_name = phones[i]
            # Segment frames
            seg_lps = log_probs[t_s : t_e + 1]  # (T_seg, V)
            # Target log-prob
            target_lp = seg_lps[:, pid]  # (T_seg,)

            # Competing max non-target phone log-prob
            seg_lps_comp = seg_lps.clone()
            seg_lps_comp[:, pid] = -float("inf")
            max_comp_lp = seg_lps_comp.max(dim=-1).values  # (T_seg,)

            lpr = (target_lp - max_comp_lp).mean().item()
            post = target_lp.mean().item()

            lpr_scores.append(lpr)
            post_scores.append(post)

            phone_results.append({
                "phone": p_name,
                "token_id": pid,
                "start_frame": t_s,
                "end_frame": t_e,
                "lpr_gop": round(lpr, 4),
                "log_posterior": round(post, 4),
            })

        mean_gop = float(np.mean(lpr_scores)) if lpr_scores else None
        mean_post = float(np.mean(post_scores)) if post_scores else None

        return {
            "gop_score": round(mean_gop, 4) if mean_gop is not None else None,
            "posterior_score": round(mean_post, 4) if mean_post is not None else None,
            "alignment_success": True,
            "total_phonemes": len(phones),
            "oov_count": oov_count,
            "oov_rate": round(oov_count / max(total_raw, 1), 4),
            "phone_scores": phone_results,
        }
