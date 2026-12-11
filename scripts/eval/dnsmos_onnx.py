#!/usr/bin/env python3
"""Real DNSMOS (Microsoft DNSMOS v8, OVRL) ONNX scoring shared by CNS Phase 0
G0 evaluation and DNSMOS P25 calibration.

Models (shipped with the Seed-VC baseline checkout):
  sig_bak_ovr.onnx   primary model  : raw waveform [N, 144160] -> [N, 3] (SIG/BAK/OVR raw)
  model_v8.onnx      P808 model     : mel features [N, 900, 120] -> [N, 1] (P808 MOS)

The reported score is the polyfit-adjusted OVRL (overall DNSMOS), the standard
DNSMOS metric used for TTS quality comparison.
"""

import numpy as np
import onnxruntime as ort
import torch
import torchaudio

SAMPLING_RATE = 16000
INPUT_LENGTH = 9.01


def _build_mel_transform():
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        hop_length=160,
        n_fft=321,
        n_mels=120,
        mel_scale="slaney",
    )


def _polyfit(sig_raw, bak_raw, ovr_raw, is_personalized_mos=False):
    if is_personalized_mos:
        p_ovr = np.poly1d([-0.00533021, 0.005101, 1.18058466, -0.11236046])
        p_sig = np.poly1d([-0.01019296, 0.02751166, 1.19576786, -0.24348726])
        p_bak = np.poly1d([-0.04976499, 0.44276479, -0.1644611, 0.96883132])
    else:
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    return float(p_sig(sig_raw)), float(p_bak(bak_raw)), float(p_ovr(ovr_raw))


class DNSMOSOnnx:
    """Real DNSMOS scorer (OVRL primary metric)."""

    def __init__(self, primary_model_path, p808_model_path, device="cpu"):
        self.mel_transform = _build_mel_transform()
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.primary_sess = ort.InferenceSession(primary_model_path, providers=providers)
        self.p808_sess = ort.InferenceSession(p808_model_path, providers=providers)

    def _audio_melspec(self, audio):
        mel = self.mel_transform(torch.from_numpy(audio).float())
        mel = mel.numpy()
        ref = float(np.max(mel))
        mel = 10.0 * np.log10(np.maximum(mel / max(ref, 1e-10), 1e-10))
        mel = (mel + 40.0) / 40.0
        return mel.T  # [T, n_mels]

    def score(self, audio, sampling_rate=16000, is_personalized_mos=False):
        fs = SAMPLING_RATE
        if sampling_rate != fs:
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio).float(), sampling_rate, fs
            ).numpy()
        actual_len = len(audio)
        len_samples = int(INPUT_LENGTH * fs)
        while len(audio) < len_samples:
            audio = np.append(audio, audio)
        num_hops = int(np.floor(len(audio) / fs) - INPUT_LENGTH) + 1
        hop_len = fs

        sig_scores, bak_scores, ovr_scores, p808_scores = [], [], [], []
        for idx in range(num_hops):
            seg = audio[int(idx * hop_len) : int((idx + INPUT_LENGTH) * hop_len)]
            if len(seg) < len_samples:
                continue
            p808_feats = self._audio_melspec(seg[:-160]).astype("float32")[np.newaxis, :, :]
            p808_mos = float(self.p808_sess.run(None, {"input_1": p808_feats})[0][0][0])
            sig_raw, bak_raw, ovr_raw = self.primary_sess.run(
                None, {"input_1": seg.astype("float32")[np.newaxis, :]}
            )[0][0]
            sig, bak, ovr = _polyfit(sig_raw, bak_raw, ovr_raw, is_personalized_mos)
            sig_scores.append(sig)
            bak_scores.append(bak)
            ovr_scores.append(ovr)
            p808_scores.append(p808_mos)

        if not ovr_scores:
            return {"OVRL": float("nan"), "SIG": float("nan"), "BAK": float("nan"),
                    "P808_MOS": float("nan"), "num_hops": num_hops,
                    "len_in_sec": round(actual_len / fs, 3)}
        return {
            "OVRL": float(np.mean(ovr_scores)),
            "SIG": float(np.mean(sig_scores)),
            "BAK": float(np.mean(bak_scores)),
            "P808_MOS": float(np.mean(p808_scores)),
            "num_hops": num_hops,
            "len_in_sec": round(actual_len / fs, 3),
        }
