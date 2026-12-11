#!/usr/bin/env python3
"""DNSMOS (Microsoft DNSMOS v8, polyfit-adjusted OVRL) scoring for a manifest.

Requires the ONNX models from the DNSMOS repo:
  https://github.com/microsoft/DNS-Challenge
    sig_bak_ovr.onnx  (primary: raw waveform -> SIG/BAK/OVR raw)
    model_v8.onnx     (P808: mel features -> MOS)
Pass their directory via --dnsmos-dir (or DNSMOS_DIR).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import onnxruntime as ort
from dnsmos_onnx import DNSMOSOnnx, _build_mel_transform


def _safe_session(path: str, device: str):
    providers = ["CPUExecutionProvider"]
    if device.startswith("cuda"):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    try:
        return ort.InferenceSession(path, providers=providers)
    except Exception as e:
        print(f"WARN: CUDA session failed ({e}); falling back to CPU", flush=True)
        return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


_orig_init = DNSMOSOnnx.__init__


def _init_with_fallback(self, primary_model_path, p808_model_path, device="cpu"):
    self.mel_transform = _build_mel_transform()
    self.primary_sess = _safe_session(primary_model_path, device)
    self.p808_sess = _safe_session(p808_model_path, device)


DNSMOSOnnx.__init__ = _init_with_fallback

SR = 16000


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dnsmos-dir", default=os.environ.get("DNSMOS_DIR", "dnsmos"),
                    help="dir containing sig_bak_ovr.onnx and model_v8.onnx")
    args = ap.parse_args()

    dnsmos_dir = Path(args.dnsmos_dir)
    scorer = DNSMOSOnnx(
        str(dnsmos_dir / "sig_bak_ovr.onnx"),
        str(dnsmos_dir / "model_v8.onnx"),
        device=args.device,
    )

    rows = load_jsonl(Path(args.manifest))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            audio, sr = sf.read(r["out_wav"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != SR:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
            scores = scorer.score(audio, sampling_rate=SR)
            rec = {
                "item_id": r["item_id"],
                "speaker_id": r.get("speaker_id"),
                "OVRL": scores["OVRL"],
                "SIG": scores["SIG"],
                "BAK": scores["BAK"],
                "P808_MOS": scores["P808_MOS"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    # Summary: speaker macro means
    scores_by_speaker = {}
    for r in load_jsonl(out_path):
        spk = str(r.get("speaker_id") or "?")
        scores_by_speaker.setdefault(spk, []).append(r)

    summary = {"n": len(rows), "n_speakers": len(scores_by_speaker)}
    for key in ["OVRL", "SIG", "BAK", "P808_MOS"]:
        vals = [np.mean([float(x[key]) for x in v if x[key] == x[key]]) for v in scores_by_speaker.values()]
        summary[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
