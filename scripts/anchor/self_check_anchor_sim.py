#!/usr/bin/env python3
"""SIM self-check for synthetic native anchors vs the true (foreign-lang) refs.

Acceptance gate from the paper (Sec. 3.2): mean SIM_avg (ECAPA + CAM++-CN)
across candidates > 0.45; the released checkpoints pass at 0.707 mean on the
20-speaker test cohort.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 16000


def load_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(audio, dtype=np.float32)


class SimScorer:
    def __init__(
        self,
        device: str = "cuda:0",
        ecapa_model_dir: str = "speechbrain/spkrec-ecapa-voxceleb",
        campp_model_dir: str = "iic/speech_campplus_sv_zh-cn_16k-common",
        cache_dir: str | None = None,
    ):
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        from speechbrain.inference import EncoderClassifier

        self.device = device
        savedir = cache_dir or str(Path(__file__).resolve().parent / ".cache" / "spkrec-ecapa-voxceleb")
        self.ecapa = EncoderClassifier.from_hparams(
            source=ecapa_model_dir, savedir=savedir, run_opts={"device": device}
        )
        sv = pipeline(task=Tasks.speaker_verification, model=campp_model_dir)
        self.campp = sv.model.eval().to(self.device)

    @torch.no_grad()
    def embed_ecapa(self, wav_16k: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(wav_16k).unsqueeze(0).to(self.device)
        emb = self.ecapa.encode_batch(t).squeeze().detach().float().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-8)

    @torch.no_grad()
    def embed_campp(self, wav_16k: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(wav_16k).unsqueeze(0).to(self.device)
        emb = self.campp(t).squeeze().detach().float().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-8)

    def score(self, wav_a: str, wav_b: str) -> dict:
        a = load_16k(wav_a)
        b = load_16k(wav_b)
        e1, e2 = self.embed_ecapa(a), self.embed_ecapa(b)
        c1, c2 = self.embed_campp(a), self.embed_campp(b)
        sim_e = float(np.dot(e1, e2))
        sim_c = float(np.dot(c1, c2))
        return {
            "sim_ecapa": round(sim_e, 4),
            "sim_campp": round(sim_c, 4),
            "sim_avg": round(0.5 * (sim_e + sim_c), 4),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary-manifest", required=True,
                    help="Seed-VC output manifest (canary_manifest.jsonl from run_seed_vc.py)")
    ap.add_argument("--out-json", required=True, help="e.g. synth_en_refs/self_check_sim.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ecapa-model-dir", default="speechbrain/spkrec-ecapa-voxceleb")
    ap.add_argument("--campp-model-dir", default="iic/speech_campplus_sv_zh-cn_16k-common")
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args()

    manifest = [json.loads(l) for l in open(args.canary_manifest) if l.strip()]
    scorer = SimScorer(
        device=args.device,
        ecapa_model_dir=args.ecapa_model_dir,
        campp_model_dir=args.campp_model_dir,
        cache_dir=args.cache_dir,
    )
    items = []
    for r in manifest:
        synth_wav = r["synthetic_wav"]
        true_wav = r["ref_a_wav"]
        sim = scorer.score(synth_wav, true_wav)
        rec = {
            "synth_id": r["canary_id"],
            "speaker_id": r["speaker_id"],
            "synth_wav": synth_wav,
            "true_ref_wav": true_wav,
            **sim,
        }
        items.append(rec)
        print(f"{r['speaker_id']} {r['canary_id']}: {sim['sim_avg']}")

    # best candidate per speaker (highest self-SIM)
    by_spk = {}
    for it in items:
        spk = str(it["speaker_id"])
        if spk not in by_spk or it["sim_avg"] > by_spk[spk]["sim_avg"]:
            by_spk[spk] = it

    per_speaker = {}
    for spk in {str(it["speaker_id"]) for it in items}:
        vals = [x for x in items if str(x["speaker_id"]) == spk]
        per_speaker[spk] = {
            "sim_ecapa": float(np.mean([x["sim_ecapa"] for x in vals])),
            "sim_campp": float(np.mean([x["sim_campp"] for x in vals])),
            "sim_avg": float(np.mean([x["sim_avg"] for x in vals])),
        }

    summary = {
        "n": len(items),
        "overall_mean_sim_avg": float(np.mean([x["sim_avg"] for x in items])),
        "gate_threshold": 0.45,
        "gate_passed": bool(np.mean([x["sim_avg"] for x in items]) > 0.45),
        "best_per_speaker": {spk: it["synth_id"] for spk, it in by_spk.items()},
        "per_item": items,
        "per_speaker": per_speaker,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"mean={summary['overall_mean_sim_avg']:.3f} passed={summary['gate_passed']}")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
