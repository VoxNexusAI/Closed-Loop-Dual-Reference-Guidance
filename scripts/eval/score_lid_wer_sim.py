#!/usr/bin/env python3
"""Score generated wavs: EN-WER / LID marginals (fr,en,es) / speaker SIM.

LID columns use the marginal P(lang) from faster-whisper's full
language-detection distribution (top-1 gating under-reports partial leakage).

Speaker similarity is reported per encoder (ECAPA-TDNN, CAM++-CN, CAM++-EN)
plus the two legacy averages (sim_avg, sim_avg_en); see the paper (Sec. 4/6.2)
for why per-encoder reporting matters.

Dependencies: faster-whisper, speechbrain, modelscope, librosa, jiwer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SR = 16000


def norm_en(t: str) -> str:
    t = unicodedata.normalize("NFC", str(t)).lower()
    t = t.replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def wer(ref: str, hyp: str) -> float:
    import jiwer

    r, h = norm_en(ref), norm_en(hyp)
    if not r.strip():
        return 0.0 if not h.strip() else 1.0
    if not h.strip():
        return 1.0
    return float(jiwer.wer(r, h))


def load_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.ascontiguousarray(audio, dtype=np.float32)


class EvalScorer:
    def __init__(
        self,
        device: str = "cuda:0",
        lid_only: bool = False,
        whisper_model_dir: str = "Systran/faster-whisper-large-v3",
        ecapa_model_dir: str = "speechbrain/spkrec-ecapa-voxceleb",
        campp_model_dir: str = "iic/speech_campplus_sv_zh-cn_16k-common",
        campp_en_model_dir: str = "iic/speech_campplus_sv_en_voxceleb2_16k",
        cache_dir: str | None = None,
    ):
        self.lid_only = lid_only
        from faster_whisper import WhisperModel
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks
        from speechbrain.inference import EncoderClassifier

        self.device = device
        self.whisper = WhisperModel(
            whisper_model_dir,
            device="cuda" if "cuda" in device else "cpu",
            compute_type="float16",
        )
        savedir = cache_dir or str(Path(__file__).resolve().parent / ".cache" / "spkrec-ecapa-voxceleb")
        self.ecapa = EncoderClassifier.from_hparams(
            source=ecapa_model_dir, savedir=savedir, run_opts={"device": device}
        )
        # CAM++ (CN, 200k Chinese-speaker checkpoint) via ModelScope
        sv_cn = pipeline(task=Tasks.speaker_verification, model=campp_model_dir)
        self.campp = sv_cn.model.eval().to(self.device)
        # CAM++ (EN, VoxCeleb2-trained) — isolated directory/checkpoint
        sv_en = pipeline(task=Tasks.speaker_verification, model=campp_en_model_dir)
        self.campp_en = sv_en.model.eval().to(self.device)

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

    @torch.no_grad()
    def embed_campp_en(self, wav_16k: np.ndarray) -> np.ndarray:
        t = torch.from_numpy(wav_16k).unsqueeze(0).to(self.device)
        emb = self.campp_en(t).squeeze().detach().float().cpu().numpy()
        return emb / (np.linalg.norm(emb) + 1e-8)

    def score(self, out_wav: str, target_text: str, ref_wav: str | None) -> dict:
        audio = load_16k(out_wav)
        segments, info = self.whisper.transcribe(
            audio, language="en", task="transcribe", beam_size=1, vad_filter=False
        )
        hyp = " ".join(s.text for s in segments).strip()
        segs2, lid_info = self.whisper.transcribe(
            audio, language=None, task="transcribe", beam_size=1, vad_filter=False
        )
        _ = list(segs2)
        lang = lid_info.language
        # LID columns use the marginal P(lang) from the full language-detection
        # distribution. (Legacy top-1 gated values systematically missed partial
        # leakage, e.g. P(fr)=0.3 while en is argmax, and the lid_en else-branch
        # recorded the wrong language's confidence; both removed 2026-08-22.)
        lid_fr = lid_en = lid_es = 0.0
        try:
            _, _, all_lprobs = self.whisper.detect_language(audio)
            probs = dict(all_lprobs)
            lid_fr = float(probs.get("fr", 0.0))
            lid_en = float(probs.get("en", 0.0))
            lid_es = float(probs.get("es", 0.0))
        except Exception:
            lid_fr = float(lid_info.language_probability) if lang == "fr" else 0.0
            lid_en = float(lid_info.language_probability) if lang == "en" else 0.0
            lid_es = float(lid_info.language_probability) if lang == "es" else 0.0

        out = {
            "asr_hyp": hyp,
            "wer": round(wer(target_text, hyp), 4),
            "detected_lang": lang,
            "lid_fr_prob": round(lid_fr, 4),
            "lid_en_prob": round(lid_en, 4),
            "lid_es_prob": round(lid_es, 4),
            "sim_ecapa": None,
            "sim_campp": None,
            "sim_campp_en": None,
            "sim_avg": None,
            "sim_avg_en": None,
        }
        if not self.lid_only and ref_wav and os.path.exists(ref_wav):
            ref = load_16k(ref_wav)
            e1, e2 = self.embed_ecapa(audio), self.embed_ecapa(ref)
            c1, c2 = self.embed_campp(audio), self.embed_campp(ref)
            ce1, ce2 = self.embed_campp_en(audio), self.embed_campp_en(ref)
            sim_e = float(np.dot(e1, e2))
            sim_c = float(np.dot(c1, c2))
            sim_ce = float(np.dot(ce1, ce2))
            out["sim_ecapa"] = round(sim_e, 4)
            out["sim_campp"] = round(sim_c, 4)
            out["sim_campp_en"] = round(sim_ce, 4)
            out["sim_avg"] = round(0.5 * (sim_e + sim_c), 4)
            out["sim_avg_en"] = round(0.5 * (sim_e + sim_ce), 4)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gen-manifest",
        action="append",
        required=True,
        help="Base-eval manifest*.jsonl (repeatable)",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--force-conditions",
        nargs="*",
        default=None,
        help="Rescore these conditions even if already present (e.g. vc_prompt tts_prompt)",
    )
    ap.add_argument(
        "--require-sim-if-ref",
        action="store_true",
        help="Treat rows with ref_wav but missing sim_avg as pending",
    )
    ap.add_argument(
        "--lid-only",
        action="store_true",
        help="Skip speaker-SIM embeddings (LID/WER only, ~2x faster)",
    )
    ap.add_argument("--whisper-model-dir", default="Systran/faster-whisper-large-v3")
    ap.add_argument("--ecapa-model-dir", default="speechbrain/spkrec-ecapa-voxceleb")
    ap.add_argument("--campp-model-dir", default="iic/speech_campplus_sv_zh-cn_16k-common")
    ap.add_argument("--campp-en-model-dir", default="iic/speech_campplus_sv_en_voxceleb2_16k")
    ap.add_argument("--cache-dir", default=None, help="speechbrain savedir (default: ./.cache)")
    args = ap.parse_args()

    # Prefer rows that carry ref_wav when the same item_id appears twice
    # (e.g. pre-resolve placeholder gen + post-resolve regen).
    by_id: dict[str, dict] = {}
    for mp in args.gen_manifest:
        for line in Path(mp).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok" or not os.path.exists(r.get("out_wav", "")):
                continue
            iid = r.get("item_id")
            if not iid:
                continue
            prev = by_id.get(iid)
            if prev is None:
                by_id[iid] = r
                continue
            prev_ref = bool(prev.get("ref_wav"))
            cur_ref = bool(r.get("ref_wav"))
            if cur_ref and not prev_ref:
                by_id[iid] = r
    rows = sorted(by_id.values(), key=lambda r: r["item_id"])
    # shard-id may be > num-shards so helpers can write per_sample.shard{id}.jsonl
    # without colliding with eval_one's shard0; residue is shard_id % num_shards.
    rows = [
        r
        for i, r in enumerate(rows)
        if i % args.num_shards == (args.shard_id % args.num_shards)
    ]
    if args.limit:
        rows = rows[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"per_sample.shard{args.shard_id}.jsonl"

    done: dict[str, dict] = {}
    for p in out_dir.glob("per_sample*.jsonl"):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            iid = d.get("item_id")
            if iid and d.get("wer") is not None:
                done[iid] = d

    force_conds = set(args.force_conditions or [])

    def needs_score(r: dict) -> bool:
        iid = r["item_id"]
        if r.get("condition") in force_conds:
            return True
        prev = done.get(iid)
        if prev is None:
            return True
        if args.require_sim_if_ref and r.get("ref_wav") and prev.get("sim_avg") is None:
            return True
        return False

    pending = [r for r in rows if needs_score(r)]
    print(f"eval-score shard={args.shard_id}/{args.num_shards} pending={len(pending)}/{len(rows)}", flush=True)
    if not pending:
        return

    def refresh_peer_done() -> None:
        for p in out_dir.glob("per_sample*.jsonl"):
            if p == out_path:
                continue
            try:
                text = p.read_text()
            except OSError:
                continue
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                iid = d.get("item_id")
                if iid and d.get("wer") is not None:
                    done[iid] = d

    scorer = EvalScorer(
        device=args.device,
        lid_only=args.lid_only,
        whisper_model_dir=args.whisper_model_dir,
        ecapa_model_dir=args.ecapa_model_dir,
        campp_model_dir=args.campp_model_dir,
        campp_en_model_dir=args.campp_en_model_dir,
        cache_dir=args.cache_dir,
    )
    t0 = time.time()
    n_wrote = 0
    n_skip = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i, r in enumerate(pending):
            if i % 20 == 0:
                refresh_peer_done()
            if r["item_id"] in done and r.get("condition") not in force_conds:
                n_skip += 1
                continue
            try:
                metrics = scorer.score(r["out_wav"], r.get("target_text") or "", r.get("ref_wav"))
                rec = {
                    "item_id": r["item_id"],
                    "manifest": r.get("manifest"),
                    "speaker_id": r.get("speaker_id"),
                    "condition": r.get("condition"),
                    "target_text": r.get("target_text"),
                    "ref_wav": r.get("ref_wav"),
                    "out_wav": r["out_wav"],
                    "tag": r.get("tag"),
                    **metrics,
                }
            except Exception as e:
                rec = {"item_id": r["item_id"], "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if rec.get("wer") is not None:
                done[r["item_id"]] = rec
            n_wrote += 1
            if n_wrote % 20 == 0:
                print(
                    f"scored {n_wrote}/{len(pending)} skip={n_skip} ({n_wrote/max(time.time()-t0,1e-6):.2f} utt/s)",
                    flush=True,
                )
    print(f"eval-score done wrote={n_wrote} skip={n_skip}", flush=True)


if __name__ == "__main__":
    main()
