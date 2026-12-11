#!/usr/bin/env python3
"""Sec. 6.1 "not prompt mixing" ablation arms.

Arms (all at lambda=0.33, seed-paired with the main C_synth run):
  mu_mix_lam0.33    dual KV + dual step_pair + shared curr_embed (closed loop),
                    but condition-space mix mu <- (1-lam)*mu_FR + lam*mu_EN,
                    single-condition decode (mix site: condition vs velocity)
  concat_synth_ref  single prompt: FR ref (reference_wav) + EN anchor
                    (prompt wav + donor text), ordinary generation
  open_kv_lam0.33   velocity-field mix kept (same math as C), but each branch
                    updates its own cache with its own UNMIXED prediction
                    (no closed-loop state sharing)
  C_noref_lam0.33   empty negative branch (zero-shot CF prefix), lam=0.33

Resumable: existing non-empty wavs are skipped. Shardable: --shard-id/--num-shards
with per-shard manifest.shard{id}.jsonl.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 48000
SEED = 20260822
LAM = 0.33

CONFIGS = [
    ("mu_mix_lam0.33", "mu", LAM),
    ("concat_synth_ref", "concat", 0.0),
    ("open_kv_lam0.33", "openkv", LAM),
    ("C_noref_lam0.33", "noref", LAM),
]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_best_synth_map(synth_check: Path) -> dict[str, str]:
    d = json.loads(Path(synth_check).read_text())
    by_id = {it["synth_id"]: it["synth_wav"] for it in d["per_item"]}
    return {str(spk): str(by_id[sid]) for spk, sid in d["best_per_speaker"].items()}


def load_donor_text_map(canary_manifest: Path) -> dict[str, str]:
    """synth_id -> donor EN text (used as prompt_text for the concat arm)."""
    out = {}
    for r in load_jsonl(canary_manifest):
        out[r["canary_id"]] = r.get("donor_c_text") or ""
    return out


def subset(manifest: Path) -> list[dict]:
    rows = []
    for r in load_jsonl(manifest):
        if r.get("condition") != "cross":
            continue
        if r.get("gen_seed") != SEED:
            continue
        if int(r.get("ref_index") or 0) != 0:
            continue
        rows.append(r)
    rows.sort(key=lambda x: (x["speaker_id"], x.get("text_index", 0)))
    return rows


def ref_audio(row: dict) -> str | None:
    ref = row.get("ref") or {}
    return ref.get("audio") if isinstance(ref, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model-dir", required=True, help="VoxCPM2 checkpoint dir (or HF/ModelScope id)")
    ap.add_argument("--manifest", required=True, help="manifest jsonl (see docs/MANIFESTS.md)")
    ap.add_argument("--out-root", required=True, help="output root (by_config lives under it)")
    ap.add_argument("--synth-check", required=True, help="self_check_sim_*.json path")
    ap.add_argument("--canary-manifest", required=True,
                    help="Seed-VC canary_manifest.jsonl (donor text for the concat arm)")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    from voxcpm import VoxCPM

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    vc = VoxCPM.from_pretrained(args.model_dir, load_denoiser=False, optimize=False, device=args.device)

    items = subset(Path(args.manifest))
    if args.num_shards > 1:
        items = items[args.shard_id::args.num_shards]
    print(f"mix-ablation subset: {len(items)} items (shard {args.shard_id}/{args.num_shards})", flush=True)

    synth_map = load_best_synth_map(Path(args.synth_check))
    donor_text = load_donor_text_map(Path(args.canary_manifest))
    configs = CONFIGS if not args.configs else [c for c in CONFIGS if c[0] in args.configs]

    gen_log = out_root / "gen_log_mix_ablation.jsonl"
    with open(gen_log, "a") as logf:
        for cfg_name, control, lam in configs:
            cfg_dir = out_root / "by_config" / cfg_name
            wav_dir = cfg_dir / "wavs"
            wav_dir.mkdir(parents=True, exist_ok=True)
            manifest_rows = []
            n_ok = 0
            for r in items:
                iid = r["item_id"]
                tag = f"{control}_lam{lam:g}" if control != "concat" else "concat_lam0"
                out_wav = wav_dir / f"{iid}__{tag}.wav"
                spk = str(r["speaker_id"])
                synth_wav = synth_map.get(spk) if control in ("mu", "concat", "openkv", "noref") else None
                if control != "noref" and not synth_wav:
                    raise RuntimeError(f"no synth EN ref for speaker {spk}")
                manifest_row = {
                    "item_id": iid,
                    "speaker_id": spk,
                    "condition": "cross",
                    "out_wav": str(out_wav),
                    "target_text": r["target_text"],
                    "ref_wav": ref_audio(r),
                    "synth_en_ref_wav": synth_wav,
                    "arm": cfg_name.split("_")[0],
                    "lambda": lam,
                    "control": control,
                    "gen_seed": SEED,
                    "status": "ok",
                }
                if out_wav.exists() and out_wav.stat().st_size > 1000:
                    logf.write(json.dumps({"item_id": iid, "status": "skip_exists", "out_wav": str(out_wav)}) + "\n")
                    manifest_rows.append(manifest_row)
                    n_ok += 1
                    continue
                if control == "concat":
                    kwargs = dict(
                        text=r["target_text"],
                        reference_wav_path=ref_audio(r),
                        prompt_wav_path=synth_wav,
                        prompt_text=donor_text.get(Path(synth_wav).stem, ""),
                        cfg_value=2.0,
                        inference_timesteps=10,
                        temperature=1.0,
                        min_len=2,
                        max_len=500,
                        retry_badcase=False,
                        dual_context_lambda=0.0,
                        t_window_frac=None,
                    )
                else:
                    kwargs = dict(
                        text=r["target_text"],
                        reference_wav_path=ref_audio(r),
                        cfg_value=2.0,
                        inference_timesteps=10,
                        temperature=1.0,
                        min_len=2,
                        max_len=500,
                        retry_badcase=False,
                        dual_context_lambda=lam,
                        t_window_frac=None,
                        dual_mix_site="mu" if control == "mu" else "velocity",
                        open_kv=(control == "openkv"),
                    )
                    if control == "noref":
                        kwargs["cf_reference_wav_path"] = None
                    else:
                        kwargs["cf_reference_wav_path"] = synth_wav
                torch.manual_seed(SEED + int(r.get("idx") or 0))
                wav = vc.generate(**kwargs).astype("float32")
                sf.write(str(out_wav), wav, SR, subtype="FLOAT")
                logf.write(json.dumps({"item_id": iid, "status": "ok", "out_wav": str(out_wav),
                                       "n_samples": int(wav.shape[-1])}) + "\n")
                logf.flush()
                manifest_rows.append(manifest_row)
                n_ok += 1
                print(f"{cfg_name} {iid} ok n={int(wav.shape[-1])}", flush=True)
            (cfg_dir / f"manifest.shard{args.shard_id}.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in manifest_rows) + "\n")
            print(f"{cfg_name}: {n_ok}/{len(manifest_rows)} ok", flush=True)


if __name__ == "__main__":
    main()
