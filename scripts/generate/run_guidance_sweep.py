#!/usr/bin/env python3
"""Counterfactual-guidance generation: Arms A / B_synth / C_synth and the lambda grid.

Configs (paper Sec. 4, Table 1/2):
  A_noref_lam0.0       ordinary FR-ref clone (also serves as cleaned-ref lambda=0)
  B_synth_ref_clone    direct clone with the synthetic native anchor as the ONLY prompt
  C_synth_lam*         method arm: cross = true FR ref, CF = synthetic EN anchor
  C_noref_lam0.5       noref-control guidance (empty negative branch; ablation)

Plus the dev lambda grid {0.1, 0.2, 0.25, 0.33, 0.5, 0.75} for the Table 2
trade-off curve. lambda*=0.33 is the frozen operating point.

Manifest: jsonl rows with item_id/speaker_id/target_text/ref.audio/condition/
gen_seed/ref_index (condition="cross" items are the cross-lingual ones).
Anchor: self_check json from scripts/anchor/self_check_anchor_sim.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 48000
SEED = 20260822

CONFIGS = [
    ("A_noref_lam0.0", "noref", 0.0),
    ("B_cleaned-ref_lam0.0", "cleaned-ref", 0.0),
    ("C_noref_lam0.5", "noref", 0.5),
    ("B_synth_ref_clone", "synth-clone", 0.0),
    ("C_synth_lam0.1", "synth", 0.1),
    ("C_synth_lam0.2", "synth", 0.2),
    ("C_synth_lam0.25", "synth", 0.25),
    ("C_synth_lam0.33", "synth", 0.33),
    ("C_synth_lam0.5", "synth", 0.5),
    ("C_synth_lam0.75", "synth", 0.75),
]


def load_best_synth_map(check_paths: list[Path]) -> dict[str, str]:
    """speaker_id -> absolute path of the best (highest self-SIM) anchor wav.

    Accepts one or more self_check_sim_*.json files (from
    scripts/anchor/self_check_anchor_sim.py); merged per speaker (first wins).
    """
    out: dict[str, str] = {}
    for path in check_paths:
        d = json.loads(Path(path).read_text())
        by_id = {it["synth_id"]: it["synth_wav"] for it in d["per_item"]}
        for spk, synth_id in d["best_per_speaker"].items():
            if str(spk) in out:
                continue
            p = Path(by_id[synth_id])
            out[str(spk)] = str(p if p.is_absolute() else Path(path).resolve().parent / p)
    return out


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sweep_subset(manifest: Path, seed: int) -> list[dict]:
    rows = []
    for r in load_jsonl(manifest):
        if r.get("condition") != "cross":
            continue
        if r.get("gen_seed") != seed:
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
    ap.add_argument("--cleaned-map", default=None,
                    help="optional json {ref_wav: cleaned_ref_wav} for the cleaned-ref control")
    ap.add_argument("--configs", nargs="*", default=None, help="subset of config names")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1, help=">1: generate item slice only, skip manifest write")
    ap.add_argument("--seed", type=int, default=SEED, help="gen_seed override (supplementary-seed runs)")
    ap.add_argument("--manifest", required=True, help="manifest jsonl (see docs/MANIFESTS.md)")
    ap.add_argument("--out-root", required=True, help="output root (by_config lives under it)")
    ap.add_argument("--synth-check", nargs="+", required=True, help="self_check_sim_*.json path(s)")
    args = ap.parse_args()

    from voxcpm import VoxCPM

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir_root = out_root / "wavs"
    wav_dir_root.mkdir(exist_ok=True)
    vc = VoxCPM.from_pretrained(args.model_dir, load_denoiser=False, optimize=False, device=args.device)

    items = sweep_subset(Path(args.manifest), args.seed)
    if args.num_shards > 1:
        items = items[args.shard_id :: args.num_shards]
    print(f"sweep subset: {len(items)} items (shard {args.shard_id}/{args.num_shards}, seed {args.seed})")

    cleaned = {}
    if args.cleaned_map and Path(args.cleaned_map).exists():
        cleaned = json.loads(Path(args.cleaned_map).read_text())
    synth_map = load_best_synth_map([Path(p) for p in args.synth_check])

    configs = CONFIGS
    if args.configs:
        configs = [c for c in configs if c[0] in args.configs]

    # generate A first; B is symlinked from A
    gen_log = out_root / "gen_log.jsonl"
    with open(gen_log, "a") as logf:
        for cfg_name, control, lam in configs:
            cfg_dir = out_root / "by_config" / cfg_name
            cfg_wav_dir = cfg_dir / "wavs"
            cfg_wav_dir.mkdir(parents=True, exist_ok=True)
            manifest_rows = []
            n_ok = 0

            if cfg_name == "B_cleaned-ref_lam0.0":
                src_cfg = out_root / "by_config" / "A_noref_lam0.0"
                for r in items:
                    iid = r["item_id"]
                    src_wav = src_cfg / "wavs" / f"{iid}__noref_lam0.wav"
                    dst_wav = cfg_wav_dir / f"{iid}__cleaned-ref_lam0.wav"
                    exists = src_wav.exists() and src_wav.stat().st_size > 1000
                    if exists and not dst_wav.exists():
                        os.symlink(src_wav.resolve(), dst_wav)
                    manifest_rows.append({
                        "item_id": iid,
                        "speaker_id": r["speaker_id"],
                        "condition": "cross",
                        "out_wav": str(dst_wav),
                        "target_text": r["target_text"],
                        "ref_wav": ref_audio(r),
                        "synth_en_ref_wav": None,
                        "arm": cfg_name.split("_")[0],
                        "lambda": lam,
                        "control": control,
                        "status": "ok" if (exists or (dst_wav.exists() and dst_wav.stat().st_size > 1000)) else "pending",
                    })
                    if exists:
                        n_ok += 1
                (cfg_dir / "manifest.jsonl").write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_rows) + "\n"
                )
                print(f"{cfg_name}: {n_ok}/{len(manifest_rows)} ok (symlinked from A)")
                continue

            for r in items:
                iid = r["item_id"]
                tag = f"{control}_lam{lam:g}"
                out_wav = cfg_wav_dir / f"{iid}__{tag}.wav"
                spk = str(r["speaker_id"])
                synth_wav = synth_map.get(spk) if control in ("synth", "synth-clone") else None
                if control in ("synth", "synth-clone") and not synth_wav:
                    raise RuntimeError(f"no synth EN ref for speaker {spk}")
                rec = {
                    "item_id": iid,
                    "speaker_id": spk,
                    "control": control,
                    "lambda": lam,
                    "out_wav": str(out_wav),
                }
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
                    "status": "ok",
                }
                if out_wav.exists() and out_wav.stat().st_size > 1000:
                    rec["status"] = "skip_exists"
                    logf.write(json.dumps(rec) + "\n")
                    manifest_rows.append(manifest_row)
                    n_ok += 1
                    continue

                # synth-clone: the synth EN ref IS the prompt; no dual context.
                prompt_wav = synth_wav if control == "synth-clone" else ref_audio(r)
                kwargs = dict(
                    text=r["target_text"],
                    reference_wav_path=prompt_wav,
                    cfg_value=2.0,
                    inference_timesteps=10,
                    temperature=1.0,
                    min_len=2,
                    max_len=500,
                    retry_badcase=False,
                    dual_context_lambda=lam,
                    t_window_frac=None,
                )
                if lam != 0.0:
                    if control == "noref":
                        kwargs["cf_reference_wav_path"] = None
                    elif control == "cleaned-ref":
                        src = ref_audio(r)
                        kwargs["cf_reference_wav_path"] = cleaned.get(src)
                    elif control == "synth":
                        kwargs["cf_reference_wav_path"] = synth_wav
                torch.manual_seed(args.seed + int(r.get("idx") or 0))
                wav = vc.generate(**kwargs).astype("float32")
                sf.write(str(out_wav), wav, SR, subtype="FLOAT")
                rec["status"] = "ok"
                rec["n_samples"] = int(wav.shape[-1])
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(rec, flush=True)

                manifest_rows.append(manifest_row)
                n_ok += 1

            if args.num_shards == 1:
                (cfg_dir / "manifest.jsonl").write_text(
                    "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_rows) + "\n"
                )
            print(f"{cfg_name}: {n_ok}/{len(manifest_rows)} ok")


if __name__ == "__main__":
    main()
