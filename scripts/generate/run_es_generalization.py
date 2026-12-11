#!/usr/bin/env python3
"""Cross-language generalization arms (paper Sec. 5.4): Spanish -> English.

Generates A / B_synth / C_synth(lambda*=0.33) on the ES cross rows of the
manifest (15 VoxPopuli-ES speakers x 10 texts x 1 gen seed), reusing the
pipeline unchanged with the frozen lambda*.

Arms (same recipe as the main sweep, cfg=2.0, 10 timesteps):
  A_noref_lam0.0       ES-ref clone (cross = true ES ref)
  B_synth_ref_clone    synth EN anchor as the ONLY prompt (protocol arm B)
  C_synth_lam0.33      dual context: ES ref x synth EN anchor, lambda* = 0.33

Per-item torch seed = gen_seed*100 + text_index (same as the terminal protocol).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SR = 48000
LAM_STAR = 0.33

CONFIGS = [
    ("A_noref_lam0.0", "noref", 0.0),
    ("B_synth_ref_clone", "synth-clone", 0.0),
    ("C_synth_lam0.33", "synth", LAM_STAR),
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def load_best_synth_map(synth_check: Path) -> dict[str, str]:
    d = json.loads(Path(synth_check).read_text())
    by_id = {it["synth_id"]: it["synth_wav"] for it in d["per_item"]}
    return {str(spk): str(by_id[sid]) for spk, sid in d["best_per_speaker"].items()}


def test_items(manifest: Path) -> list[dict]:
    rows = []
    for r in load_jsonl(manifest):
        if r.get("condition") != "cross":
            continue
        if not (r.get("ref") or {}).get("audio"):
            continue
        rows.append(r)
    rows.sort(key=lambda x: (x["item_id"]))
    return rows


def ref_audio(row: dict) -> str | None:
    ref = row.get("ref") or {}
    return ref.get("audio") if isinstance(ref, dict) else None


def item_seed(row: dict) -> int:
    gs = int(row.get("gen_seed") or 20260820)
    ti = int(row.get("text_index") or 0)
    return gs * 100 + ti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model-dir", required=True, help="VoxCPM2 checkpoint dir (or HF/ModelScope id)")
    ap.add_argument("--manifest", required=True, help="ES generalization manifest jsonl (see docs/MANIFESTS.md)")
    ap.add_argument("--synth-check", required=True, help="self_check_sim_*.json for the ES anchors")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    from voxcpm import VoxCPM

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    vc = VoxCPM.from_pretrained(args.model_dir, load_denoiser=False, optimize=False, device=args.device)

    items = test_items(Path(args.manifest))
    if args.num_shards > 1:
        items = items[args.shard_id::args.num_shards]
    print(f"ES generalization subset: {len(items)} items (shard {args.shard_id}/{args.num_shards})")

    synth_map = load_best_synth_map(Path(args.synth_check))
    configs = CONFIGS if not args.configs else [c for c in CONFIGS if c[0] in args.configs]

    gen_log = out_root / "gen_log.jsonl"
    with open(gen_log, "a") as logf:
        for cfg_name, control, lam in configs:
            cfg_dir = out_root / "by_config" / cfg_name
            cfg_wav_dir = cfg_dir / "wavs"
            cfg_wav_dir.mkdir(parents=True, exist_ok=True)
            manifest_rows = []
            n_ok = 0
            for r in items:
                iid = r["item_id"]
                tag = f"{control}_lam{lam:g}"
                out_wav = cfg_wav_dir / f"{iid}__{tag}.wav"
                spk = str(r["speaker_id"])
                synth_wav = synth_map.get(spk) if control in ("synth", "synth-clone") else None
                if control in ("synth", "synth-clone") and not synth_wav:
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
                    "gen_seed": r.get("gen_seed"),
                    "status": "ok",
                }
                if out_wav.exists() and out_wav.stat().st_size > 1000:
                    logf.write(json.dumps({"item_id": iid, "status": "skip_exists", "out_wav": str(out_wav)}) + "\n")
                    manifest_rows.append(manifest_row)
                    n_ok += 1
                    continue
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
                if lam != 0.0 and control == "synth":
                    kwargs["cf_reference_wav_path"] = synth_wav
                torch.manual_seed(item_seed(r))
                wav = vc.generate(**kwargs).astype("float32")
                sf.write(str(out_wav), wav, SR, subtype="FLOAT")
                logf.write(json.dumps({"item_id": iid, "status": "ok", "out_wav": str(out_wav)}) + "\n")
                logf.flush()
                manifest_rows.append(manifest_row)
                n_ok += 1
                print(f"{cfg_name} {iid} ok", flush=True)
            if args.num_shards == 1:
                (cfg_dir / "manifest.jsonl").write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in manifest_rows) + "\n")
            print(f"{cfg_name}: {n_ok}/{len(manifest_rows)} ok")


if __name__ == "__main__":
    main()
