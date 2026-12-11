#!/usr/bin/env python3
"""Waveform-average arm (paper Sec. 6.1 #5): output-mixing lower bound.

Averages the existing A (FR-ref clone) and B (synth-anchor clone) wavs of the
main run, duration-aligned by zero-padding the shorter to the longer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="manifest jsonl (see docs/MANIFESTS.md)")
    ap.add_argument("--out-root", required=True,
                    help="root of the main run (contains by_config/A_noref_lam0.0, by_config/B_synth_ref_clone)")
    ap.add_argument("--seed", type=int, default=20260822)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    items = []
    for r in load_jsonl(Path(args.manifest)):
        if r.get("condition") != "cross" or r.get("gen_seed") != args.seed:
            continue
        if int(r.get("ref_index") or 0) != 0:
            continue
        items.append(r)
    items.sort(key=lambda x: (x["speaker_id"], x.get("text_index", 0)))
    if args.num_shards > 1:
        items = items[args.shard_id::args.num_shards]

    out_root = Path(args.out_root)
    a_dir = out_root / "by_config/A_noref_lam0.0/wavs"
    b_dir = out_root / "by_config/B_synth_ref_clone/wavs"
    out_dir = out_root / "by_config/wavavg_synth_ref/wavs"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    n_ok = 0
    for r in items:
        iid = r["item_id"]
        a_wav = a_dir / f"{iid}__noref_lam0.wav"
        b_wav = b_dir / f"{iid}__synth-clone_lam0.wav"
        out_wav = out_dir / f"{iid}__wavavg_lam0.wav"
        row = {
            "item_id": iid,
            "speaker_id": r["speaker_id"],
            "condition": "cross",
            "out_wav": str(out_wav),
            "target_text": r["target_text"],
            "ref_wav": (r.get("ref") or {}).get("audio"),
            "synth_en_ref_wav": None,
            "arm": "wavavg",
            "lambda": 0.0,
            "control": "wavavg",
            "gen_seed": args.seed,
            "status": "ok",
        }
        if out_wav.exists() and out_wav.stat().st_size > 1000:
            manifest_rows.append(row)
            n_ok += 1
            continue
        if not a_wav.exists() or not b_wav.exists():
            print(f"missing source: {a_wav} / {b_wav}", flush=True)
            row["status"] = "pending"
            manifest_rows.append(row)
            continue
        a, _ = sf.read(a_wav, dtype="float32")
        b, _ = sf.read(b_wav, dtype="float32")
        n = max(a.shape[-1], b.shape[-1])
        if a.ndim > 1 or b.ndim > 1:
            raise RuntimeError("expected mono wavs")
        a_p = np.pad(a, (0, n - a.shape[-1]))
        b_p = np.pad(b, (0, n - b.shape[-1]))
        avg = 0.5 * (a_p + b_p)
        sf.write(str(out_wav), avg, SR, subtype="FLOAT")
        manifest_rows.append(row)
        n_ok += 1
        print(f"wavavg {iid} len={n} (a={a.shape[-1]}, b={b.shape[-1]})", flush=True)
    (out_root / "by_config/wavavg_synth_ref" / f"manifest.shard{args.shard_id}.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in manifest_rows) + "\n")
    print(f"wavavg: {n_ok}/{len(manifest_rows)} ok", flush=True)


if __name__ == "__main__":
    main()
