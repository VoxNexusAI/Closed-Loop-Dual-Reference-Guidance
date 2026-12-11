#!/usr/bin/env python3
"""Score GOP on *cross* generations for a pilot arm (§5.3 / §6.1).

Supports B1-CNS-dev (default, legacy), B1-VP-Stress (--set vp_stress),
B1-CNS-test (--set test), B1-ES-Generalization (--set es) and B2-CNS (--set b2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gop_toolchain import GOPScorer  # noqa: E402


def load_gen_rows(gen_dir: Path, set_name: str = "dev") -> dict[str, dict]:
    by = {}
    for mp in sorted(gen_dir.glob("manifest*.jsonl")):
        for line in open(mp):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            if (r.get("condition") or "") != "cross":
                continue
            if set_name == "vp_stress":
                if "b1_vp_stress" not in str(r.get("manifest", r.get("_manifest", ""))):
                    if not str(r.get("item_id", "")).startswith("cns_vp_stress"):
                        continue
            elif set_name == "test":
                if "b1_cns_test" not in str(r.get("manifest", r.get("_manifest", ""))):
                    if not str(r.get("item_id", "")).startswith("cns_b1_test"):
                        continue
            elif set_name == "es":
                if "b1_es_generalization" not in str(r.get("manifest", r.get("_manifest", ""))):
                    if not str(r.get("item_id", "")).startswith("cns_es_gen"):
                        continue
            elif set_name == "b2":
                if "b2_cns" not in str(r.get("manifest", r.get("_manifest", ""))):
                    if not str(r.get("item_id", "")).startswith("cns_b2"):
                        continue
            else:
                if "b1_cns_dev" not in str(r.get("manifest", r.get("_manifest", ""))):
                    if not str(r.get("item_id", "")).startswith("cns_b1_dev"):
                        continue
            by[r["item_id"]] = r
    return by


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--manifest", required=True, help="b1_cns_dev jsonl for texts")
    ap.add_argument("--set", choices=("dev", "vp_stress", "test", "es", "b2"), default="dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge-shards", action="store_true",
                    help="Concatenate out.shard* into out and recompute summary")
    args = ap.parse_args()

    if args.merge_shards:
        out_p = Path(args.out)
        merged = []
        for sp in sorted(out_p.parent.glob(out_p.name + ".shard*")):
            for line in open(sp):
                if line.strip():
                    merged.append(json.loads(line))
        if not merged:
            raise SystemExit(f"no shard files found for {args.out}")
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n")
        by_spk = {}
        for r in merged:
            by_spk.setdefault(r.get("speaker_id") or "?", []).append(r["gop_score"])
        spk_means = [float(np.mean(v)) for v in by_spk.values()]
        summary = {
            "n_scored": len(merged),
            "n_failed": 0,
            "gop_utt_mean": float(np.mean([r["gop_score"] for r in merged])),
            "gop_speaker_macro_mean": float(np.mean(spk_means)) if spk_means else None,
            "n_speakers": len(spk_means),
            "gen_dir": str(args.gen_dir),
        }
        Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)
        return

    texts = {}
    for line in open(args.manifest):
        if not line.strip():
            continue
        r = json.loads(line)
        cond = r.get("condition") or ""
        if args.set == "b2":
            if cond not in ("cross", "fr_ref"):
                continue
        elif cond != "cross":
            continue
        texts[r["item_id"]] = r.get("target_text") or r.get("text") or ""

    gens = load_gen_rows(Path(args.gen_dir), args.set)
    ids = sorted(set(gens) & set(texts))
    if args.num_shards > 1:
        ids = ids[args.shard_id::args.num_shards]
    if args.limit:
        ids = ids[: args.limit]
    print(f"GOP cross n={len(ids)} gen_dir={args.gen_dir}", flush=True)
    scorer = GOPScorer(device=args.device)

    rows = []
    scores = []
    fails = 0
    for iid in ids:
        g = gens[iid]
        text = texts[iid]
        wav = g["out_wav"]
        try:
            out = scorer.compute_gop(wav, text)
            gop = out.get("gop_score")
            ok = bool(out.get("alignment_success")) and gop is not None
        except Exception as e:
            ok = False
            gop = None
            out = {"error": str(e)}
        if not ok:
            fails += 1
            continue
        scores.append(float(gop))
        rows.append(
            {
                "item_id": iid,
                "speaker_id": g.get("speaker_id"),
                "out_wav": wav,
                "gop_score": float(gop),
                "alignment_success": True,
            }
        )

    out_path = Path(args.out) if args.num_shards == 1 else Path(f"{args.out}.shard{args.shard_id}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.num_shards > 1:
        print(f"shard {args.shard_id}/{args.num_shards}: n={len(rows)} -> {out_path}", flush=True)
        return
    # speaker macro
    by_spk = {}
    for r in rows:
        by_spk.setdefault(r.get("speaker_id") or "?", []).append(r["gop_score"])
    spk_means = [float(np.mean(v)) for v in by_spk.values()]
    summary = {
        "n_scored": len(rows),
        "n_failed": fails,
        "gop_utt_mean": float(np.mean(scores)) if scores else None,
        "gop_speaker_macro_mean": float(np.mean(spk_means)) if spk_means else None,
        "n_speakers": len(spk_means),
        "gen_dir": str(args.gen_dir),
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
