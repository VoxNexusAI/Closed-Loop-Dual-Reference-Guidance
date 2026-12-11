#!/usr/bin/env python3
"""Build the synth-EN-ref manifest: per target speaker, N native-EN donor candidates.

For each target (foreign-language) speaker, pairs their true reference wav with
native target-language donor wavs drawn from a donor pool, ranked by DNSMOS.
The output feeds run_seed_vc.py (one converted candidate per donor), and
self_check_anchor_sim.py picks the best candidate per speaker (paper Sec. 3.2:
four donor candidates per speaker, acceptance gate SIM_avg > 0.45).

Donor pool jsonl rows must carry: donor_speaker_id, donor_c_wav, donor_c_text,
and optionally tts_metrics/vc_metrics with dnsmos for ranking.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SEED = 20260820


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-manifest", required=True,
                    help="jsonl with per-speaker foreign-ref rows (condition=fr_ref, ref.audio)")
    ap.add_argument("--donor-pool", required=True, help="donor pool jsonl (see docstring)")
    ap.add_argument("--exclude-manifests", nargs="*", default=[],
                    help="jsonl manifests whose speaker_ids must be excluded from the donor pool")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-donors", type=int, default=4, help="donor candidates per speaker")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # target speakers and their refs (one per speaker)
    target_rows = []
    seen = set()
    for r in load_jsonl(args.target_manifest):
        if r.get("condition") not in ("fr_ref", "es_ref", "cross"):
            continue
        spk = r["speaker_id"]
        if spk in seen:
            continue
        seen.add(spk)
        target_rows.append(r)
    print(f"target speakers: {len(target_rows)}")

    excluded = set()
    for mp in args.exclude_manifests:
        for r in load_jsonl(mp):
            excluded.add(r.get("speaker_id"))

    # native donor pool, best DNSMOS per speaker
    best_by_spk = {}
    for r in load_jsonl(args.donor_pool):
        spk = r.get("donor_speaker_id") or ""
        if not spk or spk in excluded:
            continue
        dns = max(r.get("vc_metrics", {}).get("dnsmos", 0.0), r.get("tts_metrics", {}).get("dnsmos", 0.0))
        wav = r.get("donor_c_wav")
        text = r.get("donor_c_text", "")
        if not wav:
            continue
        if spk not in best_by_spk or dns > best_by_spk[spk][0]:
            best_by_spk[spk] = (dns, wav, text)
    pool_rows = [(dns, spk, wav, text) for spk, (dns, wav, text) in best_by_spk.items()]
    pool_rows.sort(key=lambda x: -x[0])
    top_donors = pool_rows[: max(args.num_donors, 1) * 2]
    random.shuffle(top_donors)
    print(f"EN donor candidates: {len(top_donors)}")

    manifest = []
    for i, tgt in enumerate(target_rows):
        for k in range(args.num_donors):
            donor = top_donors[(i * args.num_donors + k) % len(top_donors)]
            dns, d_spk, d_wav, d_text = donor
            rec = {
                "synth_id": f"synth_en_ref__{tgt['speaker_id']}__d{k}",
                "speaker_id": tgt["speaker_id"],
                "target_ref_wav": (tgt.get("ref") or {}).get("audio"),
                "en_donor_speaker_id": d_spk,
                "en_donor_wav": d_wav,
                "en_donor_text": d_text,
                "donor_dnsmos": dns,
            }
            manifest.append(rec)

    (out_dir / "synth_en_ref_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest) + "\n"
    )

    # Seed-VC input manifest
    seed_inputs = []
    for idx, r in enumerate(manifest):
        seed_inputs.append({
            "canary_id": r["synth_id"],
            "speaker_id": r["speaker_id"],
            "ref_a": {"audio": r["target_ref_wav"], "text": "", "duration": 0, "speaker_id": r["speaker_id"]},
            "donor_c": {"audio": r["en_donor_wav"], "text": r["en_donor_text"], "duration": 0, "speaker_id": r["en_donor_speaker_id"]},
            "target_b": {"audio": r["en_donor_wav"], "text": r["en_donor_text"]},
            "idx": idx,
        })
    (out_dir / "seed_vc_input_manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in seed_inputs) + "\n"
    )
    print(f"wrote manifests to {out_dir}")


if __name__ == "__main__":
    main()
