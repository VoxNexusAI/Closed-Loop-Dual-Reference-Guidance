#!/usr/bin/env python3
"""Speaker-cluster bootstrap CIs (10k resamples) for the held-out test arms.

Expects a test run root laid out as:
  <test-root>/by_config/A_noref_lam0.0/{scores_lid,scores_gop,scores_dnsmos}/...
  <test-root>/by_config/B_synth_ref_clone/...
  <test-root>/by_config/C_synth_lam0.33/...
  <test-root>/cascade_tts_vc/...

i.e. the manifests/scores produced by scripts/generate/* + scripts/eval/*.
Writes <test-root>/test_bootstrap_ci.json and prints the comparison tables of
the paper (C vs Cascade, Cascade vs A, C vs A, C vs B_synth).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

N_BOOT = 10_000
RNG_SEED = 20260822

METRIC_CONFIG = {
    # metric_name: (higher_is_better, format_spec, display_name)
    "wer": (False, ".4f", "WER"),
    "lid_fr_prob": (False, ".4f", "P(fr) leakage"),
    "lid_en_prob": (True, ".4f", "P(en)"),
    "lid_es_prob": (False, ".4f", "P(es)"),
    "sim_ecapa": (True, ".4f", "SIM (ECAPA)"),
    "sim_campp_en": (True, ".4f", "SIM (CAM++-EN)"),
    "sim_campp": (True, ".4f", "SIM (CAM++-CN)"),
    "sim_avg": (True, ".4f", "SIM (avg ECAPA+CAM++-CN)"),
    "gop_score": (True, ".4f", "GOP (MFA alignment)"),
    "dnsmos_ovrl": (True, ".4f", "DNSMOS OVRL"),
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_arm_data(arm_dir: Path) -> dict[str, dict]:
    """Load all metrics for an arm, keyed by item_id."""
    items: dict[str, dict] = {}
    
    # 1. LID / WER / SIM
    for p in sorted((arm_dir / "scores_lid").glob("per_sample*.jsonl")):
        for r in load_jsonl(p):
            iid = r["item_id"]
            items[iid] = {
                "item_id": iid,
                "speaker_id": r["speaker_id"],
                "wer": r["wer"],
                "lid_fr_prob": r["lid_fr_prob"],
                "lid_en_prob": r["lid_en_prob"],
                "lid_es_prob": r["lid_es_prob"],
                "sim_ecapa": r["sim_ecapa"],
                "sim_campp_en": r["sim_campp_en"],
                "sim_campp": r["sim_campp"],
                "sim_avg": r["sim_avg"],
            }
            
    # 2. GOP
    gop_p = arm_dir / "scores_gop" / "gop_cross_test.jsonl"
    if gop_p.exists():
        for r in load_jsonl(gop_p):
            iid = r["item_id"]
            if iid in items and "gop_score" in r:
                items[iid]["gop_score"] = float(r["gop_score"])

    # 3. DNSMOS
    dns_p = arm_dir / "scores_dnsmos" / "dnsmos.jsonl"
    if not dns_p.exists():
        dns_p = arm_dir / "scores_dnsmos" / "dnsmos_test.jsonl"
    if dns_p.exists():
        for r in load_jsonl(dns_p):
            iid = r["item_id"]
            if iid in items and "OVRL" in r:
                items[iid]["dnsmos_ovrl"] = float(r["OVRL"])
                
    return items


def compute_speaker_macros(items: dict[str, dict]) -> dict[str, dict[str, float]]:
    """Compute per-speaker mean for each metric."""
    by_metric_spk = {m: defaultdict(list) for m in METRIC_CONFIG}
    for r in items.values():
        spk = str(r.get("speaker_id") or "?")
        for m in METRIC_CONFIG:
            v = r.get(m)
            if v is not None:
                by_metric_spk[m][spk].append(float(v))
                
    return {
        m: {spk: float(np.mean(vals)) for spk, vals in by_metric_spk[m].items() if vals}
        for m in METRIC_CONFIG
    }


def speaker_cluster_bootstrap(
    m1: dict[str, float],
    m2: dict[str, float],
    rng: np.random.Generator,
    name1: str,
    name2: str,
    higher_is_better: bool,
    n_boot: int = N_BOOT,
) -> dict:
    """Compute speaker-cluster bootstrap CI for arm2 vs arm1.
    
    Returns both:
    - raw delta: arm2 - arm1 (positive means arm2 > arm1)
    - improvement delta: positive means arm2 is better than arm1
    """
    speakers = sorted(set(m1) & set(m2))
    n_spk = len(speakers)
    v1 = np.array([m1[s] for s in speakers], dtype=float)
    v2 = np.array([m2[s] for s in speakers], dtype=float)
    raw_diff = v2 - v1  # arm2 - arm1
    
    boot_raw = np.empty(n_boot)
    for i in range(n_boot):
        ix = rng.integers(0, n_spk, n_spk)
        boot_raw[i] = float(raw_diff[ix].mean())
        
    raw_mean = float(raw_diff.mean())
    ci_lo = float(np.percentile(boot_raw, 2.5))
    ci_hi = float(np.percentile(boot_raw, 97.5))
    
    # Check if 0 is outside 95% CI
    sig_95 = bool(ci_lo > 0 or ci_hi < 0)
    
    return {
        "n_speakers": n_spk,
        f"{name1}_mean": round(float(v1.mean()), 4),
        f"{name2}_mean": round(float(v2.mean()), 4),
        "raw_delta": round(raw_mean, 4),  # arm2 - arm1
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "significant_95": sig_95,
        "ci_str": f"{raw_mean:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}]",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", required=True, help="test run root (see module docstring)")
    ap.add_argument("--out-json", default=None,
                    help="default: <test-root>/test_bootstrap_ci.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    test_root = Path(args.test_root)
    out_json = Path(args.out_json) if args.out_json else test_root / "test_bootstrap_ci.json"
    n_boot = args.n_boot
    rng = np.random.default_rng(RNG_SEED)

    print("Loading data for all 4 arms...")
    data_A = load_arm_data(test_root / "by_config/A_noref_lam0.0")
    data_B = load_arm_data(test_root / "by_config/B_synth_ref_clone")
    data_C = load_arm_data(test_root / "by_config/C_synth_lam0.33")
    data_Cas = load_arm_data(test_root / "cascade_tts_vc")
    
    arms_data = {
        "A": data_A,
        "B_synth": data_B,
        "C_synth": data_C,
        "Cascade": data_Cas,
    }
    
    for name, d in arms_data.items():
        print(f"  {name}: {len(d)} items loaded")
        
    macros = {name: compute_speaker_macros(d) for name, d in arms_data.items()}
    
    # Comparisons to compute
    comparisons = [
        ("C_vs_Cascade", "Cascade", "C_synth"),
        ("Cascade_vs_A", "A", "Cascade"),
        ("C_vs_A", "A", "C_synth"),
        ("C_vs_B_synth", "B_synth", "C_synth"),
    ]
    
    results = {
        "macro_means": {},
        "comparisons": {},
    }
    
    for name in arms_data:
        results["macro_means"][name] = {
            m: round(float(np.mean(list(macros[name][m].values()))), 4)
            for m in METRIC_CONFIG
        }
        
    for comp_name, base_name, arm_name in comparisons:
        comp_res = {}
        for m, (hib, _, disp) in METRIC_CONFIG.items():
            ci_data = speaker_cluster_bootstrap(
                macros[base_name][m],
                macros[arm_name][m],
                rng,
                base_name,
                arm_name,
                higher_is_better=hib,
                n_boot=n_boot,
            )
            ci_data["metric_name"] = disp
            ci_data["higher_is_better"] = hib
            comp_res[m] = ci_data
        results["comparisons"][comp_name] = comp_res
        
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nWrote full bootstrap results to {out_json}\n")
    
    print("=" * 85)
    print(f"SPEAKER-CLUSTER BOOTSTRAP 95% CIs ({n_boot} resamples)")
    print("=" * 85)
    
    for comp_name, base_name, arm_name in comparisons:
        print(f"\n### {arm_name} vs. {base_name} (Delta = {arm_name} − {base_name})")
        print(f"{'Metric':<28} | {base_name:>8} | {arm_name:>8} | {'Delta (95% CI)':<26} | {'Sig (p<0.05)'}")
        print("-" * 85)
        for m, (hib, _, disp) in METRIC_CONFIG.items():
            c = results["comparisons"][comp_name][m]
            b_val = c[f"{base_name}_mean"]
            a_val = c[f"{arm_name}_mean"]
            ci = c["ci_str"]
            sig = "**YES**" if c["significant_95"] else "no"
            print(f"{disp:<28} | {b_val:>8.4f} | {a_val:>8.4f} | {ci:<26} | {sig}")


if __name__ == "__main__":
    main()
