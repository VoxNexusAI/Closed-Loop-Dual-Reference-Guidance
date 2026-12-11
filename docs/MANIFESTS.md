# Manifest formats

All scripts exchange JSONL manifests. Common row fields:

## Evaluation manifest (input to generation)

One row per (speaker, text, reference) evaluation item:

```json
{
  "item_id": "cns_vp_stress__spk123__0007__s0",
  "speaker_id": "spk123",
  "condition": "cross",
  "target_text": "The quick brown fox jumps over the lazy dog.",
  "ref": {"audio": "/abs/path/to/fr_reference.wav", "duration": 6.1},
  "gen_seed": 20260822,
  "ref_index": 0,
  "text_index": 7,
  "idx": 42
}
```

- `condition`: `"cross"` marks cross-lingual items (foreign ref, target-language text);
  generation scripts operate on `cross` rows only.
- `gen_seed` + `ref_index`: selection filters; the paper's protocol uses one reference
  per speaker (`ref_index=0`) and fixed generation seeds.
- `idx`: per-item offset added to the generation seed (`torch.manual_seed(seed + idx)`).

## Anchor manifests

`build_synth_en_ref_manifest.py` writes:

- `synth_en_ref_manifest.jsonl` — one row per (speaker, donor candidate):
  `synth_id`, `speaker_id`, `target_ref_wav`, `en_donor_speaker_id`, `en_donor_wav`,
  `en_donor_text`, `donor_dnsmos`.
- `seed_vc_input_manifest.jsonl` — Seed-VC input rows: `canary_id`, `speaker_id`,
  `ref_a` (target speaker timbre ref), `donor_c` (native donor audio+text), `target_b`, `idx`.

`run_seed_vc.py` consumes the latter and writes `canary_manifest.jsonl` with the same
rows plus `synthetic_wav` (the converted anchor) and `status`.

`self_check_anchor_sim.py` consumes `canary_manifest.jsonl` and writes
`self_check_sim.json` with `per_item` (sim_ecapa / sim_campp / sim_avg per candidate),
`best_per_speaker` (speaker -> synth_id of the highest-self-SIM candidate),
`overall_mean_sim_avg`, and the `0.45` acceptance gate.

## Generation manifests (output of scripts/generate/*)

Each config directory (`by_config/<cfg>/`) gets a `manifest.jsonl` (or
`manifest.shard<N>.jsonl`) with one row per item:

```json
{
  "item_id": "...", "speaker_id": "...", "condition": "cross",
  "out_wav": "/abs/path/to/output.wav", "target_text": "...",
  "ref_wav": "/abs/path/to/fr_reference.wav",
  "synth_en_ref_wav": "/abs/path/to/anchor.wav",
  "arm": "C_synth", "lambda": 0.33, "control": "synth", "gen_seed": 20260822,
  "status": "ok"
}
```

These feed the scoring scripts (`--gen-manifest` / `--manifest` / `--gen-dir`).

## Test-root layout for bootstrap_ci.py

```
<test-root>/
├── by_config/A_noref_lam0.0/{manifest.jsonl, scores_lid/, scores_gop/, scores_dnsmos/}
├── by_config/B_synth_ref_clone/...
├── by_config/C_synth_lam0.33/...
└── cascade_tts_vc/          (manifest.shard*.jsonl + scores_*)
```
