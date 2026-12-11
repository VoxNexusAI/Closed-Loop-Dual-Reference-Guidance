# Method summary

## Setup

A frozen zero-shot TTS model (VoxCPM2) conditions its flow-matching decoder on a
reference utterance `r`, producing a velocity field `v(z, t; x, r)` for target text `x`.
Given a French reference `r_FR` of the target speaker, direct cloning (Arm **A**)
produces intelligible English with French-accent coloring.

## Synthetic native anchor (Sec. 3.2)

For each speaker, a zero-shot voice converter (Seed-VC, timbre-only mode) converts a
native-English donor utterance toward the speaker's timbre in `r_FR`, producing a
synthetic native anchor `r_EN`. Donor candidates come from a DNSMOS-ranked pool
(4 per speaker); the candidate with the highest speaker-similarity self-check against
`r_FR` is retained (acceptance gate SIM_avg > 0.45; observed mean 0.707 on the test
cohort, 20/20 speakers pass). The anchor is built **offline, once per speaker** —
generation itself never invokes the converter.

## Counterfactual dual-reference guidance (Sec. 3.3)

At every flow integration step:

```
v_X(z, t; x) = CFG( v(z, t; x, mu_X), v(z, t; x, ∅) )      for X in {FR, EN}   (shared ∅ branch)
v_lambda(z, t; x) = (1 − λ) · v_FR(z, t; x) + λ · v_EN(z, t; x)
```

- The counterfactual layer stacks on top of standard CFG (scale 2.0 everywhere); the
  null branch is shared, not doubled.
- **Closed loop**: the two references condition two parallel LM contexts (dual KV
  caches). At every autoregressive step the *same* mixed prediction is fed back into
  both branches, so each branch's next-step field is evaluated on the joint trajectory.
- Mixing can equivalently be applied to the per-step conditionings
  (`mu <- (1−λ)·mu_FR + λ·mu_EN`, `dual_mix_site="mu"`); the released production form
  mixes the CFG'ed velocity fields (`dual_mix_site="velocity"`).
- λ=0 → Arm A (full timbre, leaked accent); λ=1 → Arm B_synth (native accent, timbre
  collapse); λ\*=0.33 (frozen on the dev cohort by a dated protocol amendment).

Implementation entry points in `src/voxcpm`:

| Layer | File | Symbols |
|---|---|---|
| public API | `src/voxcpm/core.py` | `VoxCPM.generate(..., cf_reference_wav_path=, dual_context_lambda=, dual_mix_site=, open_kv=)` |
| guidance loop | `src/voxcpm/model/voxcpm2.py` | `_generate_with_prompt_cache(...)` → `_inference(..., cf_prefix=, dual_lambda=, dual_mix_site=, open_kv=)` |

## What the ablations rule out (Sec. 6.1)

| Control | Script | Result |
|---|---|---|
| naive prompt concat (`concat_synth_ref`) | `run_mix_ablation.py` | falls short of C |
| output waveform average (`wavavg_synth_ref`) | `run_wavavg.py` | output-mixing lower bound |
| dropped-condition guidance (`C_noref_lam0.33`, ∅ counterfactual) | `run_mix_ablation.py` | −0.026 SIM / −0.138 GOP vs C |
| no state sharing (`open_kv_lam0.33`) | `run_mix_ablation.py` | collapses generation (GOP 4.791→3.524) |
| mix-site equivalence (`mu_mix_lam0.33`) | `run_mix_ablation.py` | equivalent to velocity mixing |

## Metrics (Sec. 4)

| Metric | Script | Notes |
|---|---|---|
| Leakage proxy P(fr)/P(es), P(en) | `score_lid_wer_sim.py` | faster-whisper **marginal** language probability (top-1 gating under-reports partial leakage); a leakage proxy, not an accent classifier |
| WER | `score_lid_wer_sim.py` | Whisper-medium transcription, jiwer |
| GOP | `score_gop.py` + `gop_toolchain.py` | wav2vec2-xls-r-300m-phoneme CTC forced alignment (LPR), strongest automatic accent correlate |
| SIM per encoder | `score_lid_wer_sim.py` | ECAPA-TDNN (VoxCeleb), CAM++-EN (VoxCeleb2), CAM++-CN (200k Chinese speakers); reported **per encoder** — English-domain encoders register accent removal as identity loss while CAM++-CN is insensitive |
| DNSMOS OVRL | `score_dnsmos.py` | Microsoft DNSMOS v8 ONNX; degradation check only |
| Statistics | `bootstrap_ci.py` | speaker-macro means; paired per-speaker deltas; speaker-cluster bootstrap (10k resamples) 95% CIs |
