# Closed-Loop Dual-Reference Guidance for Accent Control in Cross-Lingual Voice Cloning

Official code release for the paper:

> **Closed-Loop Dual-Reference Guidance for Accent Control in Cross-Lingual Voice Cloning**
> Yuanzhong Zheng, Wei Huang, Ming Ma, Kailun Jin, Youhai Jiang
> **[arXiv:2610.29351](https://arxiv.org/abs/2610.29351)** (ICASSP 2027 submission, Paper 4444)

Zero-shot cross-lingual voice cloning leaks the reference speaker's foreign accent into
the target language. This repository implements a **training-free, inference-time**
remedy on a frozen [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (2B, tokenizer-free TTS):

1. **Synthetic native anchor** — once per speaker, offline, a zero-shot voice converter
   (Seed-VC) manufactures a native-language reference of the same speaker, breaking the
   bilingual-speaker supply bottleneck. A speaker-similarity self-check (SIM_avg > 0.45)
   certifies anchor quality.
2. **Dual-reference counterfactual guidance** — at every flow-matching step, two
   CFG'ed velocity fields are evaluated, one conditioned on the real foreign reference
   and one on the synthetic native anchor, sharing a single null branch, and mixed as
   `v = (1−λ)·v_FR + λ·v_EN`. The mixed prediction is fed back into **both** KV caches
   (closed loop), so each branch's next-step field is evaluated on the joint trajectory.

λ = 0 recovers direct cloning (Arm A); λ = 1 recovers the anchor-only endpoint (Arm B);
**λ\* = 0.33** is the frozen operating point. On a held-out test set of 20 French
speakers (opened exactly once), the method removes 73% of residual French LID mass vs.
direct cloning, recovers +0.155 ECAPA speaker similarity over the anchor-only endpoint
at matched GOP/WER, and beats a TTS→VC cascade on WER (0.009 vs. 0.047), GOP (+0.37),
speaker similarity (+0.091), and latency (RTF 0.58 vs. 0.80). All main effects
replicate on Spanish→English. See the paper for ablations (naive prompt concat,
output averaging, dropped-condition guidance, open-KV) and the 7-rater listening study.

## Repository layout

```
src/voxcpm/                  VoxCPM2 model package with the dual-reference guidance
                             implementation (core.py / model/voxcpm2.py: cf_reference_wav_path,
                             dual_context_lambda, dual_mix_site, open_kv)
scripts/anchor/              synthetic native anchor construction (Seed-VC) + self-check gate
scripts/generate/            generation arms: A/B/C lambda sweep, Sec. 6.1 ablations,
                             waveform average, TTS->VC cascade, ES generalization
scripts/eval/                metrics: LID marginals / WER / per-encoder SIM, GOP (wav2vec2
                             forced alignment), DNSMOS, speaker-cluster bootstrap CIs
docs/                        method summary and manifest formats
```

## Installation

```bash
pip install .                                  # voxcpm package (torch >= 2.5)
pip install faster-whisper speechbrain modelscope jiwer g2p-en onnxruntime librosa soundfile
```

External assets (not shipped):

| Asset | Used by | Source |
|---|---|---|
| VoxCPM2 checkpoint | generation | OpenBMB/VoxCPM (HF/ModelScope), frozen public checkpoint |
| Seed-VC checkout + checkpoints | anchor & cascade | https://github.com/Plachtaa/seed-vc |
| whisper-small, CAMPPlus, BigVGAN | Seed-VC pipeline | Seed-VC defaults |
| faster-whisper large-v3 | LID / WER | `Systran/faster-whisper-large-v3` |
| ECAPA-TDNN | SIM (EN domain) | `speechbrain/spkrec-ecapa-voxceleb` |
| CAM++ CN / EN | SIM (CN domain / EN domain) | `iic/speech_campplus_sv_zh-cn_16k-common`, `iic/speech_campplus_sv_en_voxceleb2_16k` |
| wav2vec2-xls-r-300m-phoneme | GOP | `vitouphy/wav2vec2-xls-r-300m-phoneme` |
| DNSMOS ONNX (sig_bak_ovr.onnx, model_v8.onnx) | DNSMOS | https://github.com/microsoft/DNS-Challenge |

## Quickstart

### 1. Build the synthetic native anchor (offline, once per speaker)

```bash
# pair each target speaker's foreign ref with native donor candidates
python scripts/anchor/build_synth_en_ref_manifest.py \
    --target-manifest data/fr_refs.jsonl --donor-pool data/en_donor_pool.jsonl \
    --out-dir runs/anchor --num-donors 4

# run Seed-VC: donor EN content -> target speaker timbre
python scripts/anchor/run_seed_vc.py \
    --manifest runs/anchor/seed_vc_input_manifest.jsonl --out-dir runs/anchor \
    --seed-vc-root /path/to/seed-vc --model-root /path/to/seed_vc_models

# self-check gate (mean SIM_avg > 0.45) + best candidate per speaker
python scripts/anchor/self_check_anchor_sim.py \
    --canary-manifest runs/anchor/canary_manifest.jsonl \
    --out-json runs/anchor/self_check_sim.json
```

### 2. Generate the arms

```bash
# Arm A (direct clone), Arm B (anchor-only), Arm C (guidance, lambda grid)
python scripts/generate/run_guidance_sweep.py \
    --model-dir /path/to/voxcpm2 --manifest data/dev.jsonl \
    --synth-check runs/anchor/self_check_sim.json --out-root runs/dev \
    --configs A_noref_lam0.0 B_synth_ref_clone C_synth_lam0.33

# Sec. 6.1 ablations (mu-mix, concat, open-KV, C_noref) and waveform average
python scripts/generate/run_mix_ablation.py --model-dir /path/to/voxcpm2 \
    --manifest data/dev.jsonl --synth-check runs/anchor/self_check_sim.json \
    --canary-manifest runs/anchor/canary_manifest.jsonl --out-root runs/dev_ablation
python scripts/generate/run_wavavg.py --manifest data/dev.jsonl --out-root runs/dev

# TTS->VC cascade baseline
python scripts/generate/run_cascade.py --model-dir /path/to/voxcpm2 \
    --manifest data/test.jsonl --out-dir runs/test/cascade_tts_vc \
    --seed-vc-root /path/to/seed-vc --model-root /path/to/seed_vc_models
```

Minimal single-utterance usage of the operator itself:

```python
from voxcpm import VoxCPM
vc = VoxCPM.from_pretrained("/path/to/voxcpm2", load_denoiser=False, optimize=False, device="cuda:0")
wav = vc.generate(
    text="Hello world.",
    reference_wav_path="fr_speaker_ref.wav",        # Arm A reference
    cf_reference_wav_path="synth_native_anchor.wav", # counterfactual anchor
    dual_context_lambda=0.33,                        # frozen lambda*
    cfg_value=2.0, inference_timesteps=10,
).astype("float32")
```

### 3. Score

```bash
# LID marginals / WER / per-encoder SIM
python scripts/eval/score_lid_wer_sim.py --gen-manifest runs/dev/by_config/C_synth_lam0.33/manifest.jsonl \
    --out-dir runs/dev/by_config/C_synth_lam0.33/scores_lid

# GOP (MFA-style wav2vec2 forced alignment)
python scripts/eval/score_gop.py --gen-dir runs/dev/by_config/C_synth_lam0.33 \
    --manifest data/dev.jsonl --out .../gop.jsonl --summary .../gop_summary.json

# DNSMOS
python scripts/eval/score_dnsmos.py --manifest .../manifest.jsonl --out .../dnsmos.jsonl \
    --summary .../dnsmos_summary.json --dnsmos-dir /path/to/dnsmos_onnx

# speaker-cluster bootstrap CIs (paper tables)
python scripts/eval/bootstrap_ci.py --test-root runs/test
```

Manifest formats are documented in [docs/MANIFESTS.md](docs/MANIFESTS.md); the method
and the mapping to paper sections in [docs/METHOD.md](docs/METHOD.md).

## Citation

```bibtex
@article{zheng2026closedloop,
  title={Closed-Loop Dual-Reference Guidance for Accent Control in Cross-Lingual Voice Cloning},
  author={Zheng, Yuanzhong and Huang, Wei and Ma, Ming and Jin, Kailun and Jiang, Youhai},
  journal={arXiv preprint arXiv:2610.29351},
  year={2026}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). The `src/voxcpm` package is based on
[OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM); guidance-related additions and the
experiment scripts are released under the same license.
