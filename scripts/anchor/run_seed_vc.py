#!/usr/bin/env python3
"""Run Seed-VC voice conversion (timbre-only mode) to build synthetic native anchors.

Source (donor): native target-language audio (provides content/phonetics/prosody)
Target (reference): the foreign-language reference of the target speaker
                    (provides speaker identity / timbre)

Produces native-language audio in the target speaker's voice (48 kHz WAV).
Used for the offline, once-per-speaker synthetic native anchor of the paper
(Sec. 3.2), and also as the second stage of the TTS->VC cascade baseline.

Requires a local Seed-VC checkout (https://github.com/Plachtaa/seed-vc) passed
via --seed-vc-root, plus its checkpoints under --model-root (see README).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml

SR_OUT = 48000


def seed_vc_imports(seed_vc_root: str):
    """Lazy import Seed-VC modules; only available with a seed-vc checkout."""
    if str(seed_vc_root) not in sys.path:
        sys.path.insert(0, str(seed_vc_root))
    from modules.commons import recursive_munch, build_model, load_checkpoint
    from modules.audio import mel_spectrogram
    from modules.campplus.DTDNN import CAMPPlus
    from modules.bigvgan import bigvgan
    from transformers import AutoFeatureExtractor, WhisperModel
    return {
        "recursive_munch": recursive_munch,
        "build_model": build_model,
        "load_checkpoint": load_checkpoint,
        "mel_spectrogram": mel_spectrogram,
        "CAMPPlus": CAMPPlus,
        "bigvgan": bigvgan,
        "AutoFeatureExtractor": AutoFeatureExtractor,
        "WhisperModel": WhisperModel,
    }


def crossfade(chunk1, chunk2, overlap):
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[:len(chunk2)] + (chunk1[-overlap:] * fade_out)[:len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


def build_seed_vc_pipeline(device, model_root: str, m):
    dit_checkpoint_path = str(Path(model_root) / "seed-vc" / "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth")
    dit_config_path = str(Path(model_root) / "seed-vc" / "config_dit_mel_seed_uvit_whisper_small_wavenet.yml")
    campplus_path = str(Path(model_root) / "camplus" / "campplus_cn_common.bin")
    whisper_dir = str(Path(model_root) / "whisper-small")
    bigvgan_dir = str(Path(model_root) / "bigvgan_v2_22khz_80band_256x")

    recursive_munch = m["recursive_munch"]
    build_model = m["build_model"]
    load_checkpoint = m["load_checkpoint"]
    mel_spectrogram = m["mel_spectrogram"]
    CAMPPlus = m["CAMPPlus"]
    bigvgan = m["bigvgan"]
    AutoFeatureExtractor = m["AutoFeatureExtractor"]
    WhisperModel = m["WhisperModel"]

    config = yaml.safe_load(open(dit_config_path, "r"))
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    sr = config["preprocess_params"]["sr"]

    model, _, _, _ = load_checkpoint(
        model, None, dit_checkpoint_path, load_only_params=True, ignore_modules=[], is_distributed=False
    )
    for key in model:
        model[key].eval().to(device)
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

    campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
    campplus_model.load_state_dict(torch.load(campplus_path, map_location="cpu"))
    campplus_model.eval().to(device)

    bigvgan_model = bigvgan.BigVGAN.from_pretrained(bigvgan_dir, use_cuda_kernel=False)
    bigvgan_model.remove_weight_norm()
    bigvgan_model = bigvgan_model.eval().to(device)

    whisper_model = WhisperModel.from_pretrained(whisper_dir, torch_dtype=torch.float16).to(device)
    del whisper_model.decoder
    whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_dir)

    def semantic_fn(waves_16k):
        ori_inputs = whisper_feature_extractor(
            [waves_16k.squeeze(0).cpu().numpy()], return_tensors="pt", return_attention_mask=True, sampling_rate=16000
        )
        ori_input_features = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        with torch.no_grad():
            ori_outputs = whisper_model.encoder(
                ori_input_features.to(whisper_model.encoder.dtype), head_mask=None, return_dict=True
            )
        S_ori = ori_outputs.last_hidden_state.to(torch.float32)
        S_ori = S_ori[:, : waves_16k.size(-1) // 320 + 1]
        return S_ori

    mel_fn_args = {
        "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": config["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": config["preprocess_params"]["spect_params"]["hop_length"],
        "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr,
        "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
        "center": False,
    }
    to_mel = lambda x: mel_spectrogram(x, **mel_fn_args)

    return {
        "model": model,
        "semantic_fn": semantic_fn,
        "vocoder_fn": bigvgan_model,
        "campplus_model": campplus_model,
        "to_mel": to_mel,
        "sr": sr,
        "hop_length": hop_length,
        "device": device,
    }


@torch.no_grad()
def convert_voice(pipeline, source_audio_path, target_ref_path, diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=0.7):
    device = pipeline["device"]
    sr = pipeline["sr"]
    hop_length = pipeline["hop_length"]
    model = pipeline["model"]
    to_mel = pipeline["to_mel"]
    semantic_fn = pipeline["semantic_fn"]
    campplus_model = pipeline["campplus_model"]
    vocoder_fn = pipeline["vocoder_fn"]

    source_audio, _ = librosa.load(source_audio_path, sr=sr)
    ref_audio, _ = librosa.load(target_ref_path, sr=sr)

    source_audio = torch.tensor(source_audio).unsqueeze(0).float().to(device)
    ref_audio = torch.tensor(ref_audio[: sr * 25]).unsqueeze(0).float().to(device)

    # Resample to 16k
    converted_waves_16k = torchaudio.functional.resample(source_audio, sr, 16000)
    ori_waves_16k = torchaudio.functional.resample(ref_audio, sr, 16000)

    # Chunk-wise semantic extraction if longer than 30s
    overlapping_time = 0.0
    if converted_waves_16k.size(-1) <= 16000 * 30:
        S_alt = semantic_fn(converted_waves_16k)
    else:
        S_alt_list = []
        buffer = None
        traversed_time = 0
        while traversed_time < converted_waves_16k.size(-1):
            if buffer is None:
                chunk = converted_waves_16k[:, traversed_time : traversed_time + 16000 * 30]
            else:
                chunk = torch.cat(
                    [buffer, converted_waves_16k[:, traversed_time : traversed_time + 16000 * (30 - overlapping_time)]],
                    dim=-1,
                )
            S_alt_chunk = semantic_fn(chunk)
            if traversed_time == 0:
                S_alt_list.append(S_alt_chunk)
            else:
                S_alt_list.append(S_alt_chunk[:, int(50 * overlapping_time) :])
            buffer = chunk[:, -int(16000 * overlapping_time) :]
            traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - int(16000 * overlapping_time)
        S_alt = torch.cat(S_alt_list, dim=1)

    S_ori = semantic_fn(ori_waves_16k)

    mel = to_mel(source_audio.to(device).float())
    mel2 = to_mel(ref_audio.to(device).float())

    target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(mel.device)
    target2_lengths = torch.LongTensor([mel2.size(2)]).to(mel2.device)

    feat2 = torchaudio.compliance.kaldi.fbank(
        ori_waves_16k, num_mel_bins=80, dither=0, sample_frequency=16000
    )
    feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
    style2 = campplus_model(feat2.unsqueeze(0))

    # Length regulation (timbre-only: f0=None)
    cond, _, codes, _, _ = model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=None)
    prompt_condition, _, codes, _, _ = model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=None)

    max_context_window = sr // hop_length * 30
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_length
    max_source_window = max_context_window - mel2.size(2)

    processed_frames = 0
    generated_wave_chunks = []
    previous_chunk = None

    while processed_frames < cond.size(1):
        chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
        is_last_chunk = processed_frames + max_source_window >= cond.size(1)
        cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)

        vc_target = model.cfm.inference(
            cat_condition,
            torch.LongTensor([cat_condition.size(1)]).to(mel2.device),
            mel2,
            style2,
            None,
            diffusion_steps,
            inference_cfg_rate=inference_cfg_rate,
        )
        vc_target = vc_target[:, :, mel2.size(-1) :]
        vc_wave = vocoder_fn(vc_target.float()).squeeze()
        vc_wave = vc_wave[None, :]

        if processed_frames == 0:
            if is_last_chunk:
                output_wave = vc_wave[0].cpu().numpy()
                generated_wave_chunks.append(output_wave)
                break
            output_wave = vc_wave[0, :-overlap_wave_len].cpu().numpy()
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len
        elif is_last_chunk:
            output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            processed_frames += vc_target.size(2) - overlap_frame_len
            break
        else:
            output_wave = crossfade(previous_chunk.cpu().numpy(), vc_wave[0, :-overlap_wave_len].cpu().numpy(), overlap_wave_len)
            generated_wave_chunks.append(output_wave)
            previous_chunk = vc_wave[0, -overlap_wave_len:]
            processed_frames += vc_target.size(2) - overlap_frame_len

    vc_wave_cat = np.concatenate(generated_wave_chunks)
    # Resample to 48kHz
    out_wave_48k = librosa.resample(vc_wave_cat, orig_sr=sr, target_sr=SR_OUT)
    return out_wave_48k


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", required=True,
                    help="input jsonl with canary_id/speaker_id/ref_a/donor_c/target_b rows "
                         "(see scripts/anchor/build_synth_en_ref_manifest.py)")
    ap.add_argument("--out-dir", required=True, help="output dir (wavs/ + canary_manifest.jsonl)")
    ap.add_argument("--seed-vc-root", required=True, help="local Seed-VC checkout root")
    ap.add_argument("--model-root", required=True,
                    help="dir with seed-vc/, camplus/, whisper-small/, bigvgan_v2_22khz_80band_256x/")
    ap.add_argument("--smoke", action="store_true", help="Run 10 samples smoke test")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Initializing Seed-VC pipeline on {device}...")
    m = seed_vc_imports(args.seed_vc_root)
    pipeline = build_seed_vc_pipeline(device, args.model_root, m)

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / ("smoke_manifest.jsonl" if args.smoke else "canary_manifest.jsonl")

    with open(args.manifest, "r", encoding="utf-8") as f:
        tuples = [json.loads(line) for line in f if line.strip()]

    if args.smoke:
        tuples = tuples[:10]
    elif args.limit:
        tuples = tuples[:args.limit]

    print(f"Running Seed-VC conversion for {len(tuples)} tuples (smoke={args.smoke})...")

    done = set()
    if manifest_out.exists():
        with open(manifest_out, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("status") == "ok" and os.path.exists(d.get("synthetic_wav", "")):
                    done.add(d["canary_id"])

    with open(manifest_out, "a", encoding="utf-8") as mf:
        t0 = time.time()
        for i, tup in enumerate(tuples):
            cid = tup["canary_id"]
            if cid in done:
                continue

            out_wav = str(wav_dir / f"{cid}.wav")
            donor_wav = tup["donor_c"]["audio"]
            ref_wav = tup["ref_a"]["audio"]

            record = {
                "idx": tup["idx"],
                "canary_id": cid,
                "speaker_id": tup["speaker_id"],
                "ref_a_wav": ref_wav,
                "ref_a_text": tup["ref_a"]["text"],
                "ref_a_dur": tup["ref_a"]["duration"],
                "donor_c_wav": donor_wav,
                "donor_c_text": tup["donor_c"]["text"],
                "donor_c_dur": tup["donor_c"]["duration"],
                "donor_speaker_id": tup["donor_c"]["speaker_id"],
                "target_b_wav": tup["target_b"]["audio"],
                "target_b_text": tup["target_b"]["text"],
                "synthetic_wav": out_wav,
                "generator": "seed_vc_timbre",
                "status": "ok",
                "error": None,
            }

            try:
                wav_48k = convert_voice(pipeline, donor_wav, ref_wav)
                sf.write(out_wav, wav_48k, SR_OUT, subtype="FLOAT")
                record["duration"] = len(wav_48k) / SR_OUT
                record["status"] = "ok"
            except Exception as e:
                record["status"] = "error"
                record["error"] = f"{type(e).__name__}: {e}"
                print(f"Error on {cid}: {e}")

            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            mf.flush()

            if (i + 1) % 5 == 0 or (i + 1) == len(tuples):
                el = time.time() - t0
                print(f"Seed-VC: {i+1}/{len(tuples)} done in {el:.1f}s")


if __name__ == "__main__":
    main()
