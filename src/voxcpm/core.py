import os
import sys
import re
import json
import tempfile
import numpy as np
from typing import Any, Generator, Iterator, Optional
from huggingface_hub import snapshot_download
from .model.voxcpm import VoxCPMModel, LoRAConfig as LoRAConfigV1
from .model.voxcpm2 import VoxCPM2Model, LoRAConfig as LoRAConfigV2
from .model.utils import next_and_close


def _detect_architecture(voxcpm_model_path: str) -> str:
    """Read config.json and return the lower-cased architecture string."""
    config_path = os.path.join(voxcpm_model_path, "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config.get("architecture", "voxcpm").lower()


def _resolve_lora_config_class(arch: str):
    """Return the LoRAConfig class matching the model architecture."""
    if arch == "voxcpm2":
        return LoRAConfigV2
    if arch == "voxcpm":
        return LoRAConfigV1
    raise ValueError(f"Unsupported architecture: {arch}")


def _load_lora_config_from_checkpoint(
    lora_weights_path: str, lora_config_cls
) -> Any:
    """Load lora_config.json from a checkpoint and instantiate the right LoRAConfig."""
    ckpt_dir = lora_weights_path if os.path.isdir(lora_weights_path) else os.path.dirname(lora_weights_path)
    lora_config_path = os.path.join(ckpt_dir, "lora_config.json")
    if not os.path.exists(lora_config_path):
        raise FileNotFoundError(
            f"lora_config.json not found in {ckpt_dir}. "
            "Make sure the checkpoint was saved with the updated training script, "
            "or provide lora_config explicitly."
        )
    with open(lora_config_path, "r", encoding="utf-8") as f:
        lora_info = json.load(f)
    lora_cfg_dict = lora_info.get("lora_config", {})
    return lora_config_cls(**lora_cfg_dict)


class _GenerateStream:
    """Iterator that always clears ``_generate_busy`` on close, even before the first next()."""

    def __init__(self, owner: "VoxCPM", inner: Generator[np.ndarray, None, None]):
        self._owner = owner
        self._inner = inner
        self._closed = False

    def __iter__(self) -> "_GenerateStream":
        return self

    def __next__(self) -> np.ndarray:
        if self._closed:
            raise StopIteration
        try:
            return next(self._inner)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._inner.close()
        finally:
            self._owner._generate_busy = False


class VoxCPM:
    def __init__(
        self,
        voxcpm_model_path: str,
        zipenhancer_model_path: str | None = "iic/speech_zipenhancer_ans_multiloss_16k_base",
        enable_denoiser: bool = True,
        optimize: bool = True,
        device: str | None = None,
        lora_config: Optional[Any] = None,
        lora_weights_path: Optional[str] = None,
        acoustic_backend: str | None = None,
        c0a_ckpt: str | None = None,
        beta_ckpt: str | None = None,
        beta_bundle: str | None = None,
    ):
        """Initialize VoxCPM TTS pipeline.

        Args:
            voxcpm_model_path: Local filesystem path to the VoxCPM model assets
                (weights, configs, etc.). Typically the directory returned by
                a prior download step.
            zipenhancer_model_path: ModelScope acoustic noise suppression model
                id or local path. If None, denoiser will not be initialized.
            enable_denoiser: Whether to initialize the denoiser pipeline.
            optimize: Whether to optimize the model with torch.compile. True by default, but can be disabled for debugging.
            device: Runtime device. If set to ``None`` or ``"auto"``, VoxCPM
                will choose automatically (preferring CUDA, then MPS, then CPU).
                If set explicitly, that device is used or a clear error is raised.
            lora_config: LoRA configuration for fine-tuning. If lora_weights_path is
                provided without lora_config, the config will be restored from the
                checkpoint's lora_config.json.
            lora_weights_path: Path to pre-trained LoRA weights (.pth file or directory
                containing lora_weights.ckpt). If provided, LoRA weights will be loaded.
            acoustic_backend: ``c0`` (48 kHz product default), ``c0a`` (EN/FR
                postprocessed 24 kHz candidate), or ``beta`` (native D24 24 kHz
                candidate). Env ``VOXCPM_ACOUSTIC_BACKEND`` is used when this
                argument is omitted. Rollback with ``set_acoustic_backend("c0")``.
            c0a_ckpt: C0a 70k checkpoint. Env ``VOXCPM_C0A_CKPT``, else the
                bundled ``c0a_step70000.pt`` when present.
            beta_ckpt: BETA D24 checkpoint. Env ``VOXCPM_BETA_CKPT``, else the
                ``mix-2k`` checkpoint in ``beta_bundle``.
            beta_bundle: BETA delivery directory containing the D24 init files,
                candidate, and manifest. Env ``VOXCPM_BETA_BUNDLE`` is used when
                omitted.
        """
        print(
            f"voxcpm_model_path: {voxcpm_model_path}, zipenhancer_model_path: {zipenhancer_model_path}, enable_denoiser: {enable_denoiser}",
            file=sys.stderr,
        )

        # Determine model type from config.json architecture field before deciding
        # which LoRAConfig class to use.
        arch = _detect_architecture(voxcpm_model_path)
        LoRAConfig = _resolve_lora_config_class(arch)

        # If lora_weights_path is provided but no lora_config, restore from checkpoint.
        if lora_weights_path is not None and lora_config is None:
            lora_config = _load_lora_config_from_checkpoint(lora_weights_path, LoRAConfig)
            print(
                f"Restored LoRAConfig from checkpoint for architecture={arch}: "
                f"{lora_config.model_dump() if hasattr(lora_config, 'model_dump') else vars(lora_config)}",
                file=sys.stderr,
            )

        if arch == "voxcpm2":
            self.tts_model = VoxCPM2Model.from_local(
                voxcpm_model_path,
                optimize=optimize,
                device=device,
                lora_config=lora_config,
            )
            print("Loaded VoxCPM2Model", file=sys.stderr)
        elif arch == "voxcpm":
            self.tts_model = VoxCPMModel.from_local(
                voxcpm_model_path,
                optimize=optimize,
                device=device,
                lora_config=lora_config,
            )
            print("Loaded VoxCPMModel", file=sys.stderr)
        else:
            raise ValueError(f"Unsupported architecture: {arch}")

        # Load LoRA weights if path is provided
        if lora_weights_path is not None:
            print(f"Loading LoRA weights from: {lora_weights_path}", file=sys.stderr)
            loaded_keys, skipped_keys = self.tts_model.load_lora_weights(lora_weights_path)
            print(f"Loaded {len(loaded_keys)} LoRA parameters, skipped {len(skipped_keys)}", file=sys.stderr)
            if len(loaded_keys) == 0:
                raise RuntimeError(
                    f"No LoRA parameters were loaded from {lora_weights_path}. "
                    "Refusing to proceed because the checkpoint may be incompatible with the current model."
                )
            if len(skipped_keys) > 0:
                raise RuntimeError(
                    f"Skipped {len(skipped_keys)} LoRA parameters when loading from {lora_weights_path}: "
                    f"{skipped_keys[:10]}{'...' if len(skipped_keys) > 10 else ''}. "
                    "Refusing to proceed because the checkpoint may be incompatible with the current model."
                )

        self.text_normalizer = None
        self.denoiser = None
        if enable_denoiser and zipenhancer_model_path is not None:
            from .zipenhancer import ZipEnhancer

            self.denoiser = ZipEnhancer(zipenhancer_model_path)
        else:
            self.denoiser = None
        self._base_audio_vae = getattr(self.tts_model, "audio_vae", None)
        self._base_audio_vae_fields = self._capture_audio_vae_fields()
        self._c0a = None
        self._beta = None
        self.acoustic_backend = "c0"
        self.last_emit_stats: dict | None = None
        self._generate_busy = False
        if optimize:
            print("Warm up VoxCPMModel...", file=sys.stderr)
            self.tts_model.generate(
                target_text="Hello, this is the first test sentence.",
                max_len=10,
            )
        self.set_acoustic_backend(
            acoustic_backend,
            c0a_ckpt=c0a_ckpt,
            beta_ckpt=beta_ckpt,
            beta_bundle=beta_bundle,
        )

    @classmethod
    def from_pretrained(
        cls,
        hf_model_id: str = "openbmb/VoxCPM2",
        load_denoiser: bool = True,
        zipenhancer_model_id: str = "iic/speech_zipenhancer_ans_multiloss_16k_base",
        cache_dir: str = None,
        local_files_only: bool = False,
        optimize: bool = True,
        device: str | None = None,
        lora_config: Optional[Any] = None,
        lora_weights_path: Optional[str] = None,
        acoustic_backend: str | None = None,
        c0a_ckpt: str | None = None,
        beta_ckpt: str | None = None,
        beta_bundle: str | None = None,
        **kwargs,
    ):
        """Instantiate ``VoxCPM`` from a Hugging Face Hub snapshot.

        Args:
            hf_model_id: Explicit Hugging Face repository id (e.g. "org/repo") or local path.
            load_denoiser: Whether to initialize the denoiser pipeline.
            optimize: Whether to optimize the model with torch.compile. True by default, but can be disabled for debugging.
            zipenhancer_model_id: Denoiser model id or path for ModelScope
                acoustic noise suppression.
            cache_dir: Custom cache directory for the snapshot.
            local_files_only: If True, only use local files and do not attempt
                to download.
            device: Runtime device. Use ``None``/``"auto"`` for automatic
                fallback, or an explicit value such as ``"cpu"``, ``"mps"``,
                ``"cuda"``, or ``"cuda:0"``.
            lora_config: LoRA configuration for fine-tuning. If lora_weights_path is
                provided without lora_config, the config will be restored from the
                checkpoint's lora_config.json.
            lora_weights_path: Path to pre-trained LoRA weights (.pth file or directory
                containing lora_weights.ckpt). If provided, LoRA weights will be loaded
                after model initialization.
            acoustic_backend: Optional ``c0``, ``c0a``, or native D24 ``beta`` backend.
            c0a_ckpt: Optional C0a repair checkpoint.
            beta_ckpt: Optional BETA D24 checkpoint; omitted means mix-2k in ``beta_bundle``.
            beta_bundle: Optional BETA delivery directory.
        Kwargs:
            Additional keyword arguments passed to the ``VoxCPM`` constructor.

        Returns:
            VoxCPM: Initialized instance whose ``voxcpm_model_path`` points to
            the downloaded snapshot directory.

        Raises:
            ValueError: If neither a valid ``hf_model_id`` nor a resolvable
                ``hf_model_id`` is provided.
        """
        repo_id = hf_model_id
        if not repo_id:
            raise ValueError("You must provide hf_model_id")

        # Load from local path if provided
        if os.path.isdir(repo_id):
            local_path = repo_id
        else:
            # Otherwise, try from_pretrained (Hub); exit on failure
            local_path = snapshot_download(
                repo_id=repo_id,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )

        return cls(
            voxcpm_model_path=local_path,
            zipenhancer_model_path=zipenhancer_model_id if load_denoiser else None,
            enable_denoiser=load_denoiser,
            optimize=optimize,
            device=device,
            lora_config=lora_config,
            lora_weights_path=lora_weights_path,
            acoustic_backend=acoustic_backend,
            c0a_ckpt=c0a_ckpt,
            beta_ckpt=beta_ckpt,
            beta_bundle=beta_bundle,
            **kwargs,
        )

    def _c0a_session_open(self) -> bool:
        return self._c0a is not None and getattr(self._c0a, "session", None) is not None

    def _capture_audio_vae_fields(self) -> dict[str, Any] | None:
        """Capture the C0 VAE slot so an optional native backend can roll back."""

        tts = getattr(self, "tts_model", None)
        vae = getattr(tts, "audio_vae", None)
        if vae is None:
            return None
        fields = {"audio_vae": vae}
        for name in ("chunk_size", "_decode_chunk_size", "_encode_sample_rate", "sample_rate"):
            if hasattr(tts, name):
                fields[name] = getattr(tts, name)
        return fields

    def _restore_base_audio_vae(self) -> None:
        """Restore the original VAE and all model-side length/rate metadata."""

        fields = getattr(self, "_base_audio_vae_fields", None)
        tts = getattr(self, "tts_model", None)
        if not fields or tts is None:
            return
        tts.audio_vae = fields["audio_vae"]
        for name, value in fields.items():
            if name != "audio_vae":
                setattr(tts, name, value)

    def _raise_if_generate_busy(self, action: str) -> None:
        if getattr(self, "_generate_busy", False) or self._c0a_session_open():
            raise RuntimeError(
                f"cannot {action} during an active generate request; "
                "finish or close the generator first"
            )

    def set_acoustic_backend(
        self,
        backend: str | None = None,
        c0a_ckpt: str | None = None,
        beta_ckpt: str | None = None,
        beta_bundle: str | None = None,
    ) -> str:
        """Select C0, C0a, or native D24 BETA without changing the C0 default.

        ``beta`` replaces the VoxCPM2 AudioVAE and therefore updates the model's
        encode/decode rates and chunk lengths together. ``c0`` restores the
        original VAE, which is also the explicit rollback from BETA.

        Switching is forbidden while a generate request is in flight on this
        instance. Close or finish the generator, then roll back.
        """
        from .modules.c0a_backend import C0aAcousticBackend, resolve_acoustic_backend, resolve_c0a_ckpt
        from .modules.beta_backend import BetaAcousticBackend

        self._raise_if_generate_busy("switch acoustic backend")
        name = resolve_acoustic_backend(backend)
        if name == "c0":
            self._restore_base_audio_vae()
            self._c0a = None
            self._beta = None
            self.acoustic_backend = "c0"
            self.last_emit_stats = None
            return name
        device = str(getattr(self.tts_model, "device", "cpu"))
        if name == "c0a":
            ckpt = resolve_c0a_ckpt(c0a_ckpt)
            repair = C0aAcousticBackend.from_ckpt(ckpt, device=device)
            self._restore_base_audio_vae()
            self._beta = None
            self._c0a = repair
            self.acoustic_backend = name
            self.last_emit_stats = None
            return name

        if name == "beta":
            if not isinstance(self.tts_model, VoxCPM2Model):
                raise ValueError("acoustic_backend='beta' requires a VoxCPM2 model")
            beta = BetaAcousticBackend.from_bundle(
                bundle=beta_bundle,
                ckpt=beta_ckpt,
                device=device,
            )
            vae = beta.vae
            if int(vae.latent_dim) != int(self.tts_model.audio_vae.latent_dim):
                raise ValueError(
                    "BETA latent_dim does not match VoxCPM2: "
                    f"{vae.latent_dim} != {self.tts_model.audio_vae.latent_dim}"
                )
            self._restore_base_audio_vae()
            self._c0a = None
            self.tts_model.audio_vae = vae
            self.tts_model.chunk_size = int(vae.chunk_size)
            self.tts_model._decode_chunk_size = int(vae.decode_chunk_size)
            self.tts_model._encode_sample_rate = int(vae.sample_rate)
            self.tts_model.sample_rate = int(vae.out_sample_rate)
            self._beta = beta
            self.acoustic_backend = name
            self.last_emit_stats = None
            return name

        raise RuntimeError(f"unhandled acoustic backend: {name}")

    @property
    def output_sample_rate(self) -> int:
        if self._c0a is not None:
            return int(self._c0a.sample_rate)
        beta = getattr(self, "_beta", None)
        if beta is not None:
            return int(beta.sample_rate)
        return int(self.tts_model.sample_rate)

    def generate(self, *args, **kwargs) -> np.ndarray:
        self._raise_if_generate_busy("start another generate")
        self._generate_busy = True
        try:
            return next_and_close(self._generate(*args, streaming=False, **kwargs))
        finally:
            self._generate_busy = False

    def generate_streaming(self, *args, **kwargs) -> Iterator[np.ndarray]:
        self._raise_if_generate_busy("start another generate")
        self._generate_busy = True
        inner = self._generate(*args, streaming=True, **kwargs)
        return _GenerateStream(self, inner)

    def _generate(
        self,
        text: str,
        prompt_wav_path: str = None,
        prompt_text: str = None,
        reference_wav_path: str = None,
        cfg_value: float = 2.0,
        inference_timesteps: int = 10,
        temperature: float = 1.0,
        min_len: int = 2,
        max_len: int = 4096,
        normalize: bool = False,
        denoise: bool = False,
        retry_badcase: bool = True,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        streaming: bool = False,
        cf_reference_wav_path: str | None = None,
        dual_context_lambda: float = 0.0,
        t_window_frac: float | None = None,
        dual_mix_site: str = "velocity",
        open_kv: bool = False,
        use_cfg_zero_star: bool = True,
    ) -> Generator[np.ndarray, None, None]:
        """Synthesize speech for the given text and return a single waveform.

        Args:
            text: Input text to synthesize.
            prompt_wav_path: Path to prompt audio for continuation mode.
                Must be paired with ``prompt_text``.
            prompt_text: Text content corresponding to the prompt audio.
            reference_wav_path: Path to reference audio for voice cloning
                (structurally isolated via ref_audio tokens). Can be used
                alone or combined with ``prompt_wav_path`` + ``prompt_text``.
            cfg_value: Guidance scale for the generation model.
            inference_timesteps: Number of inference steps.
            temperature: Diffusion sampling noise scale (CFM temperature).
            min_len: Minimum audio length.
            max_len: Maximum token length during generation.
            normalize: Whether to run text normalization before generation.
            denoise: Whether to denoise the prompt/reference audio if a
                denoiser is available.
            retry_badcase: Whether to retry badcase.
            retry_badcase_max_times: Maximum number of times to retry badcase.
            retry_badcase_ratio_threshold: Threshold for audio-to-text ratio.
            streaming: Whether to return a generator of audio chunks.
        Returns:
            Generator of numpy.ndarray: 1D waveform array (float32) on CPU.
            Yields audio chunks for each generation step if ``streaming=True``,
            otherwise yields a single array containing the final audio.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("target text must be a non-empty string")

        if prompt_wav_path is not None:
            if not os.path.exists(prompt_wav_path):
                raise FileNotFoundError(f"prompt_wav_path does not exist: {prompt_wav_path}")

        if reference_wav_path is not None:
            if not os.path.exists(reference_wav_path):
                raise FileNotFoundError(f"reference_wav_path does not exist: {reference_wav_path}")

        if (prompt_wav_path is None) != (prompt_text is None):
            raise ValueError("prompt_wav_path and prompt_text must both be provided or both be None")

        is_v2 = isinstance(self.tts_model, VoxCPM2Model)
        if reference_wav_path is not None and not is_v2:
            raise ValueError("reference_wav_path is only supported with VoxCPM2 models")

        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        temp_files = []

        try:
            actual_prompt_path = prompt_wav_path
            actual_ref_path = reference_wav_path

            if denoise and self.denoiser is not None:
                if prompt_wav_path is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        temp_files.append(tmp.name)
                    self.denoiser.enhance(prompt_wav_path, output_path=temp_files[-1])
                    actual_prompt_path = temp_files[-1]
                if reference_wav_path is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        temp_files.append(tmp.name)
                    self.denoiser.enhance(reference_wav_path, output_path=temp_files[-1])
                    actual_ref_path = temp_files[-1]

            if actual_prompt_path is not None or actual_ref_path is not None:
                if is_v2:
                    fixed_prompt_cache = self.tts_model.build_prompt_cache(
                        prompt_text=prompt_text,
                        prompt_wav_path=actual_prompt_path,
                        reference_wav_path=actual_ref_path,
                    )
                else:
                    fixed_prompt_cache = self.tts_model.build_prompt_cache(
                        prompt_text=prompt_text,
                        prompt_wav_path=actual_prompt_path,
                    )
            else:
                fixed_prompt_cache = None

            cf_prompt_cache = None
            if float(dual_context_lambda) != 0.0 and is_v2:
                if cf_reference_wav_path:
                    if not os.path.exists(cf_reference_wav_path):
                        raise FileNotFoundError(f"cf_reference_wav_path does not exist: {cf_reference_wav_path}")
                    cf_prompt_cache = self.tts_model.build_prompt_cache(
                        reference_wav_path=cf_reference_wav_path,
                    )
                # else: zero-shot CF prefix (noref)

            if normalize:
                if self.text_normalizer is None:
                    from .utils.text_normalize import TextNormalizer

                    self.text_normalizer = TextNormalizer()
                text = self.text_normalizer.normalize(text)

            generate_result = self.tts_model._generate_with_prompt_cache(
                target_text=text,
                prompt_cache=fixed_prompt_cache,
                min_len=min_len,
                max_len=max_len,
                inference_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                temperature=temperature,
                retry_badcase=retry_badcase,
                retry_badcase_max_times=retry_badcase_max_times,
                retry_badcase_ratio_threshold=retry_badcase_ratio_threshold,
                streaming=streaming,
                cf_prompt_cache=cf_prompt_cache,
                dual_context_lambda=dual_context_lambda,
                t_window_frac=t_window_frac,
                dual_mix_site=dual_mix_site,
                open_kv=open_kv,
                use_cfg_zero_star=use_cfg_zero_star,
            )

            if streaming:
                if self._c0a is not None:
                    self._c0a.begin_request()
                try:
                    for wav, _, _ in generate_result:
                        y = wav.squeeze(0).detach().cpu().numpy()
                        if self._c0a is not None:
                            y = self._c0a.push_48k(y)
                        if np.asarray(y).size:
                            yield np.asarray(y, dtype=np.float32).reshape(-1)
                    if self._c0a is not None:
                        tail, stats = self._c0a.end_request()
                        self.last_emit_stats = stats
                        if tail.size:
                            yield tail
                finally:
                    generate_result.close()
                    if self._c0a is not None and self._c0a.session is not None:
                        _, stats = self._c0a.end_request()
                        self.last_emit_stats = stats
            else:
                wav, _, _ = next_and_close(generate_result)
                y = wav.squeeze(0).detach().cpu().numpy()
                if self._c0a is not None:
                    y, stats = self._c0a.render_48k(y)
                    self.last_emit_stats = stats
                yield np.asarray(y, dtype=np.float32).reshape(-1)

        finally:
            for tmp_path in temp_files:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

    # ------------------------------------------------------------------ #
    # LoRA Interface (delegated to VoxCPMModel)
    # ------------------------------------------------------------------ #
    def load_lora(self, lora_weights_path: str) -> tuple:
        """Load LoRA weights from a checkpoint file.

        Args:
            lora_weights_path: Path to LoRA weights (.pth file or directory
                containing lora_weights.ckpt).

        Returns:
            tuple: (loaded_keys, skipped_keys) - lists of loaded and skipped parameter names.

        Raises:
            RuntimeError: If model was not initialized with LoRA config.
        """
        if self.tts_model.lora_config is None:
            raise RuntimeError(
                "Cannot load LoRA weights: model was not initialized with LoRA config. "
                "Please reinitialize with lora_config or lora_weights_path parameter."
            )
        return self.tts_model.load_lora_weights(lora_weights_path)

    def unload_lora(self):
        """Unload LoRA by resetting all LoRA weights to initial state (effectively disabling LoRA)."""
        self.tts_model.reset_lora_weights()

    def set_lora_enabled(self, enabled: bool):
        """Enable or disable LoRA layers without unloading weights.

        Args:
            enabled: If True, LoRA layers are active; if False, only base model is used.
        """
        self.tts_model.set_lora_enabled(enabled)

    def get_lora_state_dict(self) -> dict:
        """Get current LoRA parameters state dict.

        Returns:
            dict: State dict containing all LoRA parameters (lora_A, lora_B).
        """
        return self.tts_model.get_lora_state_dict()

    @property
    def lora_enabled(self) -> bool:
        """Check if LoRA is currently configured."""
        return self.tts_model.lora_config is not None
