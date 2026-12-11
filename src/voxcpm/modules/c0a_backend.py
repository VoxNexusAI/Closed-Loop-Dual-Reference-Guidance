"""C0a 70k acoustic backend: EN/FR 24 kHz delivery candidate.

48 kHz product default remains C0. Enable with acoustic_backend='c0a';
rollback with set_acoustic_backend('c0'). Does not change vn_zyz serving
unless the caller enables it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

C0A_SAMPLE_RATE = 24000
C0_DECODE_SR = 48000
PCM16_FULL_SCALE = 32767.0 / 32768.0
C0A_PCM16_CEILING = 1.05
FIR_TAPS = 129
BACKEND_C0 = "c0"
BACKEND_C0A = "c0a"
BACKEND_BETA = "beta"
ENV_BACKEND = "VOXCPM_ACOUSTIC_BACKEND"
ENV_CKPT = "VOXCPM_C0A_CKPT"
BUNDLED_C0A_CKPT = (
    Path(__file__).resolve().parents[3]
    / "vae_zyz"
    / "results"
    / "c0_repair_scale4000"
    / "c0a"
    / "c0a_step70000.pt"
)


class CausalConvBlock(nn.Module):
    """Left-padded conv so output length matches input. Last-layer zeros → identity residual."""

    def __init__(self, cin: int, cout: int, kernel: int = 7):
        super().__init__()
        self.pad = int(kernel) - 1
        self.conv = nn.Conv1d(cin, cout, kernel_size=kernel, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalRepairNet(nn.Module):
    """C0a: y24 + R_theta(y24). Last projection is zero-initialized."""

    def __init__(self, hidden: int = 64, kernel: int = 7, n_layers: int = 4):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        blocks: list[nn.Module] = []
        cin = 1
        for _ in range(n_layers - 1):
            blocks.append(CausalConvBlock(cin, hidden, kernel=kernel))
            blocks.append(nn.LeakyReLU(0.1, inplace=True))
            cin = hidden
        self.backbone = nn.Sequential(*blocks) if blocks else nn.Identity()
        self.out = CausalConvBlock(cin, 1, kernel=kernel)
        nn.init.zeros_(self.out.conv.weight)
        if self.out.conv.bias is not None:
            nn.init.zeros_(self.out.conv.bias)

    def forward(self, y24: torch.Tensor) -> torch.Tensor:
        if y24.ndim == 2:
            y24 = y24.unsqueeze(1)
        return y24 + self.out(self.backbone(y24))

    def receptive_field(self) -> int:
        pads = [m.pad for m in self.modules() if isinstance(m, CausalConvBlock)]
        return 1 + sum(int(p) for p in pads)


class CausalRepairSession:
    """Per-request C0a cache: last `pad` input samples per CausalConvBlock. O(chunk)."""

    def __init__(self, net: CausalRepairNet):
        self.net = net
        self._states: dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        self._states.clear()

    def cache_nbytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self._states.values()))

    def process(self, y24: torch.Tensor) -> torch.Tensor:
        x = y24
        if x.ndim == 2:
            x = x.unsqueeze(1)
        residual = x
        for i, layer in enumerate(self.net.backbone.children()):
            if isinstance(layer, CausalConvBlock):
                x = self._conv(layer, x, i)
            else:
                x = layer(x)
        x = self._conv(self.net.out, x, -1)
        return residual + x

    def _conv(self, block: CausalConvBlock, x: torch.Tensor, key: int) -> torch.Tensor:
        pad = int(block.pad)
        prev = self._states.get(key)
        x_in = F.pad(x, (pad, 0)) if prev is None else torch.cat([prev, x], dim=-1)
        if x.shape[-1] >= pad:
            self._states[key] = x[:, :, -pad:].detach().contiguous().clone()
        else:
            fill = prev if prev is not None else x.new_zeros(x.shape[0], x.shape[1], pad)
            self._states[key] = torch.cat([fill, x], dim=-1)[:, :, -pad:].detach().contiguous().clone()
        return block.conv(x_in)


class _StatefulDownsample:
    def __init__(self, orig_sr: int = C0_DECODE_SR, target_sr: int = C0A_SAMPLE_RATE, taps: int = FIR_TAPS):
        if orig_sr % target_sr != 0:
            raise ValueError(f"need integer ratio, got {orig_sr}->{target_sr}")
        self.ratio = orig_sr // target_sr
        cutoff = 0.95 * (target_sr / orig_sr)
        try:
            from scipy.signal import firwin, lfilter

            self.b = firwin(int(taps), cutoff=cutoff, window=("kaiser", 8.6)).astype(np.float64)
            self._lfilter = lfilter
        except Exception:  # noqa: BLE001
            n = int(taps)
            t = np.arange(n) - (n - 1) / 2.0
            h = np.sinc(2.0 * cutoff * t)
            beta = 8.6
            w = np.i0(beta * np.sqrt(1 - (2 * t / (n - 1)) ** 2)) / np.i0(beta)
            self.b = (h * w).astype(np.float64)
            self.b /= self.b.sum()
            self._lfilter = None
        self.taps = int(self.b.size)
        self.reset()

    def reset(self) -> None:
        self.zi = np.zeros(self.taps - 1, dtype=np.float64)
        self._carry = np.zeros(0, dtype=np.float64)

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self._lfilter is None:
            raise RuntimeError("scipy.signal.lfilter is required for C0a downsample")
        y, self.zi = self._lfilter(self.b, [1.0], x, zi=self.zi)
        y = np.concatenate([self._carry, y])
        n = (y.size // self.ratio) * self.ratio
        self._carry = y[n:]
        return y[:n:self.ratio].astype(np.float32)

    def flush(self) -> np.ndarray:
        tail = self.process(np.zeros(self.taps - 1, dtype=np.float32))
        if self._carry.size:
            pad = self.ratio - int(self._carry.size)
            extra = self.process(np.zeros(pad, dtype=np.float32))
            tail = np.concatenate([tail, extra]) if extra.size else tail
        self.reset()
        return tail


def causal_pcm16_gain(*, ceiling: float = C0A_PCM16_CEILING) -> float:
    cap = float(ceiling)
    if cap <= 0.0:
        raise ValueError(f"ceiling must be positive, got {ceiling}")
    return float(min(1.0, PCM16_FULL_SCALE / cap))


def apply_causal_pcm16_headroom(
    wav: np.ndarray, *, ceiling: float = C0A_PCM16_CEILING
) -> tuple[np.ndarray, dict[str, Any]]:
    x = np.ascontiguousarray(np.asarray(wav, dtype=np.float32).reshape(-1))
    gain = causal_pcm16_gain(ceiling=ceiling)
    y = x * np.float32(gain)
    n_safety = int(np.sum(np.abs(y) > np.float32(PCM16_FULL_SCALE)))
    y = np.clip(y, -PCM16_FULL_SCALE, PCM16_FULL_SCALE).astype(np.float32, copy=False)
    peak_in = float(np.max(np.abs(x))) if x.size else 0.0
    peak_out = float(np.max(np.abs(y))) if y.size else 0.0
    return y, {
        "gain": gain,
        "ceiling": float(ceiling),
        "n_safety_clip": n_safety,
        "peak_in": peak_in,
        "peak_out": peak_out,
    }


def resolve_acoustic_backend(value: str | None = None) -> str:
    import os

    name = (value if value is not None else os.environ.get(ENV_BACKEND, BACKEND_C0)) or BACKEND_C0
    name = str(name).strip().lower()
    if name in ("c0", "off", "default", ""):
        return BACKEND_C0
    if name == "c0a":
        return BACKEND_C0A
    if name == BACKEND_BETA:
        return BACKEND_BETA
    raise ValueError(f"acoustic_backend must be c0, c0a, or beta, got {value!r}")


def bundled_c0a_ckpt() -> Path | None:
    return BUNDLED_C0A_CKPT if BUNDLED_C0A_CKPT.is_file() else None


def resolve_c0a_ckpt(explicit: str | Path | None = None) -> Path:
    import os

    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
        raise FileNotFoundError(f"C0a checkpoint not found: {path}")
    env = os.environ.get(ENV_CKPT)
    if env:
        path = Path(env)
        if path.is_file():
            return path
        raise FileNotFoundError(f"C0a checkpoint not found: {path}")
    bundled = bundled_c0a_ckpt()
    if bundled is not None:
        return bundled
    raise ValueError("C0a requires c0a_ckpt or VOXCPM_C0A_CKPT")


def load_c0a_net(ckpt: str | Path, device: str) -> CausalRepairNet:
    blob = torch.load(Path(ckpt), map_location=device, weights_only=False)
    net = CausalRepairNet(hidden=64, n_layers=4).to(device)
    net.load_state_dict(blob["model"])
    net.eval()
    return net


class C0aAcousticBackend:
    """Per-request: 48 kHz decode → FIR 24 kHz → session repair → causal PCM16."""

    sample_rate = C0A_SAMPLE_RATE

    def __init__(self, net: CausalRepairNet, device: str):
        self.net = net
        self.device = device
        self.session: CausalRepairSession | None = None
        self._rs: _StatefulDownsample | None = None
        self.last_stats: dict[str, Any] = {}
        self._n_safety = 0
        self._cache_first: int | None = None
        self._cache_last: int | None = None

    @classmethod
    def from_ckpt(cls, ckpt: str | Path, device: str) -> "C0aAcousticBackend":
        return cls(load_c0a_net(ckpt, device), device)

    def begin_request(self) -> None:
        self.session = CausalRepairSession(self.net)
        self._rs = _StatefulDownsample()
        self._n_safety = 0
        self._cache_first = None
        self._cache_last = None
        self.last_stats = {}

    def _repair_emit(self, y24: np.ndarray) -> np.ndarray:
        if y24.size == 0 or self.session is None:
            return np.zeros(0, dtype=np.float32)
        t = torch.from_numpy(np.ascontiguousarray(y24, dtype=np.float32)).to(self.device)
        if t.dim() == 1:
            t = t.view(1, 1, -1)
        with torch.no_grad():
            y = self.session.process(t).squeeze().detach().cpu().numpy().astype(np.float32)
        y, stats = apply_causal_pcm16_headroom(y)
        self._n_safety += int(stats["n_safety_clip"])
        nbytes = int(self.session.cache_nbytes())
        if self._cache_first is None:
            self._cache_first = nbytes
        self._cache_last = nbytes
        return y

    def push_48k(self, y48: np.ndarray) -> np.ndarray:
        if self._rs is None:
            self.begin_request()
        return self._repair_emit(self._rs.process(y48))

    def end_request(self) -> tuple[np.ndarray, dict[str, Any]]:
        y = np.zeros(0, dtype=np.float32)
        if self._rs is not None:
            y = self._repair_emit(self._rs.flush())
        stats = {
            "n_safety_clip": int(self._n_safety),
            "cache_bytes_first": self._cache_first,
            "cache_bytes_last": self._cache_last,
            "cache_constant": self._cache_first is not None and self._cache_first == self._cache_last,
            "sample_rate": self.sample_rate,
        }
        self.last_stats = stats
        self.session = None
        self._rs = None
        return y, stats

    def render_48k(self, y48: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        self.begin_request()
        body = self.push_48k(y48)
        tail, stats = self.end_request()
        parts = [p for p in (body, tail) if p.size]
        y = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return y, stats


def packet_48k_vs_render(
    backend: C0aAcousticBackend, y48: np.ndarray, packet: int
) -> dict[str, Any]:
    """Chunked public emit vs one render_48k. Gate abs < 1e-4."""
    x = np.ascontiguousarray(np.asarray(y48, dtype=np.float32).reshape(-1))
    full, _ = backend.render_48k(x)
    backend.begin_request()
    chunks: list[np.ndarray] = []
    pos = 0
    step = max(1, int(packet))
    while pos < x.size:
        end = min(x.size, pos + step)
        chunks.append(backend.push_48k(x[pos:end]))
        pos = end
    tail, stats = backend.end_request()
    parts = [p for p in (*chunks, tail) if p.size]
    packed = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    n = min(full.size, packed.size)
    diff = np.abs(full[:n].astype(np.float64) - packed[:n].astype(np.float64))
    max_abs = float(diff.max()) if n else 0.0
    return {
        "n": n,
        "full_n": int(full.size),
        "packed_n": int(packed.size),
        "max_abs": max_abs,
        "cache_constant": bool(stats.get("cache_constant")),
        "n_safety_clip": int(stats.get("n_safety_clip") or 0),
        "pass": n == int(full.size) == int(packed.size) and max_abs < 1e-4,
    }


def packet_vs_full(net: CausalRepairNet, y24: np.ndarray, packet: int, device: str) -> dict[str, Any]:
    """Session packets vs one full forward. Gate abs < 1e-4."""
    x = np.ascontiguousarray(np.asarray(y24, dtype=np.float32).reshape(-1))
    t = torch.from_numpy(x).to(device).view(1, 1, -1)
    net.eval()
    with torch.no_grad():
        full = net(t).squeeze().cpu().numpy()
        sess = CausalRepairSession(net)
        chunks = []
        pos = 0
        while pos < x.size:
            end = min(x.size, pos + int(packet))
            pkt = torch.from_numpy(x[pos:end]).to(device).view(1, 1, -1)
            chunks.append(sess.process(pkt).squeeze().cpu().numpy())
            pos = end
    packed = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    n = min(full.size, packed.size)
    diff = np.abs(full[:n].astype(np.float64) - packed[:n].astype(np.float64))
    max_abs = float(diff.max()) if n else 0.0
    return {
        "n": n,
        "max_abs": max_abs,
        "cache_bytes": int(sess.cache_nbytes()) if n else 0,
        "pass": n == int(full.size) == int(packed.size) and max_abs < 1e-4,
    }
