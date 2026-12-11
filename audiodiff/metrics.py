"""Single-file audio metrics: peak, true peak, LUFS (ITU-R BS.1770-4), length."""

from __future__ import annotations

import numpy as np
from scipy import signal

EPS = 1e-12


def to_db(x: float) -> float:
    """Linear amplitude to dB, floored so silence reports a finite number."""
    return float(20.0 * np.log10(max(float(x), EPS)))


def ensure_2d(x: np.ndarray) -> np.ndarray:
    """Return samples shaped (frames, channels)."""
    x = np.asarray(x, dtype=np.float64)
    return x[:, None] if x.ndim == 1 else x


def sample_peak_db(x: np.ndarray) -> float:
    return to_db(np.max(np.abs(ensure_2d(x))))


def true_peak_db(x: np.ndarray, oversample: int = 4) -> float:
    """Inter-sample peak estimate via polyphase oversampling (BS.1770 Annex 2 style)."""
    x = ensure_2d(x)
    up = signal.resample_poly(x, oversample, 1, axis=0)
    return to_db(np.max(np.abs(up)))


def rms_db(x: np.ndarray) -> float:
    x = ensure_2d(x)
    return to_db(np.sqrt(np.mean(x**2)))


def _k_weighting_sos(rate: int) -> np.ndarray:
    """BS.1770 K-weighting (shelf + RLB high-pass) as SOS at any sample rate.

    Coefficients are derived from the analog prototype so any rate works, which
    matches the approach used by common open-source meters.
    """
    # Stage 1: high shelf
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / rate)
    Vh = 10 ** (G / 20.0)
    Vb = Vh**0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    b1 = [(Vh + Vb * K / Q + K * K) / a0,
          2.0 * (K * K - Vh) / a0,
          (Vh - Vb * K / Q + K * K) / a0]
    a1 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    # Stage 2: RLB high-pass
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / rate)
    a0 = 1.0 + K / Q + K * K
    b2 = [1.0, -2.0, 1.0]
    a2 = [1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0]
    return np.vstack([signal.tf2sos(b1, a1), signal.tf2sos(b2, a2)])


# Channel weights per BS.1770: L, R, C = 1.0; Ls, Rs = 1.41; LFE ignored.
def _channel_weights(n: int) -> np.ndarray:
    if n <= 3:
        return np.ones(n)
    if n == 4:
        return np.array([1.0, 1.0, 1.41, 1.41])
    if n == 5:
        return np.array([1.0, 1.0, 1.0, 1.41, 1.41])
    w = np.ones(n)  # 5.1 and up: L R C LFE Ls Rs
    w[3] = 0.0
    w[4:6] = 1.41
    return w


def integrated_lufs(x: np.ndarray, rate: int) -> float:
    """Integrated loudness with absolute (-70) and relative (-10 LU) gating."""
    x = ensure_2d(x)
    block = int(round(0.400 * rate))
    step = int(round(0.100 * rate))
    if x.shape[0] < block:
        return float("-inf")

    filtered = signal.sosfilt(_k_weighting_sos(rate), x, axis=0)
    w = _channel_weights(x.shape[1])
    n_blocks = (x.shape[0] - block) // step + 1
    z = np.empty((n_blocks, x.shape[1]))
    for i in range(n_blocks):
        seg = filtered[i * step: i * step + block]
        z[i] = np.mean(seg**2, axis=0)
    loud = -0.691 + 10.0 * np.log10(np.maximum(z @ w, EPS))

    keep = loud > -70.0
    if not keep.any():
        return float("-inf")
    rel = -0.691 + 10.0 * np.log10(np.mean((z @ w)[keep])) - 10.0
    keep &= loud > rel
    if not keep.any():
        return float("-inf")
    return float(-0.691 + 10.0 * np.log10(np.mean((z @ w)[keep])))


def analyze(x: np.ndarray, rate: int) -> dict:
    x2 = ensure_2d(x)
    lufs = integrated_lufs(x2, rate)
    return {
        "sample_rate": int(rate),
        "channels": int(x2.shape[1]),
        "frames": int(x2.shape[0]),
        "duration_s": round(x2.shape[0] / rate, 6),
        "sample_peak_dbfs": round(sample_peak_db(x2), 3),
        "true_peak_dbtp": round(true_peak_db(x2), 3),
        "rms_dbfs": round(rms_db(x2), 3),
        "integrated_lufs": None if np.isinf(lufs) else round(lufs, 3),
        "dc_offset": round(float(np.mean(x2)), 8),
        "clipped_samples": int(np.sum(np.abs(x2) >= 0.9999)),
    }
