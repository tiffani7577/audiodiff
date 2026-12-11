"""Two-file comparison: alignment, null test, spectral diff."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .metrics import EPS, ensure_2d, to_db


def estimate_lag(ref: np.ndarray, test: np.ndarray, max_lag: int) -> int:
    """Lag in samples such that test[n + lag] best matches ref[n] (mono mixdown, FFT xcorr)."""
    a = ensure_2d(ref).mean(axis=1)
    b = ensure_2d(test).mean(axis=1)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    corr = signal.correlate(b, a, mode="full", method="fft")
    lags = signal.correlation_lags(len(b), len(a), mode="full")
    mask = np.abs(lags) <= max_lag
    return int(lags[mask][np.argmax(corr[mask])])


def align(ref: np.ndarray, test: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Shift by lag, then trim both to the shared overlap."""
    ref, test = ensure_2d(ref), ensure_2d(test)
    if lag > 0:
        test = test[lag:]
    elif lag < 0:
        ref = ref[-lag:]
    n = min(len(ref), len(test))
    return ref[:n], test[:n]


def null_test(ref: np.ndarray, test: np.ndarray) -> dict:
    """Subtract and measure what is left. Identical audio nulls to -inf (reported as a floor)."""
    ref, test = ensure_2d(ref), ensure_2d(test)
    ch = min(ref.shape[1], test.shape[1])
    diff = ref[:, :ch] - test[:, :ch]
    ref_rms = np.sqrt(np.mean(ref[:, :ch] ** 2))
    diff_rms = np.sqrt(np.mean(diff**2))
    return {
        "residual_rms_dbfs": round(to_db(diff_rms), 3),
        "residual_peak_dbfs": round(to_db(np.max(np.abs(diff))), 3),
        "null_depth_db": round(to_db(ref_rms) - to_db(diff_rms), 3),
        "bit_identical": bool(np.array_equal(ref[:, :ch], test[:, :ch])),
    }


def spectral_diff(ref: np.ndarray, test: np.ndarray, rate: int, n_fft: int = 4096) -> dict:
    """Compare average log-magnitude spectra, overall and in octave-ish bands."""
    ref = ensure_2d(ref).mean(axis=1)
    test = ensure_2d(test).mean(axis=1)

    def avg_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f, _, Z = signal.stft(x, fs=rate, nperseg=n_fft, noverlap=n_fft // 2, window="hann")
        return f, np.mean(np.abs(Z), axis=1)

    f, A = avg_spectrum(ref)
    _, B = avg_spectrum(test)
    d = 20.0 * np.log10(np.maximum(B, EPS) / np.maximum(A, EPS))

    edges = [20, 60, 250, 500, 2000, 4000, 8000, 16000, min(22050, rate / 2)]
    bands = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if m.any():
            bands[f"{int(lo)}-{int(hi)}Hz"] = round(float(np.mean(d[m])), 3)
    audible = (f >= 20) & (f <= 20000)
    return {
        "mean_abs_diff_db": round(float(np.mean(np.abs(d[audible]))), 3),
        "max_abs_diff_db": round(float(np.max(np.abs(d[audible]))), 3),
        "band_diff_db_test_minus_ref": bands,
    }
