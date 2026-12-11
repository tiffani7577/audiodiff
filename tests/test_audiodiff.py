import json

import numpy as np
import pytest
import soundfile as sf

from audiodiff import metrics
from audiodiff.cli import main
from audiodiff.compare import align, estimate_lag, null_test, spectral_diff

RATE = 48000


def sine(freq=1000.0, amp=0.5, secs=3.0, rate=RATE):
    t = np.arange(int(secs * rate)) / rate
    return amp * np.sin(2 * np.pi * freq * t)


def test_sample_peak_and_rms_of_sine():
    x = sine(amp=0.5)
    assert metrics.sample_peak_db(x) == pytest.approx(-6.02, abs=0.01)
    assert metrics.rms_db(x) == pytest.approx(-9.03, abs=0.01)


def test_true_peak_exceeds_sample_peak_for_intersample_peaks():
    # fs/4 sine phased so samples land at +-0.707 of the true crest: sample peak reads ~-3 dB, true peak ~0 dB.
    n = np.arange(RATE)
    x = np.sin(2 * np.pi * (RATE / 4) * n / RATE + np.pi / 4)
    assert metrics.sample_peak_db(x) == pytest.approx(-3.01, abs=0.05)
    # small tolerance: the abruptly started sine excites resampler edge ringing
    assert metrics.true_peak_db(x) == pytest.approx(0.0, abs=0.25)


def test_lufs_matches_pyloudnorm():
    pyln = pytest.importorskip("pyloudnorm")
    rng = np.random.default_rng(0)
    x = np.column_stack([sine(440, 0.3) + 0.02 * rng.standard_normal(RATE * 3),
                         sine(880, 0.2) + 0.02 * rng.standard_normal(RATE * 3)])
    ours = metrics.integrated_lufs(x, RATE)
    theirs = pyln.Meter(RATE).integrated_loudness(x)
    assert ours == pytest.approx(theirs, abs=0.05)


def test_lufs_known_reference_sine():
    # BS.1770: a 997 Hz full-scale sine on one channel measures about -3.01 LUFS mono.
    x = sine(997, 1.0, secs=5)
    assert metrics.integrated_lufs(x, RATE) == pytest.approx(-3.01, abs=0.1)


def test_lufs_too_short_returns_neg_inf():
    assert metrics.integrated_lufs(sine(secs=0.2), RATE) == float("-inf")


def test_null_identical_is_bit_identical():
    x = sine()
    r = null_test(x, x.copy())
    assert r["bit_identical"] is True
    assert r["residual_peak_dbfs"] <= -200


def test_null_depth_for_known_gain_error():
    x = sine()
    r = null_test(x, x * 1.01)  # 1% gain error -> residual 40 dB below signal
    assert r["null_depth_db"] == pytest.approx(40.0, abs=0.1)


@pytest.mark.parametrize("lag", [0, 37, -113, 480])
def test_lag_estimation_and_alignment(lag):
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(RATE)
    test = np.roll(ref, lag)
    if lag > 0:
        test[:lag] = 0
    elif lag < 0:
        test[lag:] = 0
    est = estimate_lag(ref, test, max_lag=2000)
    assert est == lag
    a, b = align(ref, test, est)
    assert null_test(a, b)["null_depth_db"] > 100 or null_test(a, b)["bit_identical"]


def test_spectral_diff_detects_high_shelf_cut():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(RATE * 4) * 0.1
    from scipy import signal
    sos = signal.butter(4, 6000, "low", fs=RATE, output="sos")
    test = signal.sosfilt(sos, ref)
    s = spectral_diff(ref, test, RATE)
    assert s["band_diff_db_test_minus_ref"]["8000-16000Hz"] < -10
    assert abs(s["band_diff_db_test_minus_ref"]["250-500Hz"]) < 1


def test_cli_compare_pass_and_fail(tmp_path, capsys):
    x = sine()
    ref, ok, bad = tmp_path / "ref.wav", tmp_path / "ok.wav", tmp_path / "bad.wav"
    sf.write(ref, x, RATE, subtype="FLOAT")
    sf.write(ok, x, RATE, subtype="FLOAT")
    sf.write(bad, x * 0.5, RATE, subtype="FLOAT")

    assert main(["compare", str(ref), str(ok), "--json", "--min-null-depth", "90"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is True and out["null"]["bit_identical"] is True

    assert main(["compare", str(ref), str(bad), "--json", "--max-lufs-diff", "1"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False and out["lufs_diff"] == pytest.approx(-6.02, abs=0.05)


def test_cli_sample_rate_mismatch_is_error(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    sf.write(a, sine(rate=44100), 44100)
    sf.write(b, sine(rate=48000), 48000)
    assert main(["compare", str(a), str(b)]) == 2


def test_cli_missing_file_is_error(tmp_path):
    assert main(["info", str(tmp_path / "nope.wav")]) == 2
