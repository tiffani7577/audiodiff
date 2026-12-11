# audiodiff

Reproducible QA checks for audio files. Point it at a reference and a rendered file, get objective numbers and a pass/fail exit code you can use in CI.

Built for the case where "sounds fine" is not an acceptable test: verifying plugin renders, DSP refactors, export pipelines, and generated audio.

## What it measures

| Check | Detail |
|---|---|
| Sample peak / true peak | dBFS and dBTP (4x polyphase oversampling) |
| Integrated loudness | LUFS per ITU-R BS.1770-4 with absolute and relative gating, cross-checked against `pyloudnorm` in the tests |
| RMS, DC offset, clipped samples | Basic health checks |
| Length and sample rate | Mismatch detection, exact sample counts |
| Latency | FFT cross-correlation estimate, optional auto-alignment (`--align`) |
| Null test | Subtract and report residual level, null depth in dB, bit-identical flag |
| Spectral diff | Average log-spectrum difference overall and per frequency band |

## Install

```bash
pip install -e .
```

## Use

```bash
# measure one file
audiodiff info mix.wav

# compare a render to a reference, fail the build if it drifts
audiodiff compare ref.wav render.wav --align \
  --max-length-diff 0 --min-null-depth 60 \
  --max-lufs-diff 0.5 --max-true-peak -1.0 --max-spectral-diff 1.0

# machine-readable
audiodiff compare ref.wav render.wav --json
```

Exit codes: `0` pass, `1` a threshold failed, `2` usage or file error (including sample-rate mismatch).

## Example

A reference compared with a render that has 96 samples of latency, -1 dB of gain and a gentle low-pass:

```
alignment_lag_samples: 97
length_diff_samples: 96
null depth: 17.2 dB   (not bit-identical)
lufs_diff: -1.088
band diff:  500-2000Hz -1.0 dB | 8000-16000Hz -11.3 dB | 16000-22050Hz -30.4 dB
failures: length diff 96 samples > 0, null depth 17.156 dB < 40.0, LUFS diff -1.088 > 0.5
exit code 1
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Covers known-answer cases (sine peak and RMS, BS.1770 reference level), a LUFS cross-check against `pyloudnorm`, true-peak behavior on inter-sample peaks, null depth for a known gain error, lag recovery for several offsets, spectral detection of a filter, and CLI pass/fail/error exit codes.

## Limits

- Files must share a sample rate (resample first).
- LUFS is integrated loudness only (no momentary, short-term or LRA yet).
- Spectral diff uses a mono mixdown.

## License

MIT
