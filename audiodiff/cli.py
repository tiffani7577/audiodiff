"""Command line interface.

  audiodiff info a.wav
  audiodiff compare ref.wav test.wav [--align] [--json] [thresholds...]

Exit codes: 0 pass, 1 a threshold failed, 2 usage or file error.
"""

from __future__ import annotations

import argparse
import json
import sys

import soundfile as sf

from . import __version__
from .compare import align, estimate_lag, null_test, spectral_diff
from .metrics import analyze


def load(path: str):
    data, rate = sf.read(path, dtype="float64", always_2d=True)
    return data, rate


def cmd_info(args) -> int:
    data, rate = load(args.file)
    out = {"file": args.file, **analyze(data, rate)}
    print(json.dumps(out, indent=2) if args.json else _pretty(out))
    return 0


def cmd_compare(args) -> int:
    ref, r_rate = load(args.ref)
    test, t_rate = load(args.test)
    failures: list[str] = []

    if r_rate != t_rate:
        print(f"error: sample rates differ ({r_rate} vs {t_rate}); resample first", file=sys.stderr)
        return 2

    lag = 0
    if args.align:
        lag = estimate_lag(ref, test, max_lag=int(args.max_lag_ms / 1000 * r_rate))
    ref_a, test_a = align(ref, test, lag)

    report = {
        "ref": {"file": args.ref, **analyze(ref, r_rate)},
        "test": {"file": args.test, **analyze(test, t_rate)},
        "alignment_lag_samples": lag,
        "length_diff_samples": int(len(test) - len(ref)),
        "null": null_test(ref_a, test_a),
        "spectral": spectral_diff(ref_a, test_a, r_rate),
    }
    lu = (report["test"]["integrated_lufs"], report["ref"]["integrated_lufs"])
    report["lufs_diff"] = None if None in lu else round(lu[0] - lu[1], 3)

    # Threshold checks (only evaluated when the flag is given)
    if args.max_length_diff is not None and abs(report["length_diff_samples"]) > args.max_length_diff:
        failures.append(f"length diff {report['length_diff_samples']} samples > {args.max_length_diff}")
    if args.min_null_depth is not None and report["null"]["null_depth_db"] < args.min_null_depth:
        failures.append(f"null depth {report['null']['null_depth_db']} dB < {args.min_null_depth}")
    if args.max_lufs_diff is not None and report["lufs_diff"] is not None and abs(report["lufs_diff"]) > args.max_lufs_diff:
        failures.append(f"LUFS diff {report['lufs_diff']} > {args.max_lufs_diff}")
    if args.max_true_peak is not None and report["test"]["true_peak_dbtp"] > args.max_true_peak:
        failures.append(f"true peak {report['test']['true_peak_dbtp']} dBTP > {args.max_true_peak}")
    if args.max_spectral_diff is not None and report["spectral"]["mean_abs_diff_db"] > args.max_spectral_diff:
        failures.append(f"spectral diff {report['spectral']['mean_abs_diff_db']} dB > {args.max_spectral_diff}")

    report["passed"] = not failures
    report["failures"] = failures
    print(json.dumps(report, indent=2) if args.json else _pretty(report))
    return 0 if not failures else 1


def _pretty(d: dict, indent: int = 0) -> str:
    lines = []
    for k, v in d.items():
        pad = "  " * indent
        if isinstance(v, dict):
            lines.append(f"{pad}{k}:")
            lines.append(_pretty(v, indent + 1))
        else:
            lines.append(f"{pad}{k}: {v}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="audiodiff", description="Reproducible audio QA checks.")
    p.add_argument("--version", action="version", version=f"audiodiff {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("info", help="measure one file")
    i.add_argument("file")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_info)

    c = sub.add_parser("compare", help="compare a test file against a reference")
    c.add_argument("ref")
    c.add_argument("test")
    c.add_argument("--json", action="store_true")
    c.add_argument("--align", action="store_true", help="estimate and remove latency before the null test")
    c.add_argument("--max-lag-ms", type=float, default=100.0)
    c.add_argument("--max-length-diff", type=int, help="fail if length differs by more than N samples")
    c.add_argument("--min-null-depth", type=float, help="fail if null depth is below N dB")
    c.add_argument("--max-lufs-diff", type=float, help="fail if |LUFS diff| exceeds N LU")
    c.add_argument("--max-true-peak", type=float, help="fail if test true peak exceeds N dBTP")
    c.add_argument("--max-spectral-diff", type=float, help="fail if mean spectral diff exceeds N dB")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, RuntimeError, sf.LibsndfileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
