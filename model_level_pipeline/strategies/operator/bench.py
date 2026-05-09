"""CLI placeholder for model-level operator drilldown bench records.

Real kernel compilation/execution is intentionally not embedded here yet. The
module provides a stable command target and emits parseable key-value output
when a caller supplies precomputed metrics.
"""

from __future__ import annotations

import argparse
import time


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="")
    parser.add_argument("--sizes", default="all")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--correctness", default="UNKNOWN")
    parser.add_argument("--speedup-vs-pytorch", type=float)
    parser.add_argument("--latency-us", type=float)
    parser.add_argument("--throughput-tflops", type=float)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    print(f"kernel_type: {args.kernel or 'unknown'}")
    print(f"correctness: {args.correctness}")
    if args.throughput_tflops is not None:
        print(f"throughput_tflops: {args.throughput_tflops:.6f}")
    if args.speedup_vs_pytorch is not None:
        print(f"speedup_vs_pytorch: {args.speedup_vs_pytorch:.6f}x")
    if args.latency_us is not None:
        print(f"latency_us: {args.latency_us:.6f}")
    print(f"bench_time_seconds: {0.0 if args.quick else time.monotonic() * 0.0:.6f}")
    print("bottleneck: operator_drilldown_pending")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
