import argparse
import platform
import sys
from collections.abc import Callable
from functools import partial
from math import isqrt
from statistics import median, quantiles
from struct import calcsize
from time import perf_counter

import numpy as np

import eratosthenes as direct
import segmented

Operation = Callable[[int], int | list[int] | np.ndarray]


def _python_mask(limit: int) -> list[bool]:
    mask = [True] * ((limit + 1) // 2)

    for prime in range(3, isqrt(limit) + 1, 2):
        if mask[prime // 2]:
            for index in range(prime * prime // 2, len(mask), prime):
                mask[index] = False

    return mask


def _bytearray_mask(limit: int) -> bytearray:
    mask = bytearray(b"\x01") * ((limit + 1) // 2)

    for prime in range(3, isqrt(limit) + 1, 2):
        if mask[prime // 2]:
            start = prime * prime // 2
            # Extended slices require one replacement byte per marked index.
            mask[start::prime] = bytearray(len(range(start, len(mask), prime)))

    return mask


def _primes_from_mask(mask: list[bool] | bytearray) -> list[int]:
    primes = [2 * index + 1 for index, prime in enumerate(mask) if prime]
    primes[0] = 2
    return primes


def _python_eratosthenes(limit: int) -> list[int]:
    limit = direct._validate_limit(limit)
    if limit < 2:
        return []
    return _primes_from_mask(_python_mask(limit))


def _python_count_primes(limit: int) -> int:
    limit = direct._validate_limit(limit)
    if limit < 2:
        return 0
    return sum(_python_mask(limit))


def _bytearray_eratosthenes(limit: int) -> list[int]:
    limit = direct._validate_limit(limit)
    if limit < 2:
        return []
    return _primes_from_mask(_bytearray_mask(limit))


def _bytearray_count_primes(limit: int) -> int:
    limit = direct._validate_limit(limit)
    if limit < 2:
        return 0
    return _bytearray_mask(limit).count(1)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the NumPy Sieve of Eratosthenes."
    )
    parser.add_argument(
        "limits",
        nargs="*",
        type=int,
        default=[1_000_000, 10_000_000, 100_000_000],
        help="inclusive limits to benchmark (default: %(default)s)",
    )
    parser.add_argument(
        "--operation",
        choices=("find", "count", "both"),
        default="both",
    )
    parser.add_argument(
        "--algorithm",
        choices=("python", "bytearray", "direct", "segmented", "numpy", "all"),
        default="numpy",
    )
    parser.add_argument(
        "--segment-size",
        type=int,
        default=segmented._SEGMENT_SIZE,
        help="odd candidates per NumPy segment, one byte each (default: %(default)s)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="executions per case (default: 5)",
    )
    args = parser.parse_intermixed_args()

    if any(limit < 0 for limit in args.limits):
        parser.error("limits must be greater than or equal to 0")
    if args.repeats < 1:
        parser.error("--repeats must be greater than 0")
    if not 1 <= args.segment_size <= sys.maxsize:
        parser.error(f"--segment-size must be between 1 and {sys.maxsize}")
    return args


class _CountMismatch(ValueError):
    """Two benchmark observations for the same limit disagree."""


def _measure(
    function: Operation, limit: int, repeats: int, expected_count: int | None = None
) -> tuple[float, float | None, int, int]:
    durations = []
    count = result_bytes = 0

    for execution in range(repeats):
        started = perf_counter()
        result = function(limit)
        durations.append(perf_counter() - started)

        count = result if isinstance(result, int) else len(result)
        if expected_count is None:
            expected_count = count
        elif count != expected_count:
            raise _CountMismatch(
                f"prime count mismatch on run {execution + 1}: "
                f"expected {expected_count}, got {count}"
            )

        if execution == 0:
            if isinstance(result, np.ndarray):
                result_bytes = result.nbytes
            elif isinstance(result, list):
                result_bytes = sys.getsizeof(result) + sum(map(sys.getsizeof, result))
        del result

    iqr = None
    if repeats > 1:
        q1, _, q3 = quantiles(durations, n=4, method="inclusive")
        iqr = q3 - q1
    return median(durations), iqr, count, result_bytes


def main() -> int:
    args = _parse_args()
    implementations: dict[str, dict[str, Operation]] = {
        "python": {
            "find": _python_eratosthenes,
            "count": _python_count_primes,
        },
        "bytearray": {
            "find": _bytearray_eratosthenes,
            "count": _bytearray_count_primes,
        },
        "direct": {
            "find": direct.eratosthenes,
            "count": direct.count_primes,
        },
        "segmented": {
            "find": partial(segmented.eratosthenes, segment_size=args.segment_size),
            "count": partial(segmented.count_primes, segment_size=args.segment_size),
        },
    }
    operation_names = (
        ("find", "count") if args.operation == "both" else (args.operation,)
    )
    if args.algorithm == "all":
        algorithm_names = tuple(implementations)
    elif args.algorithm == "numpy":
        algorithm_names = ("direct", "segmented")
    else:
        algorithm_names = (args.algorithm,)

    runtime = (
        f"{platform.python_implementation()} {platform.python_version()} | "
        f"NumPy {np.__version__} | {platform.machine()} | Repeats: {args.repeats}"
    )
    if "segmented" in algorithm_names:
        runtime += f" | Segment size: {args.segment_size:,} odd candidates"
    print(runtime)
    print(
        f"{'Limit':>14}  {'Algorithm':>16}  {'Operation':>9}  "
        f"{'Median time':>12}  {'IQR':>12}  "
        f"{'Primes':>11}  {'Mask storage MiB':>16}  {'Result MiB':>10}",
        flush=True,
    )

    failed = False
    references: dict[int, tuple[int, str]] = {}
    for limit in args.limits:
        for algorithm in algorithm_names:
            if algorithm == "python":
                label = "Python baseline"
            elif algorithm == "bytearray":
                label = "Python bytearray"
            else:
                label = f"NumPy {algorithm}"
            for operation in operation_names:
                case = f"{limit:>14,}  {label:>16}  {operation:>9}"
                reference = references.get(limit)
                try:
                    duration, iqr, count, result_bytes = _measure(
                        implementations[algorithm][operation],
                        limit,
                        args.repeats,
                        expected_count=reference[0] if reference else None,
                    )
                except (MemoryError, ValueError) as error:
                    message = str(error) or type(error).__name__
                    if isinstance(error, _CountMismatch):
                        source = reference[1] if reference else "run 1 of this case"
                        message += f" (reference from {source})"
                    print(f"{case}  error: {message}", flush=True)
                    failed = True
                    continue

                if reference is None:
                    references[limit] = count, f"{label} {operation}"
                if limit < 2:
                    mask_bytes = 0
                elif algorithm == "python":
                    mask_bytes = sys.getsizeof([]) + ((limit + 1) // 2) * calcsize("P")
                elif algorithm == "segmented":
                    mask_bytes = min(args.segment_size, (limit - 1) // 2)
                else:
                    mask_bytes = (limit + 1) // 2
                spread = f"{iqr:.6g}s" if iqr is not None else "n/a"
                print(
                    f"{case}  {duration:>11.6g}s  {spread:>12}  {count:>11,}  "
                    f"{mask_bytes / 1024**2:>16.2f}  "
                    f"{result_bytes / 1024**2:>10.2f}",
                    flush=True,
                )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
