import subprocess
import sys
import unittest
import weakref
from collections.abc import Iterator
from contextlib import redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from math import isqrt
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import segmented
from benchmark import (
    _bytearray_count_primes,
    _bytearray_eratosthenes,
    _measure,
    _python_count_primes,
    _python_eratosthenes,
)
from benchmark import main as benchmark_main
from eratosthenes import count_primes, eratosthenes

_IMPLEMENTATIONS = (
    (eratosthenes, count_primes),
    (segmented.eratosthenes, segmented.count_primes),
)


def reference_primes(limit: int) -> list[int]:
    return [
        value
        for value in range(2, limit + 1)
        if all(value % divisor for divisor in range(2, isqrt(value) + 1))
    ]


class SieveTests(unittest.TestCase):
    def test_matches_reference_for_small_limits(self) -> None:
        for limit in range(501):
            expected = np.asarray(reference_primes(limit), dtype=np.int64)
            for find, count in _IMPLEMENTATIONS:
                with self.subTest(algorithm=find.__module__, limit=limit):
                    np.testing.assert_array_equal(find(limit), expected, strict=True)
                    self.assertEqual(count(limit), expected.size)
            self.assertEqual(_python_eratosthenes(limit), expected.tolist())
            self.assertEqual(_python_count_primes(limit), expected.size)
            self.assertEqual(_bytearray_eratosthenes(limit), expected.tolist())
            self.assertEqual(_bytearray_count_primes(limit), expected.size)

    def test_prime_values_beyond_16_bit_mask_indices(self) -> None:
        # The prime 131101 needs a mask index greater than 65535.
        limit = 131_101
        values = reference_primes(limit)
        expected = np.asarray(values, dtype=np.int64)
        self.assertEqual(_python_eratosthenes(limit), values)
        self.assertEqual(_bytearray_eratosthenes(limit), values)
        for find, _ in _IMPLEMENTATIONS:
            with self.subTest(algorithm=find.__module__):
                np.testing.assert_array_equal(find(limit), expected, strict=True)
        np.testing.assert_array_equal(
            segmented.eratosthenes(limit, segment_size=1 << 16),
            expected,
            strict=True,
        )

    def test_known_prime_count(self) -> None:
        for _, count in _IMPLEMENTATIONS:
            self.assertEqual(count(1_000_000), 78_498)

    def test_count_does_not_build_the_full_prime_array(self) -> None:
        for find, count in _IMPLEMENTATIONS:
            with (
                self.subTest(algorithm=count.__module__),
                patch(f"{find.__module__}.eratosthenes", side_effect=AssertionError),
            ):
                self.assertEqual(count(100), 25)

    def test_count_skips_final_prime_array(self) -> None:
        with patch.object(np, "flatnonzero", side_effect=AssertionError("index array")):
            self.assertEqual(count_primes(30), 10)

        # Segmentation still needs flatnonzero to construct its base primes.
        with (
            patch.object(segmented, "_prime_chunks", side_effect=AssertionError),
            patch.object(
                np, "concatenate", side_effect=AssertionError("joined chunks")
            ),
        ):
            self.assertEqual(segmented.count_primes(30, segment_size=7), 10)

    def test_mask_is_released_before_concatenation(self) -> None:
        # Observe the backing array without extending its lifetime in a mock.
        original_segments = segmented._segments
        original_join = np.concatenate
        buffers: list[weakref.ReferenceType[np.ndarray]] = []
        released: list[bool] = []

        def observe(limit: int, segment_size: int) -> Iterator[tuple[int, np.ndarray]]:
            for low, mask in original_segments(limit, segment_size):
                backing = mask if mask.base is None else mask.base
                buffers.append(weakref.ref(backing))
                yield low, mask

        def join(chunks: list[np.ndarray]) -> np.ndarray:
            released.append(bool(buffers) and all(ref() is None for ref in buffers))
            return original_join(chunks)

        with (
            patch.object(segmented, "_segments", observe),
            patch.object(np, "concatenate", join),
        ):
            result = segmented.eratosthenes(61, segment_size=7)
        self.assertEqual(released, [True])
        np.testing.assert_array_equal(result, eratosthenes(61), strict=True)

    def test_matches_direct_sieve_across_small_segments(self) -> None:
        for limit in range(501):
            with self.subTest(limit=limit):
                expected = eratosthenes(limit)
                np.testing.assert_array_equal(
                    segmented.eratosthenes(limit, segment_size=7), expected, strict=True
                )
                self.assertEqual(
                    segmented.count_primes(limit, segment_size=7), expected.size
                )

    def test_prime_chunks_skip_empty_segments(self) -> None:
        chunks = list(segmented._prime_chunks(25, segment_size=1))
        self.assertTrue(all(chunk.size for chunk in chunks))
        np.testing.assert_array_equal(
            np.concatenate(chunks), eratosthenes(25), strict=True
        )

    def test_segment_size_validation(self) -> None:
        for function in (segmented.eratosthenes, segmented.count_primes):
            for size in (0, -1, sys.maxsize + 1):
                with self.assertRaisesRegex(ValueError, "segment_size"):
                    function(0, segment_size=size)
            for invalid in (True, np.timedelta64(7, "ns")):
                with self.assertRaisesRegex(TypeError, "segment_size"):
                    function(30, segment_size=invalid)  # type: ignore[arg-type]
        self.assertEqual(segmented.count_primes(30, segment_size=np.int32(1)), 10)

    def test_reuses_one_segment_buffer(self) -> None:
        segments = segmented._segments(16_777_219)
        low, first = next(segments)
        self.assertEqual((low, first.nbytes), (3, 8 << 20))
        low, final = next(segments)
        self.assertEqual((low, final.size), (16_777_219, 1))
        self.assertTrue(np.shares_memory(first, final))
        self.assertRaises(StopIteration, next, segments)

    def test_result_contract(self) -> None:
        for find, count in _IMPLEMENTATIONS:
            result = find(100)
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.ndim, 1)
            self.assertEqual(result.dtype, np.dtype(np.int64))
            self.assertIsInstance(count(100), int)

    def test_accepts_numpy_integers(self) -> None:
        expected = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29], dtype=np.int64)
        for find, count in _IMPLEMENTATIONS:
            for value in (np.int32(30), np.int64(30), np.uint32(30)):
                with self.subTest(function=find.__module__, value=value):
                    np.testing.assert_array_equal(find(value), expected, strict=True)
                    self.assertEqual(count(value), 10)

    def test_rejects_invalid_types(self) -> None:
        cases = (True, np.bool_(True), np.timedelta64(30, "ns"), 1.5, "10", None, [10])
        for find, count in _IMPLEMENTATIONS:
            for function in (find, count):
                for value in cases:
                    with (
                        self.subTest(function=function, value=value),
                        self.assertRaises(TypeError),
                    ):
                        function(value)  # type: ignore[arg-type]

    def test_rejects_out_of_range_values(self) -> None:
        too_large = int(np.iinfo(np.intp).max) + 1
        for find, count in _IMPLEMENTATIONS:
            for function in (find, count):
                for value in (-1, np.int64(-1), too_large, np.uint64(2**64 - 1)):
                    with (
                        self.subTest(function=function.__module__, value=value),
                        self.assertRaises(ValueError),
                    ):
                        function(value)

    def test_benchmark_repeats_median_and_iqr(self) -> None:
        operation = Mock(return_value=7)
        clock = [0, 9, 10, 11, 12, 52, 53, 56]  # Durations are 9, 1, 40 and 3.
        with patch("benchmark.perf_counter", side_effect=clock):
            result = _measure(operation, 7, 4)
        self.assertEqual(operation.call_count, 4)
        self.assertEqual(result, (6, 14.25, 7, 0))

    def test_benchmark_default_comparison_and_repeats(self) -> None:
        args = ["benchmark.py", "--operation", "count", "--repeats", "3"]
        with (
            patch.object(sys, "argv", args),
            patch("eratosthenes.count_primes", return_value=10) as direct_count,
            patch.object(segmented, "count_primes", return_value=10) as segment_count,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(benchmark_main(), 0)
        limits = [1_000_000] * 3 + [10_000_000] * 3 + [100_000_000] * 3
        for count in (direct_count, segment_count):
            self.assertEqual([call.args[0] for call in count.call_args_list], limits)

    def test_benchmark_reports_empty_memory_error(self) -> None:
        args = ["benchmark.py", "30", "--operation", "count", "--algorithm", "direct"]
        with (
            patch.object(sys, "argv", args),
            patch("eratosthenes.count_primes", side_effect=MemoryError),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(benchmark_main(), 1)
        self.assertIn("error: MemoryError", output.getvalue())

    def test_benchmark_flushes_header_and_each_case(self) -> None:
        args = [
            "benchmark.py",
            "30",
            "40",
            "50",
            "--operation=count",
            "--algorithm=direct",
            "--repeats=1",
        ]
        stream = BytesIO()
        snapshots = []

        def observe(limit: int) -> int:
            snapshots.append(stream.getvalue())
            if limit == 40:
                raise MemoryError
            return count_primes(limit)

        with (
            TextIOWrapper(stream, encoding="utf-8") as output,
            redirect_stdout(output),
            patch.object(sys, "argv", args),
            patch("eratosthenes.count_primes", observe),
        ):
            self.assertEqual(benchmark_main(), 1)
            snapshots.append(stream.getvalue())
        self.assertEqual([len(s.splitlines()) for s in snapshots], [2, 3, 4, 5])
        self.assertIn(b"Repeats: 1", snapshots[0])
        self.assertIn(b"error: MemoryError", snapshots[2])

    def test_benchmark_accepts_options_between_limits(self) -> None:
        args = ["benchmark.py", "30", "--operation", "count", "40"]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()) as output:
            self.assertEqual(benchmark_main(), 0)
        rows = output.getvalue().splitlines()[2:]
        self.assertEqual([row.split()[0] for row in rows], ["30", "30", "40", "40"])
        self.assertTrue(all("count" in row for row in rows))

    def test_benchmark_all_with_custom_segments(self) -> None:
        args = [
            "benchmark.py",
            "30",
            "--algorithm",
            "all",
            "--segment-size",
            "7",
            "--repeats",
            "1",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(segmented, "_segments", wraps=segmented._segments) as segments,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(benchmark_main(), 0)
        self.assertEqual([call.args for call in segments.call_args_list], [(30, 7)] * 2)
        self.assertEqual(output.getvalue().count("Python bytearray"), 2)
        self.assertEqual(output.getvalue().count("n/a"), 8)

    def test_benchmark_rejects_inconsistent_repeats(self) -> None:
        for first, second in ((0, 1), ([], [2]), (np.array([]), np.array([2]))):
            with (
                self.subTest(result_type=type(first)),
                self.assertRaisesRegex(ValueError, "run 2.*expected 0, got 1"),
            ):
                _measure(Mock(side_effect=[first, second]), 2, 2)

    def test_benchmark_rejects_inconsistent_cases(self) -> None:
        for options in (["--operation", "count"], ["--algorithm", "segmented"]):
            args = ["benchmark.py", "30", "0", "--repeats", "1", *options]
            with (
                self.subTest(options=options),
                patch.object(sys, "argv", args),
                patch.object(segmented, "count_primes", side_effect=[9, 0]) as count,
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(benchmark_main(), 1)
                self.assertEqual(count.call_count, 2)
                self.assertEqual(output.getvalue().count("error:"), 1)
                self.assertIn("expected 10, got 9", output.getvalue())

    def test_benchmark_names_the_reference_on_disagreement(self) -> None:
        args = ["benchmark.py", "30", "--operation", "count", "--repeats", "1"]
        with (
            patch.object(sys, "argv", args),
            patch("eratosthenes.count_primes", return_value=9),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(benchmark_main(), 1)
        self.assertIn("expected 9, got 10", output.getvalue())
        self.assertIn("reference from NumPy direct count", output.getvalue())

    def test_benchmark_checks_repeated_limits(self) -> None:
        args = [
            "benchmark.py",
            "30",
            "0",
            "30",
            "30",
            "--operation",
            "count",
            "--algorithm",
            "segmented",
            "--repeats",
            "1",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(
                segmented, "count_primes", side_effect=[10, 0, 9, 10]
            ) as count,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(benchmark_main(), 1)
        self.assertEqual(count.call_count, 4)
        self.assertEqual(output.getvalue().count("error:"), 1)
        self.assertIn("expected 10, got 9", output.getvalue())

    def test_benchmark_fails_when_a_case_fails(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("benchmark.py")),
                str(int(np.iinfo(np.intp).max) + 1),
                "--repeats",
                "1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 1)
        self.assertIn("error: limit is too large for this platform", completed.stdout)


if __name__ == "__main__":
    unittest.main()
