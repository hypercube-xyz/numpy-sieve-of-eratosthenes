import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import isqrt
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import segmented
from benchmark import _measure, _python_count_primes, _python_eratosthenes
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
        for find, count in _IMPLEMENTATIONS:
            for value in (np.int32(30), np.int64(30), np.uint32(30)):
                with self.subTest(function=find.__module__, value=value):
                    np.testing.assert_array_equal(
                        find(value),
                        [2, 3, 5, 7, 11, 13, 17, 19, 23, 29],
                        strict=True,
                    )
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

    def test_benchmark_repeats_are_executions(self) -> None:
        operation = Mock(return_value=7)
        with patch("benchmark.perf_counter", side_effect=range(6)):
            result = _measure(operation, 7, 3)
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(result, (1, 7, 0))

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
