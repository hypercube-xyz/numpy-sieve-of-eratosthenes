from collections.abc import Iterator
from math import isqrt

import numpy as np

from eratosthenes import _validate_limit
from eratosthenes import eratosthenes as _direct_sieve

__all__ = ["count_primes", "eratosthenes"]

_SEGMENT_SIZE = 8 << 20


def _segments(limit: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield masks backed by one buffer; each is valid until the next iteration."""
    base_primes = _direct_sieve(isqrt(limit))[1:].tolist()
    buffer = np.empty(min(_SEGMENT_SIZE, (limit - 1) // 2), dtype=np.bool_)

    for low in range(3, limit + 1, 2 * _SEGMENT_SIZE):
        size = min(_SEGMENT_SIZE, (limit - low) // 2 + 1)
        high = low + 2 * size - 2
        mask = buffer[:size]
        mask.fill(True)

        for prime in base_primes:
            square = prime * prime
            if square > high:
                break

            start = max(square, low + (-low % prime))
            if start % 2 == 0:
                start += prime
            mask[(start - low) // 2 :: prime] = False

        yield low, mask


def _prime_chunks(limit: int) -> Iterator[np.ndarray]:
    """Yield independent chunks so the last mask expires before concatenation."""
    yield np.array([2], dtype=np.int64)
    for low, mask in _segments(limit):
        chunk = np.flatnonzero(mask).astype(np.int64, copy=False)
        chunk *= 2
        chunk += low
        yield chunk


def eratosthenes(limit: int | np.integer) -> np.ndarray:
    """Return primes up to and including limit using a segmented sieve."""
    limit = _validate_limit(limit)
    if limit < 2:
        return np.empty(0, dtype=np.int64)

    return np.concatenate(list(_prime_chunks(limit)))


def count_primes(limit: int | np.integer) -> int:
    """Count primes up to and including limit using a segmented sieve."""
    limit = _validate_limit(limit)
    if limit < 2:
        return 0
    return 1 + sum(int(np.count_nonzero(mask)) for _, mask in _segments(limit))
