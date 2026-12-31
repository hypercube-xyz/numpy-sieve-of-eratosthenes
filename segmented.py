from collections.abc import Iterator
from math import isqrt

import numpy as np

from eratosthenes import _validate_limit
from eratosthenes import eratosthenes as _direct_sieve

__all__ = ["count_primes", "eratosthenes"]

_SEGMENT_SIZE = 8 << 20


def _segments(
    limit: int, segment_size: int | np.integer | None = None
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield masks backed by one buffer; each is valid until the next iteration."""
    if segment_size is None:
        segment_size = _SEGMENT_SIZE
    else:
        segment_size = _validate_limit(segment_size, name="segment_size", minimum=1)
    if limit < 3:
        return

    base_primes = _direct_sieve(isqrt(limit))[1:].tolist()
    buffer = np.empty(min(segment_size, (limit - 1) // 2), dtype=np.bool_)

    for low in range(3, limit + 1, 2 * segment_size):
        size = min(segment_size, (limit - low) // 2 + 1)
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
            if start <= high:
                mask[(start - low) // 2 :: prime] = False

        yield low, mask


def _prime_chunks(
    limit: int, segment_size: int | np.integer | None
) -> Iterator[np.ndarray]:
    """Yield independent chunks so the last mask expires before concatenation."""
    if limit >= 2:
        yield np.array([2], dtype=np.int64)
    for low, mask in _segments(limit, segment_size):
        chunk = np.flatnonzero(mask).astype(np.int64, copy=False)
        if not chunk.size:
            continue
        chunk *= 2
        chunk += low
        yield chunk


def eratosthenes(
    limit: int | np.integer, *, segment_size: int | np.integer | None = None
) -> np.ndarray:
    """Return primes through limit, marking up to segment_size odd numbers at once."""
    limit = _validate_limit(limit)
    chunks = list(_prime_chunks(limit, segment_size))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)


def count_primes(
    limit: int | np.integer, *, segment_size: int | np.integer | None = None
) -> int:
    """Count primes through limit, marking up to segment_size odd numbers at once."""
    limit = _validate_limit(limit)
    return int(limit >= 2) + sum(
        int(np.count_nonzero(mask)) for _, mask in _segments(limit, segment_size)
    )
