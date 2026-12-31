# NumPy Sieve of Eratosthenes

[![Tests](https://github.com/hypercube-xyz/numpy-sieve-of-eratosthenes/actions/workflows/tests.yml/badge.svg)](https://github.com/hypercube-xyz/numpy-sieve-of-eratosthenes/actions/workflows/tests.yml)

*How much faster can the same algorithm run when we change how we store and process its data?*

I started with a simpler question. **Is Python really that slow?**

While experimenting with the Sieve of Eratosthenes, I discovered almost by
accident how fast NumPy could make it. I was still writing Python, and the
sieve was still crossing out the same multiples. I wanted to understand why
it ran so much faster.

This is an educational project about array processing, memory representation
and Python performance with NumPy. It follows two implementations of the
same sieve. The [direct sieve](eratosthenes.py) marks one array covering the
full range. The [segmented sieve](segmented.py) reuses a smaller array and
changes the order of the writes.

[Usage and tests](#usage-and-tests) · [Direct sieve](#the-direct-sieve) · [Segmented sieve](#the-segmented-sieve) · [Benchmarks](#benchmarks)

## The Sieve of Eratosthenes

Start with every integer from 2 through an inclusive limit. Take the next
unmarked number in ascending order and mark its larger multiples as
composite. The numbers left unmarked are prime.

For a limit of **49**, only four primes need a marking pass.

| Prime | First multiple to mark | Reason |
| ---: | ---: | :--- |
| 2 | 4 | Every larger even number is composite. |
| 3 | 9 | The pass for 2 already covered 6. |
| 5 | 25 | The passes for 2 and 3 covered 10, 15 and 20. |
| 7 | 49 | The square itself is still in range. |

For any prime `p`, marking can start at `p²`. Every smaller composite
multiple of `p` has a smaller prime factor. We can stop after
`isqrt(limit)` because every composite in the range has at least one
prime factor at or below that bound.

## Why Store Even Numbers?

The first pass is entirely predictable. We can keep 2 and leave all larger
even numbers out of the array. A boolean mask records which candidates
remain. In the direct sieve, slot 0 holds the flag for 2.

| Slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Number | 2 | 3 | 5 | 7 | **9** | 11 | 13 | **15** | 17 | 19 | **21** |

For every index `i >= 1`, the corresponding number is `2 * i + 1`.
In the other direction, an odd candidate `x` maps to index `x // 2`.

This halves the mask size and changes the stride. The odd multiples of 3
are six integers apart, so 9, 15 and 21 occupy slots 4, 7 and 10.
In general, a step of `2 * p` along the number line becomes a step of `p`
in the array.

## Moving the Inner Loop into NumPy

At a limit of ten million, the pass for 3 writes **1,666,666 flags**.
A Python loop describes each write separately.

```python
for i in range(4, len(mask), 3):
    mask[i] = False
```

The entire sequence of indices is known before the loop starts. A NumPy
slice expresses it in one assignment.

```python
mask[4::3] = False
```

I timed just this pass on a Xeon Platinum 8370C, first changing the
container and then changing how the same NumPy array was written.
Each column reports the median of 12 samples in a separate process.

| Marking multiples of 3 | Run 1 | Run 2 |
| :--- | ---: | ---: |
| Python list, indexed writes | 38.697 ms | 40.420 ms |
| NumPy array, indexed writes | 98.938 ms | 98.329 ms |
| NumPy array, slice assignment | **0.658 ms** | **0.718 ms** |

Switching to an array made the Python loop slower. The speedup came from
**vectorization**. Python describes a whole progression in one operation,
and NumPy runs the inner loop. We can inspect the slice to see how.

```python
import numpy as np

mask = np.ones(5_000_000, dtype=np.bool_)
multiples = mask[4::3]

print(multiples.size, multiples.strides, np.shares_memory(mask, multiples))
# 1666666 (3,) True
```

Each boolean occupies one byte. The view starts four bytes into the
original buffer and advances three bytes per element. It shares storage
with the mask, so writing through the view updates the mask in place.

In NumPy 2.5.1, [integer assignment](https://github.com/numpy/numpy/blob/v2.5.1/numpy/_core/src/multiarray/mapping.c#L1873-L1892)
resolves an index and stores a value on each Python iteration.
[Slice assignment](https://github.com/numpy/numpy/blob/v2.5.1/numpy/_core/src/multiarray/mapping.c#L1959-L1982)
builds a view once. The [compiled scalar assignment loop](https://github.com/numpy/numpy/blob/v2.5.1/numpy/_core/src/multiarray/array_assign_scalar.c#L93-L105)
uses a source stride of zero to reuse `False` and a destination stride
of three bytes to reach the next flag.

<details>
<summary>Reproduce the single-pass experiment</summary>

Each column is a separate run on a Linux VM with an Intel Xeon Platinum
8370C, CPython 3.12.16 and NumPy 2.5.1. Run the script twice in fresh
processes. Each run tries all six orderings twice and reports the median
of 12 measurements per method. Allocation, reset and comparison of all
five million flags happen outside the timer.

```python
from itertools import permutations
from statistics import median
from time import perf_counter_ns

import numpy as np


def mark_one_at_a_time(mask):
    for i in range(4, len(mask), 3):
        mask[i] = False


def mark_together(mask):
    mask[4::3] = False


size = 5_000_000
array = np.empty(size, dtype=np.bool_)
expected = np.ones(size, dtype=np.bool_)
mark_one_at_a_time(expected)
assert np.count_nonzero(~expected) == 1_666_666

times = {"list loop": [], "array loop": [], "array slice": []}
for _ in range(2):
    for order in permutations(times):
        for name in order:
            if name == "list loop":
                mask = [True] * size
            else:
                mask = array
                mask.fill(True)
            mark = mark_together if name == "array slice" else mark_one_at_a_time
            start = perf_counter_ns()
            mark(mask)
            elapsed = perf_counter_ns() - start
            times[name].append(elapsed / 1e6)
            assert np.array_equal(mask, expected)

for name, samples in times.items():
    print(name, round(median(samples), 3), "ms")
```

</details>

## The Direct Sieve

The [direct implementation](eratosthenes.py) applies the same indexing
rule to every odd prime. Python selects the next prime. NumPy marks all
its odd multiples from `p²` onward.

```python
from math import isqrt

import numpy as np

limit = 49
mask = np.ones((limit + 1) // 2, dtype=np.bool_)

for prime in range(3, isqrt(limit) + 1, 2):
    if mask[prime // 2]:
        mask[prime * prime // 2 :: prime] = False

print(np.count_nonzero(mask))
# 15
```

At ten million, the direct sieve issues 445 marking slices. The equivalent
explicit loop performs 8,925,144 indexed assignments, including repeated
visits to the same composite.

The two Python baselines in [benchmark.py](benchmark.py) help separate
these costs. A `list` stores references and uses an explicit loop.
A `bytearray` stores one byte per flag and supports stepped slices, but
needs one replacement byte per selected position. NumPy can broadcast
a single scalar across the slice.

## When Memory Becomes the Bottleneck

Follow the flag for **45**. The pass for 3 clears it. The pass for 5
writes to it again. How much of the array does the sieve traverse
between those two visits?

At a limit of 49, the direct mask occupies 25 bytes. At a billion it
occupies **476.84 MiB**. The pass for 3 continues across almost the
entire mask before the pass for 5 returns to the beginning.

Slice assignment reduces Python overhead, but the processor still has
to access the data. If we finish all the work on one small region first,
successive passes have a better chance of finding those bytes in cache.

## The Segmented Sieve

The [segmented implementation](segmented.py) uses the direct sieve to find
base primes through `isqrt(limit)`. It handles 2 separately, then fills and
reuses one boolean buffer for successive ranges of odd candidates.

For the same limit of 49, let the buffer hold 12 candidates. Each cell
shows the multiples marked by one prime in one segment.

| Prime | First 12 odds, 3–25 | Next 12 odds, 27–49 |
| ---: | :--- | :--- |
| 3 | 9, 15, 21 | 27, 33, 39, **45** |
| 5 | 25 | 35, **45** |
| 7 | — | 49 |

**Read across the rows** for the direct sieve. It finishes the pass for
3 over the entire range before starting the pass for 5.

**Read down the columns** for the segmented sieve. It finishes 3–25,
counts or saves the survivors, then reuses the same 12 bytes for 27–49.
Both visits to 45 now happen while processing the second segment.

The extra work is finding where each slice starts. In a segment beginning
at the odd number `low`, index `i` represents `low + 2 * i`. The expression
`-low % p` gives the distance to the first multiple of `p` at or above
`low`. Taking the maximum with `p²` prevents us from marking `p` itself.

```python
# low and high are the first and last odd numbers in this segment.
start = max(p * p, low + (-low % p))
if start % 2 == 0:
    start += p
if start <= high:
    mask[(start - low) // 2 :: p] = False
```

For `p = 5` and `low = 27`, the first multiple in range is 30. The mask
only stores odd numbers, so we advance to 35. Its local index is
`(35 - 27) // 2 = 4`. Five slots later we reach 45.

<details>
<summary>Compare the two execution paths</summary>

```mermaid
flowchart LR
    A["Allocate one odd-only mask"] --> B["Mark each prime's multiples across the mask"]
    B --> C["Scan once"]
    C --> D["Count or return primes"]
```

```mermaid
flowchart LR
    A["Find base primes"] --> B["Fill the reusable buffer"]
    B --> C["Mark this segment"]
    C --> D["Count or save survivors"]
    D --> E{"More segments?"}
    E -->|Yes| B
    E -->|No| F["Return count or join chunks"]
```

</details>

## Same Algorithm, Different Performance

For a limit of 49, both orders make 11 writes. The direct sieve uses three
slices and the segmented sieve uses five. At a billion the difference in
slice counts is much larger.

| Main marking pass through 1,000,000,000 | Direct | Segmented |
| :--- | ---: | ---: |
| Marking mask | 476.84 MiB | 8 MiB |
| Marking slices | 3,400 | 143,336 |
| Flags selected, including repeats | 1,024,745,559 | 1,024,745,559 |
| Primes found | 50,847,534 | 50,847,534 |

For each odd prime `p` through `√n`, the sieve marks every `p`th slot
starting at `p² // 2` in the direct mask. Splitting that progression into
shorter slices preserves every write. Summed over all these primes, the
composite marking work remains **`O(n log log n)`** in both versions.

There is a cost to doing that. With `S` segments, this implementation
performs up to `O(S · π(√n))` Python-level checks on base primes, where
`π(x)` counts primes up to `x`. A smaller buffer reduces the working set
but increases the number of times Python has to set up a slice.

<details>
<summary>Verify the slice and write counts</summary>

Each odd base prime contributes one direct slice. With these inputs it also
contributes one slice per segment starting with the segment containing its
square. Even the last segment has 5,072,127 candidates, more than the
largest stride of 31,607. Smaller segments can have empty slices.

```python
from math import isqrt
from eratosthenes import eratosthenes

n = 1_000_000_000
size = 8 << 20
odds = (n - 1) // 2
segments = (odds + size - 1) // size
primes = eratosthenes(isqrt(n))[1:].tolist()  # skip 2

first_segment = [(p * p - 3) // (2 * size) for p in primes]
slices = sum(segments - first for first in first_segment)
marks = sum(len(range(p * p, n + 1, 2 * p)) for p in primes)

print(segments, len(primes), slices, marks)
# 60 3400 143336 1024745559
```

These totals cover composite marking in the main range. They exclude base
prime generation, mask initialization and scanning. A repeated write to
a flag counts again, regardless of how many memory transactions the CPU
performs.

</details>

### Counting and returning primes

`count_primes()` uses `np.count_nonzero` to count survivors.
`eratosthenes()` uses `np.flatnonzero` to find their indices and converts
them to `int64` prime values in place.

The segmented sieve keeps one array per nonempty segment, plus an array
for 2. It releases the marking buffer before `np.concatenate` allocates
the final output. The chunks and the output coexist during the copy.

At a billion, the result alone occupies **387.94 MiB**. The two sets of
values occupy about **776 MiB** during concatenation. The 8 MiB limit
applies only to the marking buffer. Counting avoids both sets of values.

## Benchmarks

I ran both versions of `count_primes()` seven times per case on an AMD
Ryzen 5 7500F with 32 GiB of RAM, Windows x64, CPython 3.14.6 and NumPy
2.5.1. The table shows medians using the default 8 MiB segment size.

| Inclusive limit | Direct | Segmented | Direct mask | Segment mask |
| ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 0.311 ms | 0.386 ms | 0.48 MiB | 0.48 MiB |
| 10,000,000 | 4.05 ms | 4.19 ms | 4.77 MiB | 4.77 MiB |
| 100,000,000 | 119.24 ms | 45.60 ms | 47.68 MiB | 8.00 MiB |
| 1,000,000,000 | 2.295 s | 0.531 s | 476.84 MiB | 8.00 MiB |

The first two limits fit in one segment. At a billion, the segmented
sieve processed 60 segments with one buffer and ran **4.32 times as fast**
despite issuing about **42 times as many marking slices**. The results
are consistent with better memory locality. Timings alone cannot measure
cache misses or predict the crossover point on another machine.

<details>
<summary>Reproduce the measurements and read the output</summary>

```bash
python benchmark.py 1000000 10000000 100000000 --algorithm all --repeats 7
python benchmark.py 1000000000 --algorithm numpy --repeats 7
```

The commands time both `find` and `count`. The table uses the NumPy
`count` rows. To run just those rows, use `--algorithm numpy --operation count`.

By default, [benchmark.py](benchmark.py) runs both NumPy implementations
at 1, 10 and 100 million. Each case runs five times.

| Option | Values | Default |
| :--- | :--- | :--- |
| `--algorithm` | `python`, `bytearray`, `direct`, `segmented`, `numpy` (both NumPy versions), `all` | `numpy` |
| `--operation` | `find`, `count`, `both` | `both` |
| `--segment-size` | Odd candidates per segment, segmented only | `8388608` |
| `--repeats` | Executions per case | `5` |

The timer wraps the function call, including mask allocation or reset
and either building the result or counting flags. The benchmark reports
the median and the interquartile range (75th minus 25th percentile,
inclusive quartiles). A single run reports `n/a` for the spread.

For a Python list, mask storage includes the header and pointer slots.
For `bytearray` and NumPy it covers the buffer alone. Result sizes measure
array payloads or estimate the size of a Python list and its integers.
Temporary storage and allocator overhead can raise the peak.

After timing, the benchmark checks the count. It remembers the first
successful case for each numeric limit, even when that limit appears
again. A mismatch reports both counts and names the reference case.
The remaining cases run and the process exits with status 1 if any
case failed. The header records the repeat count. The benchmark flushes
the header and each row so redirected output shows progress.

</details>

## What I Learned

I started out asking whether Python was slow. The experiment that changed
how I thought about it was the pass for 3. The same NumPy array, holding
the same values, took about 99 ms to mark one element at a time and less
than a millisecond to mark with a slice.

The second surprise was that issuing more slices could make the sieve
faster. Once NumPy handled the inner loop, the order in which I visited
the data mattered enough to change which implementation I would use.

I start with the direct sieve for its simplicity. For large counts, I try
the segmented sieve and measure it on the target machine. If I need the
primes themselves, I budget for the output first.

## Usage and Tests

Use CPython 3.12 or later with NumPy 2.5.1 or later. From the repository
root, install the dependency and run the tests.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

```python
from eratosthenes import eratosthenes
from segmented import count_primes

print(eratosthenes(30))
# [ 2  3  5  7 11 13 17 19 23 29]

print(count_primes(1_000_000))
# 78498

print(count_primes(100_000_000, segment_size=1 << 20))
# 5761455
```

Both [eratosthenes.py](eratosthenes.py) and [segmented.py](segmented.py)
expose the same two functions. The upper limit is inclusive.

| Call | Result | When to use it |
| :--- | :--- | :--- |
| `count_primes(limit)` | Python `int` | You only need the number of primes. |
| `eratosthenes(limit)` | Sorted, one-dimensional NumPy `int64` array | You need the prime values. |

The segmented functions accept a keyword-only `segment_size` measured in
odd candidates, one byte each. Omitting it or passing `None` selects the
default of 8,388,608 candidates. The buffer shrinks to fit smaller inputs.

<details>
<summary>Input contract and test coverage</summary>

Use a nonnegative Python or NumPy integer for `limit` and a positive
integer for an explicit segment size. Booleans, timedeltas and
non-integers raise `TypeError`. Out-of-range values, including integers
above `np.iinfo(np.intp).max`, raise `ValueError`. Valid requests can
still exhaust memory. Limits 0 and 1 give an empty array or a zero count.

The [test suite](test_eratosthenes.py) compares actual prime values against
independent trial division for every limit from 0 through 500 and at
131,101. It also exercises tiny segments, the default buffer boundary,
buffer reuse, memory lifetime and benchmark diagnostics. [CI](.github/workflows/tests.yml)
runs on CPython 3.12, 3.13 and 3.14 with NumPy 2.5.1 pinned on 3.12.

This educational sieve is unsuitable for generating cryptographic primes.

</details>

### Further reading

- [Vectorization in NumPy](https://numpy.org/doc/stable/user/whatisnumpy.html)
- [NumPy array storage](https://numpy.org/doc/stable/reference/arrays.ndarray.html)
- [Indexing and slicing](https://numpy.org/doc/stable/user/basics.indexing.html)
- [Array strides](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html)

Licensed under the [MIT License](LICENSE).
