# NumPy Sieve of Eratosthenes

[![Tests](https://github.com/hypercube-xyz/numpy-sieve-of-eratosthenes/actions/workflows/tests.yml/badge.svg)](https://github.com/hypercube-xyz/numpy-sieve-of-eratosthenes/actions/workflows/tests.yml)

This repository compares four odd-only implementations of the Sieve of
Eratosthenes. Two use Python's built-in `list` and `bytearray` types. The other
two use NumPy, with either a single mask or a reusable segment buffer.

## Quick start

```bash
python -m pip install -r requirements.txt
```

```python
from eratosthenes import count_primes, eratosthenes
from segmented import count_primes as count_primes_segmented

print(eratosthenes(30))
# [ 2  3  5  7 11 13 17 19 23 29]

print(count_primes(1_000_000))
# 78498

print(count_primes_segmented(1_000_000))
# 78498
```

The limit is inclusive: `eratosthenes(30)` considers every integer from `0`
through `30`.

## What the comparison shows

- **Python baseline:** makes the marking loops explicit so their cost can be
  compared with NumPy slice assignments.
- **Python bytearray:** uses one byte per slot and marks composites with slice
  assignment. This shows how much work can move out of the Python loop using
  only built-in types.
- **Direct NumPy:** the simplest NumPy implementation, with one mask for the
  whole range. It was substantially faster than the Python baseline at every
  measured limit.
- **Segmented NumPy:** reuses an 8 MiB marking buffer by default. On the test
  machine it was faster than direct NumPy at 100 million and one billion.
  At smaller limits the results were mixed.

Use `count_primes()` when you only need a count: it avoids constructing the
output array and gives segmentation its clearest memory benefit. Returning
every prime still requires substantial memory in either implementation.
See the [benchmark results](#benchmark-results) for timings and machine details;
the crossover point depends on hardware and workload.

## Repository layout

| File | Purpose |
| :--- | :--- |
| `eratosthenes.py` | Direct, odd-only NumPy sieve; returns primes or a count |
| `segmented.py` | Uses direct base primes, then marks one reusable segment at a time |
| `benchmark.py` | List and bytearray baselines, timing and consistency checks |
| `test_eratosthenes.py` | Reference comparisons, boundaries, contracts, and regression checks |

Both Python baselines use the same odd-only index mapping as the direct NumPy
sieve. They share the code for turning surviving indices into a list of primes.

## Requirements

- CPython 3.12 or later; CI currently tests 3.12 through 3.14
- NumPy 2.5.1 or later

Run commands from the cloned repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

The examples use `python` consistently so installation, tests, and benchmarks
run with the same interpreter. On Windows, `py -3` may be used in place of
every `python` command.

## Interface

Both modules expose the same small interface for examples, tests, and
benchmarks. The modules are imported directly from the repository root and do
not provide a packaged or versioned library interface.

`eratosthenes(limit)` returns a one-dimensional NumPy `int64` array, while
`count_primes(limit)` returns a Python `int` without building the final prime
array. Import the functions from the implementation you want to run.

`limit` must be a non-negative Python or NumPy integer. Boolean and non-integer
values raise `TypeError`. Negative values and values beyond the platform index
range raise `ValueError`. A valid but impractically large request may still
raise `MemoryError`.

Both functions in `segmented.py` also accept a keyword-only `segment_size`.
It sets the maximum number of odd candidates in each segment and must be a
positive integer within the platform index range. For example,
`count_primes_segmented(100_000_000, segment_size=1 << 20)` uses a 1 MiB mask.

## Implementation design

### Sieve bounds

For each discovered prime `p`, the sieve marks multiples of `p` as composite. It
only needs possible factors through `sqrt(limit)`, and marking can begin at
`p²` because smaller multiples were already handled by smaller prime factors.

### Odd-only representation

Every even integer greater than `2` is composite, so the implementations omit
those values. The direct sieve reserves mask index `0` for `2` and maps the
remaining indices to odd integers:

| Mask index | 0 | 1 | 2 | 3 | 4 | 5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Represents | `2` | `3` | `5` | `7` | `9` | `11` |

For direct-mask indices `i >= 1`:

```text
value = 2 * i + 1
```

This reduces the mask to approximately half the number of entries required by
a representation that stores every integer.

### Vectorized composite marking

The Python baseline marks each composite through an explicit loop:

```python
for index in range(p * p // 2, len(mask), p):
    mask[index] = False
```

The `bytearray` baseline replaces the same positions with zero bytes. An
extended slice needs exactly one replacement byte per position, so this
version allocates a temporary block of zeros for each prime.

```python
start = p * p // 2
mask[start::p] = bytearray(len(range(start, len(mask), p)))
```

The direct NumPy sieve can assign one scalar to the entire slice:

```python
mask[p * p // 2 :: p] = False
```

The slice describes a strided region of the homogeneous buffer instead of
building a Python list of selected indices. A stride of `p` mask entries
corresponds to a difference of `2p` in the odd integer sequence. NumPy performs
the selected writes in native code without returning to a Python loop for each
element.

### Segmented marking

The direct sieve allocates one mask for the entire range. The segmented version
first uses the direct sieve to find base primes through `sqrt(limit)`, then
processes at most `8,388,608` odd candidates at a time by default. A NumPy
boolean occupies one byte, so a full default segment mask has an 8 MiB payload.

For a segment beginning at the odd value `low`, mask index `i` represents:

```text
value = low + 2 * i
```

For every odd base prime `p`, an initial multiple is calculated as:

```text
square         = p * p
first_multiple = low + ((-low) % p)
start          = max(square, first_multiple)
```

If `start` is even, adding `p` moves it to the next odd multiple. The resulting
odd `start` is the first value to mark if it falls within the segment.
Here `high` is the last odd candidate in that segment.

```python
if start <= high:
    start_index = (start - low) // 2
    mask[start_index::p] = False
```

The same buffer is filled with `True` and reused for the next segment. This
keeps the marking-mask payload bounded and can improve memory locality at large
limits. It does not bound the memory needed to return every prime.

Direct sieve diagram:

```mermaid
flowchart LR
    subgraph direct["Direct sieve"]
        direction LR

        D0["Inclusive limit"]
        D1["<b>Allocate odd-only mask</b><br/><small>one mask for all odd candidates</small>"]
        D2["<b>Mark composites</b><br/><small>start at p² for each discovered prime</small>"]
        D3["<b>Scan final mask</b><br/><small>count or locate surviving entries</small>"]
        D4["<b>Return result</b><br/><small>prime count or int64 prime array</small>"]

        D0 --> D1
        D1 --> D2
        D2 --> D3
        D3 --> D4
    end

    classDef shared fill:#44403c,stroke:#78716c,stroke-width:2px,color:#ffffff
    classDef directStep fill:#3730a3,stroke:#818cf8,stroke-width:2px,color:#ffffff

    class D0,D4 shared
    class D1,D2,D3 directStep

    style direct fill:transparent,stroke:#818cf8,stroke-width:2px
```

Segmented sieve diagram:

```mermaid
flowchart LR
    subgraph segmented["Segmented sieve"]
        direction LR

        S0["Inclusive limit"]
        S1["<b>Find base primes</b><br/><small>all primes up to √limit</small>"]
        S2["<b>Fill and mark segment</b><br/><small>reuse one buffer (8 MiB by default)</small>"]
        S3["<b>Process survivors</b><br/><small>count values or save one prime chunk</small>"]
        Q{"More<br/>segments?"}
        S4["<b>Return result</b><br/><small>sum counts or concatenate chunks</small>"]

        S0 --> S1
        S1 --> S2
        S2 --> S3
        S3 --> Q
        Q -->|No| S4
        Q -->|Yes| S2
    end

    classDef shared fill:#44403c,stroke:#78716c,stroke-width:2px,color:#ffffff
    classDef segmentedStep fill:#065f46,stroke:#34d399,stroke-width:2px,color:#ffffff

    class S0,S4 shared
    class S1,S2,S3,Q segmentedStep

    style segmented fill:transparent,stroke:#34d399,stroke-width:2px
```

### Result construction

`np.count_nonzero(mask)` counts primes without allocating their final values.
`np.flatnonzero(mask)` returns the surviving indices, which are converted in
place to `int64` prime values:

```text
direct:    prime = 2 * index + 1
segmented: prime = low + 2 * index
```

The direct sieve replaces its reserved first value with `2`. The segmented
sieve saves `2` as its first chunk. Once the chunk generator finishes, it
releases the last view of the marking buffer before `np.concatenate()`
allocates the output array.

## Complexity and memory

NumPy moves marking and scanning into native code without improving the
sieve's mathematical complexity. For very small inputs, its setup costs can
outweigh the work saved.

A Python list stores references to shared `True` and `False` objects. On a
64-bit CPython build, each list slot is normally an 8-byte pointer, while the
NumPy and `bytearray` masks store each flag in one byte. This explains the
approximately eightfold difference in mask storage. The temporary zeros used
for `bytearray` slicing add to its peak allocation.

Let `n` be the inclusive limit, `B` the number of odd candidates in one
segment, `S` the number of segments, and `π(n)` the number of primes no greater
than `n`.

- Direct sieve marking is `O(n log log n)` and its mask payload is about
  `n / 2` bytes.
- Segmented composite marking performs the same sieve writes. This particular
  implementation also scans the relevant base-prime list once per segment,
  adding up to roughly `O(S · π(sqrt(n)))` Python-level checks.
- The segmented marking buffer is `O(B)` and is reused. The direct sieve and
  base-prime list through `sqrt(n)` add setup memory.
- Returning every prime requires an `int64` output of `8 · π(n)` bytes in both
  NumPy implementations. Segmented `find` retains one array per nonempty
  segment before the final concatenation. Very small segments can make
  array metadata a significant part of peak memory.
- `count_primes()` avoids the final prime array, so segmentation has its clearest
  memory benefit for count-only workloads.

## Benchmark

The default comparison runs both NumPy implementations at 1, 10 and 100
million. The first two limits fit in a single segment. At 100 million the
segmented sieve fills the same buffer six times.

```bash
python benchmark.py
```

Options can appear between limits. To compare all four implementations or
try a smaller buffer, run

```bash
python benchmark.py 1000000 --algorithm all 10000000 --repeats 7
python benchmark.py 100000000 --operation count --segment-size 1048576 --repeats 7
```

`--segment-size` sets the number of odd candidates per segment and affects
only segmented NumPy. Compare the second command with and without this option
to try 1 MiB and 8 MiB on your machine. Smaller segments can fit better in
cache, but each segment requires another pass over the relevant base primes.

Algorithms:

- `python`: odd-only Python-list baseline with explicit loops
- `bytearray`: Python bytearray with slice assignment and native byte counting
- `direct`: direct NumPy sieve
- `segmented`: segmented NumPy sieve
- `numpy`: both NumPy implementations; this is the default
- `all`: every implementation

Operations:

- `find`: return every prime
- `count`: return only the count
- `both`: benchmark both; this is the default

### Measurement methodology

For each successful case, the benchmark executes the selected function exactly
`repeats` times (five by default). It reports the median execution time and the
interquartile range (IQR) in seconds. The IQR is the 75th percentile minus the
25th percentile, calculated with Python's inclusive quartile method. With
`--repeats 1`, the function runs once and the IQR column shows `n/a`.

The header records the repeat count. The benchmark flushes the header and
each result or error row to standard output so you can follow progress
through a pipe or in a redirected file while later cases run.

Timing begins immediately before the function call and stops when it returns.
Each execution includes mask allocation or reset and includes result creation
for `find` or the final boolean count for `count`. After the timer stops, the
benchmark checks the prime count, measures result size on the first run, and
discards the result.

For each numeric limit, the first successful case supplies the reference
count, including when the same limit appears again on the command line.
Within that first case, repeats are compared with its first run. A mismatch
reports both counts and the source of the reference, then the remaining
cases continue. The command exits with status `1` if any case fails.

An observed count is a consistency check. A disagreement alone cannot
identify which implementation is wrong. The tests compare the actual
prime values with an independent trial-division reference.

`Mask storage MiB` includes the list header and pointer slots for the Python
list. For `bytearray` and NumPy it counts only the mask buffer bytes.
`Result MiB` reports the NumPy array payload or an approximate Python
list-plus-integers size. These figures are not peak resident memory: allocator
state, object metadata, base-prime storage, and temporary arrays are not fully
represented.

Timings depend on the CPU, cache, RAM, NumPy build, operating-system load,
thermal state, and power settings. Differences of only a few percent should be
treated as inconclusive and rerun rather than interpreted as a stable winner.

### Benchmark results

The following commands produced the measurements below on the version in
commit `5ff91bd`, before the changes to skip empty slices and chunks.

```bash
python benchmark.py 1000000 10000000 100000000 --algorithm all --repeats 7
python benchmark.py 1000000000 --algorithm numpy --repeats 7
```

Test machine:

- AMD Ryzen 5 7500F
- 32 GiB RAM (2 x 16 GiB DDR5-6000)
- 64-bit Windows
- CPython 3.14.6
- NumPy 2.5.1

Each duration is the median of seven executions.

| Limit | Implementation | Find time | Count time | Mask storage | Find result |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1,000,000 | Python baseline | 0.0255176 s | 0.015036 s | 3.81 MiB | 2.70 MiB |
| 1,000,000 | Python bytearray | 0.0136164 s | 0.000728 s | 0.48 MiB | 2.70 MiB |
| 1,000,000 | NumPy direct | 0.0006264 s | 0.000311 s | 0.48 MiB | 0.60 MiB |
| 1,000,000 | NumPy segmented | 0.0006685 s | 0.0003215 s | 0.48 MiB | 0.60 MiB |
| 10,000,000 | Python baseline | 0.256461 s | 0.152914 s | 38.15 MiB | 23.41 MiB |
| 10,000,000 | Python bytearray | 0.130175 s | 0.0079453 s | 4.77 MiB | 23.41 MiB |
| 10,000,000 | NumPy direct | 0.0065939 s | 0.0042516 s | 4.77 MiB | 5.07 MiB |
| 10,000,000 | NumPy segmented | 0.0073772 s | 0.0042057 s | 4.77 MiB | 5.07 MiB |
| 100,000,000 | Python baseline | 2.65289 s | 1.65477 s | 381.47 MiB | 201.00 MiB |
| 100,000,000 | Python bytearray | 1.39791 s | 0.164373 s | 47.68 MiB | 201.00 MiB |
| 100,000,000 | NumPy direct | 0.148592 s | 0.117188 s | 47.68 MiB | 43.96 MiB |
| 100,000,000 | NumPy segmented | 0.0757712 s | 0.0422118 s | 8.00 MiB | 43.96 MiB |
| 1,000,000,000 | NumPy direct | 2.64526 s | 2.28048 s | 476.84 MiB | 387.94 MiB |
| 1,000,000,000 | NumPy segmented | 0.961238 s | 0.524514 s | 8.00 MiB | 387.94 MiB |

At 10 million, counting with a `bytearray` took about 8 ms, compared with
153 ms for the list baseline. Both still build the same Python list when
asked to return all primes. The list can reserve extra capacity as it grows,
which is included in the reported result size.

**The 8 MiB segment mask is not total RAM usage.** During segmented `find`,
the saved chunks and the final output coexist while `np.concatenate()` copies
the values. At one billion, those two sets of prime values alone occupy about
776 MiB, roughly twice the reported `Find result` payload. This is a payload
calculation, not a measurement of peak process memory. The `count` operation
avoids both the chunks and the final output array.

## Validation

The suite:

- compares all four implementations with an independent trial-division
  reference for every limit from `0` through `500` and at `131,101`
- forces small segments to exercise many segment boundaries
- checks buffer reuse at the default 8 MiB boundary and validates custom sizes
- verifies that segmented output skips empty chunks and releases the mask
  before concatenation
- checks that counting skips construction of the full prime array
- checks the known prime count at one million
- verifies output shape, dtype, and Python return types
- tests Python and NumPy integer validation
- verifies the default benchmark, CLI options, repeat counts, median and IQR
- checks repeated limits and confirms that each row reaches buffered output
  before the next case starts
- checks that inconsistent counts and memory errors produce a diagnostic and
  a non-zero exit status

GitHub Actions runs the suite on CPython 3.12, 3.13, and 3.14. The 3.12 job
tests the declared NumPy minimum, while the newer Python jobs install from
`requirements.txt`.

## Scope and limitations

- It is not suitable for generating cryptographic primes.
- The default segment size stays fixed for reproducibility. The fastest
  setting depends on the machine and workload.
- Very large valid limits can still exhaust memory, especially when returning
  all primes.

## Technical references

Official documentation for the platform features discussed above:

- [NumPy `ndarray` documentation](https://numpy.org/doc/stable/reference/arrays.ndarray.html)
- [NumPy indexing documentation](https://numpy.org/doc/stable/user/basics.indexing.html)
- [Python `perf_counter()` documentation](https://docs.python.org/3/library/time.html#time.perf_counter)

## License

Licensed under the [MIT License](LICENSE).
