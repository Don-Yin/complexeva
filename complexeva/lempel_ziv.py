import numpy
from numba import get_num_threads, njit, prange
from numpy.typing import ArrayLike, NDArray

from ._hilbert import hilbert_envelope
from ._validation import as_signals, float64_row_chunks, unit_stride_rows

_DIRECT_COUNT_LIMIT = 512
_WIDE_PREFIX_LIMIT = 8192
_MEDIAN_SCRATCH_BYTES = 16 * 1024 * 1024


@njit(cache=True, inline="always")
def _word_at(words, position):
    """Read 64 little-endian symbols at any bit offset, with zero padding."""
    word, shift = position >> 6, position & 63
    if shift == 0:
        return words[word]
    return (words[word] >> shift) | (words[word + 1] << (64 - shift))


@njit(cache=True, inline="always")
def _match_length(words, left, right, limit):
    """Compare 64 symbols at a time, including self-overlapping occurrences."""
    length = 0
    while length < limit:
        difference = _word_at(words, left + length) ^ _word_at(words, right + length)
        if difference:
            for shift in (32, 16, 8, 4, 2, 1):
                if difference & ((numpy.uint64(1) << shift) - numpy.uint64(1)) == 0:
                    length += shift
                    difference >>= shift
            return min(length, limit)
        length += 64
    return limit


@njit(cache=True)
def _count_packed(words, n):
    """Count LZ76 phrases in packed bits.

    A compact occurrence index replaces the 32N-byte suffix automaton. Comparisons
    skip whole words and reject candidates at the current best match length, but
    occurrence-chain search has a quadratic worst case, unlike an automaton.
    """
    if n < 2:
        return 1
    if n >= 2**30:
        raise ValueError("binary sequence too long for int32 occurrence positions")
    count, start = 1, 1
    if n < _DIRECT_COUNT_LIMIT:
        while start < n:
            longest = 0
            for source in range(start):
                longest = max(longest, _match_length(words, source, start, n - start))
                if longest == n - start:
                    return count + 1
            start += longest + 1
            count += 1
        return count
    # Distances, not state ids, fit uint16. 65535 is an escape: scan from that
    # distance to the next occurrence, preserving arbitrarily long gaps.
    prefix_bits = 12 if n >= _WIDE_PREFIX_LIMIT else 8
    alphabet = 1 << prefix_bits
    mask = numpy.uint64(alphabet - 1)
    following = numpy.zeros(n, dtype=numpy.uint16)
    first = numpy.full(2 * alphabet, n, dtype=numpy.int32)
    for position in range(n - 1, -1, -1):
        key = int(_word_at(words, position) & mask)
        target = first[alphabet + key]
        if target < n:
            following[position] = min(target - position, 65535)
        first[alphabet + key] = position
    # The same table indexes every shorter prefix without scanning earlier symbols.
    for width in range(prefix_bits - 1, 0, -1):
        for key in range(1 << width):
            first[(1 << width) + key] = min(first[(2 << width) + key], first[(3 << width) + key])
    while start < n:
        remaining = n - start
        key = int(_word_at(words, start) & mask)
        longest = 0
        source = first[alphabet + key]
        if remaining >= prefix_bits and source < start:
            while source < start:
                offset = max(0, longest - 63)
                difference = _word_at(words, source + offset) ^ _word_at(words, start + offset)
                if longest < 63:
                    difference &= (numpy.uint64(1) << (longest + 1)) - numpy.uint64(1)
                if difference == 0:
                    longest = max(longest, _match_length(words, source, start, remaining))
                    if longest == remaining:
                        return count + 1
                distance = int(following[source])
                if distance == 0:
                    break
                source += distance
                if distance == 65535:
                    while source < start and int(_word_at(words, source) & mask) != key:
                        source += 1
        else:
            for width in range(min(prefix_bits - 1, remaining), 0, -1):
                if first[(1 << width) + (key & ((1 << width) - 1))] < start:
                    longest = width
                    break
            if longest == remaining:
                return count + 1
        start += longest + 1
        count += 1
    return count


@njit(cache=True)
def _count_components(binary_array: NDArray[numpy.bool_]) -> int:
    """Count LZ components of a Boolean array."""
    n = len(binary_array)
    words = numpy.zeros((n + 63) // 64 + 1, dtype=numpy.uint64)
    for position in range(n):
        if binary_array[position]:
            words[position >> 6] |= numpy.uint64(1) << (position & 63)
    return _count_packed(words, n)


def _safe_mean(row: NDArray[numpy.float64]) -> float:
    """Mean of row without overflowing on large finite amplitudes (~1e308)."""
    with numpy.errstate(over="ignore", invalid="ignore"):
        value = float(numpy.mean(row))
    if numpy.isfinite(value):
        return value
    scale = float(numpy.max(numpy.abs(row)))
    return float(numpy.mean(row / scale) * scale)


def _batch_means(values: NDArray, out: NDArray[numpy.float64]) -> None:
    """Vectorized chunked row means, bitwise equal to 1D _safe_mean."""
    for start, stop, block in float64_row_chunks(values):
        with numpy.errstate(over="ignore", invalid="ignore"):
            means = numpy.mean(block, axis=-1)
        bad = ~numpy.isfinite(means)
        if bad.any():
            for idx in numpy.flatnonzero(bad):
                means[idx] = _safe_mean(block[idx])
        out[start:stop] = means


def _safe_median(row: NDArray[numpy.float64]) -> float:
    """Median of row without overflowing on large finite amplitudes (~1e308)."""
    with numpy.errstate(over="ignore"):
        value = float(numpy.median(row))
    if numpy.isfinite(value):
        return value
    return float(_row_median(row, 0, row.size))


def _binarize(vector: NDArray[numpy.float64], method: str) -> NDArray[numpy.bool_]:
    """Convert numeric samples to binary symbols for Lempel-Ziv counting.

    Args:
        vector: One-dimensional, finite float64 samples.
        method: "median" or "mean" marks samples strictly above the threshold; "diff" marks
            strictly increasing adjacent samples. Median thresholding follows doi:10.1101/2021.09.23.461002.

    Returns:
        Boolean array of symbols. Its length is len(x), or max(len(x) - 1, 0)
        for "diff". An empty signal produces an empty array.

    Raises:
        ValueError: If method is unknown.
    """
    if vector.size == 0 and method in ("diff", "mean", "median"):
        return numpy.empty(0, dtype=numpy.bool_)
    if method == "diff":
        bits = vector[1:] > vector[:-1]
    elif method == "mean":
        bits = vector > _safe_mean(vector)
    elif method == "median":
        bits = vector > _safe_median(vector)
    else:
        raise ValueError(f"method must be 'mean', 'median', or 'diff', got {method!r}")
    return bits


@njit(cache=True)
def _lz_chunk(values, thresholds, method, begin, end):
    """LZ counts for rows begin to end, written over thresholds."""
    n = values.shape[-1]
    counts = thresholds.view(numpy.int64)
    size = max(0, n - 1) if method == 2 else n
    for row in range(begin, end):
        words = numpy.zeros((size + 63) // 64 + 1, dtype=numpy.uint64)
        threshold = thresholds[row]
        for j in range(size):
            value = numpy.float64(values.flat[row * n + j])
            bit = (numpy.float64(values.flat[row * n + j + 1]) > value) if method == 2 else value > threshold
            if bit:
                words[j >> 6] |= numpy.uint64(1) << (j & 63)
        counts[row] = _count_packed(words, size)


@njit(cache=True, parallel=True)
def _lz_rows(values, thresholds, method, chunks):
    """LZ counts for all rows, chunks in parallel."""
    rows = len(thresholds)
    for chunk in prange(chunks):
        _lz_chunk(values, thresholds, method, rows * chunk // chunks, rows * (chunk + 1) // chunks)


@njit(cache=True)
def _select_median(row, n):
    """Exact overflow-safe median of a mutable 1D float64 buffer, bitwise identical to numpy.median."""
    low, high, middle = 0, n - 1, n // 2
    while low < high:
        pivot = row[(low + high) // 2]
        left, right = low, high
        while left <= right:
            while row[left] < pivot:
                left += 1
            while row[right] > pivot:
                right -= 1
            if left <= right:
                row[left], row[right] = row[right], row[left]
                left += 1
                right -= 1
        if middle <= right:
            high = right
        elif middle >= left:
            low = left
        else:
            break
    upper = row[middle]
    if n & 1:
        return upper
    lower = row[0]
    for j in range(1, middle):
        lower = max(lower, row[j])
    # Exact IEEE-754 midpoint: matches (lower + upper) / 2 whenever finite, and never overflows on +/-1e308.
    total = lower + upper
    if numpy.isfinite(total):
        return total * 0.5
    return lower * 0.5 + upper * 0.5


@njit(cache=True)
def _row_median(values, offset, n):
    """Exact median of one row."""
    row = numpy.empty(n, dtype=numpy.float64)
    for j in range(n):
        row[j] = values.flat[offset + j]
    return _select_median(row, n)


@njit(cache=True)
def _median_thresholds_chunk(values, direct, out, buf, begin, end):
    """Exact medians for rows begin to end into out, reusing buf."""
    n = values.shape[-1]
    for row in range(begin, end):
        if direct is None:
            offset = row * n
            for j in range(n):
                buf[j] = values.flat[offset + j]
        else:
            src = direct[row]
            for j in range(n):
                buf[j] = src[j]
        out[row] = _select_median(buf, n)


@njit(cache=True)
def _median_thresholds_serial(values, direct, out):
    """Each row's exact median into out, reusing one scratch buffer."""
    buf = numpy.empty(values.shape[-1], dtype=numpy.float64)
    _median_thresholds_chunk(values, direct, out, buf, 0, len(out))


@njit(cache=True, parallel=True)
def _median_thresholds_parallel(values, direct, out, chunks):
    """Each row's exact median into out, chunks in parallel with one scratch buffer per worker."""
    rows = len(out)
    buffers = numpy.empty((chunks, values.shape[-1]), dtype=numpy.float64)
    for chunk in prange(chunks):
        _median_thresholds_chunk(values, direct, out, buffers[chunk], rows * chunk // chunks, rows * (chunk + 1) // chunks)


def _median_thresholds(values: NDArray, out: NDArray[numpy.float64]) -> None:
    """Each row's exact median, into out."""
    rows = len(out)
    n = values.shape[-1]
    if rows == 0 or n == 0:
        return
    direct = unit_stride_rows(values)
    chunks = min(rows, get_num_threads(), max(1, _MEDIAN_SCRATCH_BYTES // (8 * n))) if rows > 1 and rows * n >= 4096 else 1
    if chunks > 1:
        _median_thresholds_parallel(values, direct, out, chunks)
    else:
        _median_thresholds_serial(values, direct, out)


def _batch_lz(values: NDArray, method: str, normalize: bool) -> NDArray[numpy.int64] | NDArray[numpy.float64]:
    """Lempel-Ziv count for every row of a batch."""
    if method not in ("median", "mean", "diff"):
        raise ValueError(f"method must be 'mean', 'median', or 'diff', got {method!r}")
    n = values.shape[-1]
    rows = int(numpy.prod(values.shape[:-1], dtype=numpy.intp))
    thresholds = numpy.empty(rows, dtype=numpy.float64)
    if method == "median" and n:
        _median_thresholds(values, thresholds)
    elif method == "mean" and n:
        _batch_means(values, thresholds)
    else:
        thresholds.fill(0)
    # Links, packed symbols, prefix table, and small array headers fit within one
    # median's 8N-byte scratch budget; a one-chunk batch avoids the thread team.
    workspace = 2 * n + (n + 7) // 8 + (32768 if n >= _WIDE_PREFIX_LIMIT else 2048) + 256
    chunks = min(rows, get_num_threads(), max(1, 8 * n // workspace))
    code = ("median", "mean", "diff").index(method)
    if chunks > 1:
        _lz_rows(values, thresholds, code, chunks)
    else:
        _lz_chunk(values, thresholds, code, 0, rows)
    counts = thresholds.view(numpy.int64)
    if method == "diff":
        n = max(n - 1, 0)
    if normalize:
        counts = counts * numpy.log2(n) / n if n > 1 else numpy.zeros(rows)
    return counts.reshape(values.shape[:-1])


def lempel_ziv(
    x: ArrayLike | str, method: str = "median", normalize: bool = False
) -> int | float | NDArray[numpy.int64] | NDArray[numpy.float64]:
    """Compute Kaspar-Schuster Lempel-Ziv complexity along the last axis.

    Args:
        x: A binary string containing only "0" and "1", used without binarization, or
            finite, real-valued samples with time on the last axis, converted to float64 per row.
            A numeric batch has shape (..., time); NUMBA_NUM_THREADS limits parallel workers,
            additionally bounded by a one-row scratch budget. Small batches run serially.
            Strings and lempel_ziv_hilbert remain one-dimensional.
        method: Numeric binarization rule: "median" (default) or "mean" marks samples strictly above
            that row's threshold, and "diff" marks strictly increasing adjacent samples. Ignored
            for binary-string input, which is already encoded.
        normalize: False returns the integer count c. True returns c * log2(n) / n, where n is the
            binary sequence length (one fewer numeric sample for "diff"). Defaults to False.

    Returns:
        Raw integer component count, or a normalized float that is approximately 1 for a long
        random binary sequence and need not be bounded by 1. For n <= 1, normalized complexity
        is 0.0; the raw count of an empty or single-symbol sequence is 1. Returns a Python scalar
        for one signal or an int64 (raw) / float64 (normalized) array of shape x.shape[:-1]
        for a numeric batch, bitwise equal to separate 1D calls. A constant row follows the 1D rule.

    Raises:
        ValueError: If a string contains nonbinary characters, numeric input is scalar, not finite
            and real, or the numeric binarization method is unknown. Non-finite errors identify
            the full index within a batch.
    """
    if isinstance(x, str):
        if any(c not in "01" for c in x):
            raise ValueError(f"x must be a binary string containing only '0' and '1', got {x!r}")
        binary_array = numpy.array([c == "1" for c in x], dtype=numpy.bool_)
    else:
        values = as_signals(x, "x")
        if values.ndim > 1:
            return _batch_lz(values, method, normalize)
        binary_array = _binarize(values, method)
    complexity = int(_count_components(binary_array))
    if not normalize:
        return complexity
    n = len(binary_array)
    return float(complexity * numpy.log2(n) / n) if n > 1 else 0.0


def lempel_ziv_hilbert(x: ArrayLike, method: str = "median", normalize: bool = False) -> int | float:
    """Compute Lempel-Ziv complexity on the Hilbert envelope of a signal.

    Args:
        x: Nonempty, one-dimensional, finite, real-valued samples, converted to float64
            before taking the Hilbert transform. Binary strings are not accepted by this variant.
        method: Envelope binarization rule: "median" (default), "mean", or "diff" for rising steps.
            Threshold comparisons are strict, as in lempel_ziv.
        normalize: False returns the raw integer count. True returns c * log2(n) / n using the
            binarized envelope length n, or 0.0 for n <= 1. Defaults to False.

    Returns:
        Integer count or normalized float for abs(hilbert(x)), the instantaneous
        amplitude. Normalized values near 1 indicate random binary structure, not a strict bound.

    Raises:
        ValueError: If x is empty or not a finite, real, one-dimensional signal, or the
            binarization method is unknown.
    """
    result = lempel_ziv(hilbert_envelope(x, "x", allow_unit_scale=True), method=method, normalize=normalize)
    return float(result) if normalize else int(result)
