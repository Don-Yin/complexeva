"""Baseline-centred fuzzy entropy with an exponential membership function."""

import math

import numpy
from numba import get_num_threads, njit, prange
from numpy.typing import ArrayLike, NDArray

from ._validation import (
    MAX_SAFE_AMPLITUDE,
    MIN_SAFE_AMPLITUDE,
    as_signals,
    check_finite_real,
    check_positive_int,
    default_radii,
    default_radius,
    float64_rows,
    unit_stride_rows,
)

_PARALLEL_MIN_TEMPLATES = 4096  # Amortize the parallel scheduler on a single long signal.
_BATCH_COORDINATE_BUDGET = 60  # Bound concurrent template storage to 60 * N float64 values (12 default-order workers).
_LN2 = math.log(2.0)


@njit(cache=True)
def _templates(x, order):
    """Mean-centred templates of length m and m + 1."""
    count = len(x) - order
    short = numpy.empty((count, order))
    long = numpy.empty((count, order + 1))
    for i in range(count):
        # Anchor at x[i] so summing large finite samples (~1e308) cannot overflow to inf.
        anchor = x[i]
        delta_sum = 0.0
        for k in range(1, order):
            delta_sum += x[i + k] - anchor
        next_delta = (delta_sum + (x[i + order] - anchor)) / (order + 1)
        mean_delta = delta_sum / order
        for k in range(order):
            shifted = x[i + k] - anchor
            short[i, k] = shifted - mean_delta
            long[i, k] = shifted - next_delta
        long[i, order] = (x[i + order] - anchor) - next_delta
    return short, long


@njit(cache=True)
def _prepare_templates(x, order, r, exponent):
    """Build templates, rescaling extreme amplitudes and factoring scale/r via frexp to avoid log cancellation."""
    largest = 0.0
    for i in range(len(x)):
        largest = max(largest, abs(x[i]))
    if largest > MAX_SAFE_AMPLITUDE or (0.0 < largest < MIN_SAFE_AMPLITUDE):
        scale = largest
        scaled = numpy.empty(len(x), dtype=numpy.float64)
        for i in range(len(x)):
            scaled[i] = x[i] / scale
        short, long = _templates(scaled, order)
    else:
        scale = 1.0
        short, long = _templates(x, order)
    if scale == 1.0 and r >= 1e-300 and (exponent == 2.0 or exponent == 1.0):
        return short, long, True, 0.0, 0.0, 0, 0.0, 0, 0.0
    ms, es = math.frexp(scale)
    mr, er = math.frexp(r)
    log_mr = math.log(mr)
    log_r = numpy.log(r)
    inv_r_eff = -1.0
    if exponent == 1.0:
        e_eff = es - er
        if -1000 <= e_eff <= 1000:
            inv_r_eff = math.ldexp(ms / mr, e_eff)
    elif exponent == 2.0:
        e_eff = 2 * es - er
        if -1000 <= e_eff <= 1000:
            inv_r_eff = math.ldexp((ms * ms) / mr, e_eff)
    else:
        e_diff = exponent * es - er
        if -1000.0 <= e_diff <= 1000.0:
            e_int = math.floor(e_diff + 0.5)
            e_frac = e_diff - e_int
            cand = math.ldexp(math.exp(exponent * math.log(ms) - log_mr + e_frac * _LN2), e_int)
            if numpy.isfinite(cand) and cand >= 1e-300:
                inv_r_eff = cand
    return short, long, False, inv_r_eff, ms, es, log_mr, er, log_r


@njit(cache=True, inline="always")
def _membership_safe(distance, exponent, inv_r_eff, ms, es, log_mr, er, log_r):
    """Fuzzy membership exp(-(distance * scale)**n / r), overflow-, underflow-, and cancellation-safe."""
    if distance == 0.0:
        return 1.0
    if inv_r_eff > 0.0:
        if exponent == 2.0:
            power = distance * distance
        elif exponent == 1.0:
            power = distance
        else:
            power = distance**exponent
        if numpy.isfinite(power) and power > 0.0:
            return numpy.exp(-power * inv_r_eff)
    md, ed = math.frexp(distance)
    m_prod = md * ms
    e_tot = ed + es
    if m_prod < 0.5:
        m_prod *= 2.0
        e_tot -= 1
    if exponent <= 1e6:
        e_net = exponent * e_tot - er
        arg = (exponent * math.log(m_prod) - log_mr) + e_net * _LN2
    else:
        log_d = 0.0 if (m_prod == 0.5 and e_tot == 1) else (math.log(m_prod) + e_tot * _LN2)
        arg = exponent * log_d - log_r
    return 0.0 if arg > 7.0 else numpy.exp(-numpy.exp(arg))


@njit(cache=True, inline="always")
def _pair_distances(short, long, i, j, order):
    """Chebyshev distances between templates i and j at lengths order and order + 1."""
    dm, dm1 = 0.0, 0.0
    for k in range(order):
        dm = max(dm, abs(short[i, k] - short[j, k]))
        dm1 = max(dm1, abs(long[i, k] - long[j, k]))
    dm1 = max(dm1, abs(long[i, order] - long[j, order]))
    return dm, dm1


@njit(cache=True)
def _anchor_sums(short, long, i, r, exponent):
    """Branch-free membership sums for normal scales and exponents 1 or 2."""
    b, a = 0.0, 0.0
    order = short.shape[1]
    if exponent == 2.0:
        for j in range(i + 1, len(short)):
            dm, dm1 = _pair_distances(short, long, i, j, order)
            b += numpy.exp(-(dm * dm) / r)
            a += numpy.exp(-(dm1 * dm1) / r)
    else:
        for j in range(i + 1, len(short)):
            dm, dm1 = _pair_distances(short, long, i, j, order)
            b += numpy.exp(-dm / r)
            a += numpy.exp(-dm1 / r)
    return b, a


@njit(cache=True)
def _anchor_sums_safe(short, long, i, exponent, inv_r_eff, ms, es, log_mr, er, log_r):
    """Overflow- and underflow-safe membership sums of one template against all later ones."""
    b, a = 0.0, 0.0
    order = short.shape[1]
    for j in range(i + 1, len(short)):
        dm, dm1 = _pair_distances(short, long, i, j, order)
        b += _membership_safe(dm, exponent, inv_r_eff, ms, es, log_mr, er, log_r)
        a += _membership_safe(dm1, exponent, inv_r_eff, ms, es, log_mr, er, log_r)
    return b, a


@njit(cache=True, inline="always")
def _finish(b, a):
    """FuzzyEn from the two membership sums."""
    if b == 0.0:
        return numpy.nan
    if a == 0.0:
        return numpy.inf
    return -numpy.log(a / b)


@njit(cache=True)
def _entropy_serial(x, order, r, exponent):
    """FuzzyEn of one signal, serially."""
    if r == 0.0:
        return numpy.nan
    short, long, fast, inv_r_eff, ms, es, log_mr, er, log_r = _prepare_templates(x, order, r, exponent)
    b, a = 0.0, 0.0
    if fast:
        for i in range(len(short) - 1):
            bi, ai = _anchor_sums(short, long, i, r, exponent)
            b += bi
            a += ai
    else:
        for i in range(len(short) - 1):
            bi, ai = _anchor_sums_safe(short, long, i, exponent, inv_r_eff, ms, es, log_mr, er, log_r)
            b += bi
            a += ai
    return _finish(b, a)


@njit(cache=True, parallel=True)
def _entropy_parallel(x, order, r, exponent):
    """FuzzyEn of one signal in parallel, summed in fixed order."""
    if r == 0.0:
        return numpy.nan
    short, long, fast, inv_r_eff, ms, es, log_mr, er, log_r = _prepare_templates(x, order, r, exponent)
    sums = numpy.empty((len(short) - 1, 2))
    # Pair long and short triangle rows so each scheduled iteration does equal work.
    if fast:
        for i in prange((len(sums) + 1) // 2):
            sums[i, 0], sums[i, 1] = _anchor_sums(short, long, i, r, exponent)
            j = len(sums) - 1 - i
            if j != i:
                sums[j, 0], sums[j, 1] = _anchor_sums(short, long, j, r, exponent)
    else:
        for i in prange((len(sums) + 1) // 2):
            sums[i, 0], sums[i, 1] = _anchor_sums_safe(short, long, i, exponent, inv_r_eff, ms, es, log_mr, er, log_r)
            j = len(sums) - 1 - i
            if j != i:
                sums[j, 0], sums[j, 1] = _anchor_sums_safe(short, long, j, exponent, inv_r_eff, ms, es, log_mr, er, log_r)
    b, a = 0.0, 0.0
    for i in range(len(sums)):
        b += sums[i, 0]
        a += sums[i, 1]
    return _finish(b, a)


@njit(cache=True, parallel=True)
def _entropy_rows(values, direct, order, radii, exponent, chunks):
    """FuzzyEn for every batch row."""
    n = values.shape[-1]
    out = numpy.empty(len(radii))
    buffers = numpy.empty((chunks if direct is None else 0, n))
    for chunk in prange(chunks):
        for i in range(len(radii) * chunk // chunks, len(radii) * (chunk + 1) // chunks):
            if direct is None:
                row = buffers[chunk]
                for j in range(n):
                    row[j] = values.flat[i * n + j]
            else:
                row = direct[i]
            out[i] = _entropy_serial(row, order, radii[i], exponent)
    return out


def fuzzy_entropy(
    x: ArrayLike,
    order: int | numpy.integer = 2,
    r: float | numpy.floating | numpy.integer | None = None,
    n: float | numpy.floating | numpy.integer = 2,
) -> float | NDArray[numpy.float64]:
    """Fuzzy entropy with exponential membership exp(-distance**n / r), in nats.

    Args:
        x: Finite, real-valued samples with time on the last axis. Each signal requires at
            least order + 2 samples. Non-contiguous batches are converted one row at a time.
        order: Template length before extension by one sample, a positive integer. Defaults to 2.
        r: Nonnegative exponential divisor, not a distance threshold raised to n. None uses
            0.2 * std(row, ddof=0) independently for each signal. Zero gives NaN.
        n: Positive finite exponent of the Chebyshev distance. Defaults to 2.

    Returns:
        -log(A / B), where A and B are sums of memberships for baseline-centred templates of
        lengths order + 1 and order, respectively. Returns NaN when B is zero (including the
        default zero divisor of a constant signal), or infinity when only A is zero. A constant
        signal with positive r has entropy 0. A float for 1D input; a float64 array of shape
        x.shape[:-1] for a batch, bitwise equal to calling the function on every row separately.

    Raises:
        ValueError: If x has no time axis, is not finite and real, is too short, order is not a
            positive integer, r is negative or non-finite, or n is not positive and finite.
            Invalid samples are reported with their full index.

    Note:
        Each template has its own mean subtracted before measuring Chebyshev distance.
        Self-matches are excluded and both lengths use the same len(x) - order extendible
        templates. The membership divisor is r, not r**n. This is the Chen et al. (2007),
        IEEE TNSRE 15:266-272 definition (doi:10.1109/TNSRE.2007.897025), matching
        EntropyHub.FuzzEn(..., m=order, tau=1, r=(r, n))[0][-1]. pyentrp uses
        exp(-(distance / tolerance)**n), so pass tolerance=r**(1/n) to match.
        EntropyHub defaults to r=0.2 regardless of signal scale. neurokit2 0.2.13 always uses
        exponent 1 (its public n keyword is not forwarded), so it agrees only with n=1;
        pass tolerance=r to override its default sample-SD scaling. The paper does not
        prescribe a universal default width; its EMG example uses 0.3 * SD (section III.B).
        Computation is exact pair enumeration, O(N**2 * order) time and O(N * order) heap
        per active worker. Long single signals parallelize anchor rows. Batches parallelize
        signals when enough rows are available, otherwise reuse the anchor-parallel kernel
        for long rows. All schedules use deterministic reductions and no fastmath.
        NUMBA_NUM_THREADS bounds
        the worker count. Batch template and conversion buffers share a 60-coordinate
        budget (12 default-order workers for direct float64 rows, and at least one worker
        for arbitrary order). No membership cutoff or sampled pairs are used.
    """
    values = as_signals(x)
    order = check_positive_int(order, "order")
    exponent = check_finite_real(n, "n", allow_zero=False)
    length = values.shape[-1]
    if length < order + 2:
        raise ValueError(f"x needs at least order + 2 = {order + 2} samples, got {length}")
    if r is not None:
        r = check_finite_real(r, "r", allow_zero=True)
    if values.ndim == 1:
        if r is None:
            r = check_finite_real(default_radius(values, 0.2), "r", allow_zero=True)
        kernel = _entropy_parallel if length - order >= _PARALLEL_MIN_TEMPLATES else _entropy_serial
        return float(kernel(values, order, r, exponent))
    rows = values.size // length
    if r is None:
        radii = default_radii(values, 0.2)
        invalid = radii[~numpy.isfinite(radii)]
        if invalid.size:
            check_finite_real(float(invalid[0]), "r", allow_zero=True)
    else:
        radii = numpy.full(rows, r, dtype=numpy.float64)
    direct = unit_stride_rows(values)
    coordinates = 2 * order + 1 + (direct is None)
    capacity = min(get_num_threads(), max(1, _BATCH_COORDINATE_BUDGET // coordinates))
    if rows < capacity and length - order >= _PARALLEL_MIN_TEMPLATES:
        out = numpy.empty(rows)
        for i, row in enumerate(float64_rows(values)):
            out[i] = _entropy_parallel(row, order, radii[i], exponent)
    else:
        out = _entropy_rows(values, direct, order, radii, exponent, min(rows, capacity))
    return out.reshape(values.shape[:-1])
