"""Fourier surrogates and empirical tests for real, time-last signals."""

from collections.abc import Callable
from typing import Literal, NamedTuple

import numpy
from numba import get_num_threads, njit, prange
from numpy.typing import ArrayLike, NDArray

from ._validation import MAX_SAFE_AMPLITUDE, MIN_SAFE_AMPLITUDE, as_signals, check_positive_int, float64_rows

_RADIX_MIN_SAMPLES = 512
_RADIX_SCRATCH_BYTES = 16 * 1024 * 1024

__all__ = ["SurrogateTestResult", "iaaft_surrogates", "phase_randomized_surrogates", "surrogate_test"]

Seed = int | numpy.integer | numpy.random.Generator | None
Method = Literal["phase", "iaaft"]
Match = Literal["amplitudes", "spectrum"]
Alternative = Literal["two-sided", "less", "greater"]
Measure = Callable[[NDArray[numpy.float64]], ArrayLike]
Score = float | NDArray[numpy.float64]


class SurrogateTestResult(NamedTuple):
    """Observed score, mean surrogate score, their difference, and empirical p-value."""

    observed: Score
    surrogate_mean: Score
    delta: Score
    pvalue: Score


def _check_input(x: ArrayLike, n: int | numpy.integer) -> tuple[NDArray, int]:
    """Validate real time-last signals and the number of surrogates per signal."""
    values = as_signals(x)
    if values.shape[-1] < 2:
        raise ValueError(f"x needs at least 2 samples, got {values.shape[-1]}")
    return values, check_positive_int(n, "n")


def _check_match(match: str) -> Match:
    """Validate the final IAAFT projection choice."""
    if match not in ("amplitudes", "spectrum"):
        raise ValueError(f"match must be 'amplitudes' or 'spectrum', got {match!r}")
    return match


def _fft_scale(row: NDArray[numpy.float64]) -> float:
    """Scale extreme amplitudes into a safe range for the Fourier transforms."""
    largest = float(numpy.max(numpy.abs(row)))
    return largest if 0 < largest < MIN_SAFE_AMPLITUDE or largest > MAX_SAFE_AMPLITUDE else 1.0


def _restore_scale(copies: NDArray[numpy.float64], scale: float, label: str) -> NDArray[numpy.float64]:
    """Restore original amplitude units after scaled FFT arithmetic, failing cleanly on overflow."""
    if scale != 1:
        with numpy.errstate(over="ignore"):
            copies *= scale
        if not numpy.isfinite(copies).all():
            raise ValueError(f"{label} exceeds the float64 range in the units of x (maximum amplitude {scale!r})")
    return copies


def _phase_copies(
    row: NDArray[numpy.float64],
    n: int,
    rng: numpy.random.Generator,
    scale: float,
    rotation: NDArray[numpy.complex128] | None = None,
) -> NDArray[numpy.float64]:
    """Rotate interior Fourier bins, leaving real endpoints fixed."""
    spectrum = numpy.fft.rfft(row if scale == 1 else row / scale)
    shuffled = numpy.broadcast_to(spectrum, (n, spectrum.size)).copy()
    stop = 1 + (row.size - 1) // 2
    if rotation is None:
        angles = rng.uniform(-numpy.pi, numpy.pi, (n, stop - 1))
        shuffled[:, 1:stop] *= numpy.exp(1j * angles)
    else:
        shuffled[:, 1:stop] *= rotation
    copies = numpy.fft.irfft(shuffled, n=row.size)
    return _restore_scale(copies, scale, "phase surrogate")


@njit(cache=True)
def _scale_phases_inplace(current: NDArray[numpy.complex128], target: NDArray[numpy.float64], dc: complex) -> None:
    """Replace Fourier magnitudes in-place while keeping unit phases without trig or subnormal overflow."""
    n_rows, n_bins = current.shape
    for i in range(n_rows):
        current[i, 0] = dc
        for j in range(1, n_bins):
            re = current[i, j].real
            im = current[i, j].imag
            norm2 = re * re + im * im
            if 1e-290 < norm2 < 1e290:
                inv_norm = target[j] / numpy.sqrt(norm2)
                current[i, j] = complex(re * inv_norm, im * inv_norm)
            else:
                a_re = abs(re)
                a_im = abs(im)
                largest = max(a_re, a_im)
                if largest == 0.0:
                    current[i, j] = complex(target[j], 0.0)
                else:
                    sr = re / largest
                    si = im / largest
                    inv_norm = target[j] / numpy.hypot(sr, si)
                    current[i, j] = complex(sr * inv_norm, si * inv_norm)


@njit(cache=True, inline="always")
def _prefix_sum_2048(counts):
    """Convert 2048 bucket histograms into exclusive prefix offsets in place."""
    total = 0
    for b in range(2048):
        c = counts[b]
        counts[b] = total
        total += c


@njit(cache=True)
def _radix_argsort_row(vals_f64, vals_u64, keys, idx_a, idx_b, counts, out):
    """Exact stable O(n) LSB radix argsort for finite float64 values, matching argsort(kind='stable')."""
    n = vals_f64.size
    mask = numpy.uint64(0x7FF)
    for b in range(2048):
        counts[b] = 0
    for i in range(n):
        if vals_f64[i] == 0.0:
            k = numpy.uint64(0x8000000000000000)
        else:
            u = vals_u64[i]
            k = ~u if (u >> numpy.uint64(63)) else (u ^ numpy.uint64(0x8000000000000000))
        keys[i] = k
        counts[k & mask] += 1
    _prefix_sum_2048(counts)
    for i in range(n):
        bucket = keys[i] & mask
        pos = counts[bucket]
        idx_a[pos] = i
        counts[bucket] = pos + 1
    src = idx_a
    dst = idx_b
    for shift in (numpy.uint64(11), numpy.uint64(22), numpy.uint64(33), numpy.uint64(44), numpy.uint64(55)):
        for b in range(2048):
            counts[b] = 0
        for i in range(n):
            counts[(keys[src[i]] >> shift) & mask] += 1
        skip = False
        for b in range(2048):
            if counts[b] == n:
                skip = True
                break
        if skip:
            continue
        _prefix_sum_2048(counts)
        for i in range(n):
            idx = src[i]
            bucket = (keys[idx] >> shift) & mask
            pos = counts[bucket]
            dst[pos] = idx
            counts[bucket] = pos + 1
        src, dst = dst, src
    for i in range(n):
        out[i] = src[i]


@njit(cache=True)
def _radix_argsort_chunk(spectral, u64, out, keys, idx_a, idx_b, counts, begin, end):
    """Stable radix argsort for rows begin to end, reusing one scratch workspace."""
    for k in range(begin, end):
        _radix_argsort_row(spectral[k], u64[k], keys, idx_a, idx_b, counts, out[k])


@njit(cache=True)
def _radix_argsort_serial(spectral, out):
    """Stable radix argsort across rows, reusing one scratch workspace."""
    n_rows, n = spectral.shape
    u64 = spectral.view(numpy.uint64)
    keys = numpy.empty(n, dtype=numpy.uint64)
    idx_a = numpy.empty(n, dtype=numpy.intp)
    idx_b = numpy.empty(n, dtype=numpy.intp)
    counts = numpy.empty(2048, dtype=numpy.intp)
    _radix_argsort_chunk(spectral, u64, out, keys, idx_a, idx_b, counts, 0, n_rows)


@njit(cache=True, parallel=True)
def _radix_argsort_parallel(spectral, out, chunks):
    """Stable radix argsort across rows in parallel, with one workspace per chunk."""
    n_rows, n = spectral.shape
    u64 = spectral.view(numpy.uint64)
    keys_buf = numpy.empty((chunks, n), dtype=numpy.uint64)
    idx_a_buf = numpy.empty((chunks, n), dtype=numpy.intp)
    idx_b_buf = numpy.empty((chunks, n), dtype=numpy.intp)
    counts_buf = numpy.empty((chunks, 2048), dtype=numpy.intp)
    for chunk in prange(chunks):
        _radix_argsort_chunk(
            spectral,
            u64,
            out,
            keys_buf[chunk],
            idx_a_buf[chunk],
            idx_b_buf[chunk],
            counts_buf[chunk],
            n_rows * chunk // chunks,
            n_rows * (chunk + 1) // chunks,
        )


@njit(cache=True)
def _apply_order_and_compact(
    order: NDArray[numpy.intp],
    spectral: NDArray[numpy.float64],
    sorted_amps: NDArray[numpy.float64],
    active_buf: NDArray[numpy.float64],
    final_out: NDArray[numpy.float64],
    active_map: NDArray[numpy.int64],
    n_active: int,
    match_spectrum: bool,
    stabilize: bool = True,
) -> int:
    """Stabilize any ties in quicksort order, retire converged copies, and compact active copies in-place."""
    n_samples = sorted_amps.size
    new_active = 0
    for k in range(n_active):
        row_ord = order[k]
        row_spec = spectral[k]
        if stabilize:
            # Enforce exact stable order across tied values in O(n_samples + sum L log L) time.
            pos = 0
            while pos < n_samples - 1:
                if row_spec[row_ord[pos]] == row_spec[row_ord[pos + 1]]:
                    end = pos + 2
                    while end < n_samples and row_spec[row_ord[end]] == row_spec[row_ord[pos]]:
                        end += 1
                    run_len = end - pos
                    if run_len == 2:
                        if row_ord[pos] > row_ord[pos + 1]:
                            row_ord[pos], row_ord[pos + 1] = row_ord[pos + 1], row_ord[pos]
                    elif run_len <= 16:
                        for p in range(pos + 1, end):
                            key = row_ord[p]
                            q = p - 1
                            while q >= pos and row_ord[q] > key:
                                row_ord[q + 1] = row_ord[q]
                                q -= 1
                            row_ord[q + 1] = key
                    else:
                        row_ord[pos:end].sort()
                    pos = end
                else:
                    pos += 1
        changed = False
        for j in range(n_samples):
            if sorted_amps[j] != active_buf[k, row_ord[j]]:
                changed = True
                break
        orig_row = active_map[k]
        if not changed:
            if match_spectrum:
                for j in range(n_samples):
                    final_out[orig_row, j] = row_spec[j]
            else:
                for j in range(n_samples):
                    final_out[orig_row, j] = active_buf[k, j]
        else:
            for j in range(n_samples):
                active_buf[new_active, row_ord[j]] = sorted_amps[j]
            active_map[new_active] = orig_row
            new_active += 1
    return new_active


def _spectral_project(
    copies: NDArray[numpy.float64], target: NDArray[numpy.float64], dc: complex, scale: float, size: int
) -> NDArray[numpy.float64]:
    """Replace Fourier magnitudes with target while keeping each copy's phases and the original DC bin."""
    current = numpy.fft.rfft(copies if scale == 1 else copies / scale)
    _scale_phases_inplace(current, target, dc)
    return numpy.fft.irfft(current, n=size)


def _iaaft_copies(
    row: NDArray[numpy.float64],
    n: int,
    rng: numpy.random.Generator,
    scale: float,
    max_iter: int,
    match: Match = "amplitudes",
) -> NDArray[numpy.float64]:
    """Alternate a Fourier-magnitude projection and an exact rank remapping, retiring converged copies early."""
    reference = numpy.fft.rfft(row if scale == 1 else row / scale)
    target = numpy.abs(reference)
    sorted_amps = numpy.sort(row)
    active_buf = rng.permuted(numpy.broadcast_to(sorted_amps, (n, row.size)), axis=-1)
    final_out = numpy.empty_like(active_buf)
    active_map = numpy.arange(n, dtype=numpy.int64)
    match_spectrum = match == "spectrum"
    n_samples = row.size
    order_buf = numpy.empty((n, n_samples), dtype=numpy.intp) if n_samples >= _RADIX_MIN_SAMPLES else None
    n_active = n
    for _ in range(max_iter):
        spectral = _spectral_project(active_buf[:n_active], target, reference[0], scale, n_samples)
        if order_buf is not None and (n_active > 1 and n_active * n_samples >= 4096 or n_samples >= 2048):
            order = order_buf[:n_active]
            chunks = (
                min(n_active, get_num_threads(), max(1, _RADIX_SCRATCH_BYTES // (24 * n_samples + 16384)))
                if n_active > 1 and n_active * n_samples >= 4096
                else 1
            )
            if chunks > 1:
                _radix_argsort_parallel(spectral, order, chunks)
            else:
                _radix_argsort_serial(spectral, order)
            stabilize = False
        else:
            order = spectral.argsort(axis=-1, kind="quicksort")
            stabilize = True
        n_active = _apply_order_and_compact(
            order, spectral, sorted_amps, active_buf, final_out, active_map, n_active, match_spectrum, stabilize
        )
        if n_active == 0:
            return _restore_scale(final_out, scale, "IAAFT surrogate") if match_spectrum else final_out
    if match_spectrum:
        final_out[active_map[:n_active]] = _spectral_project(active_buf[:n_active], target, reference[0], scale, n_samples)
        return _restore_scale(final_out, scale, "IAAFT surrogate")
    final_out[active_map[:n_active]] = active_buf[:n_active]
    return final_out


def _copies(
    row: NDArray[numpy.float64],
    n: int,
    rng: numpy.random.Generator,
    method: Method,
    max_iter: int,
    match: Match = "amplitudes",
    rotation: NDArray[numpy.complex128] | None = None,
) -> NDArray[numpy.float64]:
    """Generate the whole surrogate batch for one signal."""
    if (method == "phase" and row.size == 2) or numpy.all(row == row[0]):
        return numpy.broadcast_to(row, (n, row.size)).copy()
    scale = _fft_scale(row)
    if method == "phase":
        return _phase_copies(row, n, rng, scale, rotation=rotation)
    return _iaaft_copies(row, n, rng, scale, max_iter, match=match)


def _generate(
    values: NDArray,
    n: int,
    seed: Seed,
    method: Method,
    max_iter: int,
    *,
    match: Match = "amplitudes",
    shared_phases: bool = False,
) -> NDArray[numpy.float64]:
    """Generate surrogates in input row order without copying the input batch."""
    rng = numpy.random.default_rng(seed)
    rows = float64_rows(values)
    rotation: NDArray[numpy.complex128] | None = None
    if shared_phases and method == "phase" and values.shape[-1] > 2 and values.size > 0:
        stop = 1 + (values.shape[-1] - 1) // 2
        rotation = numpy.exp(1j * rng.uniform(-numpy.pi, numpy.pi, (n, stop - 1)))
    if values.ndim == 1:
        return _copies(next(rows), n, rng, method, max_iter, match=match, rotation=rotation)
    output = numpy.empty((*values.shape[:-1], n, values.shape[-1]))
    for dest, row in zip(output.reshape(-1, n, values.shape[-1]), rows, strict=True):
        dest[:] = _copies(row, n, rng, method, max_iter, match=match, rotation=rotation)
    return output


def phase_randomized_surrogates(
    x: ArrayLike, n: int | numpy.integer, *, seed: Seed = None, shared_phases: bool = False
) -> NDArray[numpy.float64]:
    """Make random-phase surrogates with the input's mean and Fourier magnitudes.

    Args:
        x: Finite, real samples with at least two samples on the last axis.
        n: Positive number of copies per signal.
        seed: Seed or NumPy random generator. An integer reproduces the same
            output for the same input; a generator advances in place.
        shared_phases: When True on a batch, apply the same random interior phase
            shifts across every channel for each surrogate copy (Prichard & Theiler
            1994), preserving all pairwise cross-spectra and linear correlations.

    Returns:
        A float64 array of shape ``(*x.shape[:-1], n, x.shape[-1])``. The
        zero-frequency bin and, for even lengths, the Nyquist bin are unchanged.
        The sample amplitude distribution need not match the original.
    """
    values, n = _check_input(x, n)
    if not isinstance(shared_phases, (bool, numpy.bool_)):
        raise ValueError(f"shared_phases must be a bool, got {shared_phases!r}")  # noqa: TRY004
    return _generate(values, n, seed, "phase", 0, shared_phases=bool(shared_phases))


def iaaft_surrogates(
    x: ArrayLike,
    n: int | numpy.integer,
    *,
    seed: Seed = None,
    max_iter: int | numpy.integer = 100,
    match: Match = "amplitudes",
) -> NDArray[numpy.float64]:
    """Make iterative amplitude-adjusted Fourier transform (IAAFT) surrogates.

    Args:
        x: Finite, real samples with at least two samples on the last axis.
        n: Positive number of copies per signal.
        seed: Seed or NumPy random generator, as in :func:`phase_randomized_surrogates`.
        max_iter: Positive iteration cap. Iteration stops early if no copy changes.
        match: Final projection step: ``"amplitudes"`` (default) ends on exact rank
            remapping to the sorted input samples; ``"spectrum"`` ends on the exact
            Fourier magnitude projection (recommended on narrowband/bandpassed signals
            where rank-remapping leaks power into the stopband).

    Returns:
        A float64 array of shape ``(*x.shape[:-1], n, x.shape[-1])``. Each
        copy starts from an independent permutation.
    """
    values, n = _check_input(x, n)
    return _generate(values, n, seed, "iaaft", check_positive_int(max_iter, "max_iter"), match=_check_match(match))


def _score(measure: Measure, row: NDArray[numpy.float64]) -> float:
    """Evaluate a measure and require it to return one real scalar."""
    value = numpy.asarray(measure(row))
    if value.ndim != 0 or value.dtype.kind not in "biuf":
        raise ValueError(f"measure must return one real scalar, got shape {value.shape} and dtype {value.dtype}")
    return float(value.item())


def _pvalue(observed: float, scores: NDArray[numpy.float64], alternative: Alternative) -> float:
    """Count ties inclusively and add the observed score to the reference count."""
    if numpy.isnan(observed) or numpy.isnan(scores).any():
        return float("nan")
    total = len(scores) + 1
    lower = (1 + numpy.count_nonzero(scores <= observed)) / total
    upper = (1 + numpy.count_nonzero(scores >= observed)) / total
    if alternative == "less":
        return lower
    if alternative == "greater":
        return upper
    return min(1.0, 2 * min(lower, upper))


def surrogate_test(
    measure: Measure,
    x: ArrayLike,
    n: int | numpy.integer = 39,
    *,
    method: Method = "phase",
    seed: Seed = None,
    alternative: Alternative = "two-sided",
    max_iter: int | numpy.integer = 100,
    match: Match = "amplitudes",
) -> SurrogateTestResult:
    """Compare a scalar time-series measure with its score on surrogate signals.

    Args:
        measure: Callable returning one real scalar per 1D float64 signal.
            It must not modify the samples. Use ``functools.partial`` to set options.
        x: Finite, real samples with at least two samples on the last axis.
        n: Positive number of copies per signal.
        method: ``"phase"`` for phase randomization or ``"iaaft"`` for iterative
            amplitude adjustment.
        seed: Seed or NumPy random generator, as in :func:`phase_randomized_surrogates`.
        alternative: ``"less"``, ``"greater"``, or ``"two-sided"`` (doubled smaller tail, capped at one).
        max_iter: Positive iteration cap, used only with ``method="iaaft"``.
        match: Final IAAFT projection step (``"amplitudes"`` or ``"spectrum"``), used
            only with ``method="iaaft"``.

    Returns:
        Observed score, surrogate mean, observed minus surrogate mean, and
        empirical p-value. The four fields are Python floats for a single
        signal or float64 arrays of shape ``x.shape[:-1]`` for a batch. Each
        one-sided tail is ``(1 + count) / (n + 1)`` with ties included.
        A NaN score makes the corresponding p-value undefined (NaN).
    """
    values, n = _check_input(x, n)
    if not callable(measure):
        raise TypeError(f"measure must be callable, got {measure!r}")
    if method not in ("phase", "iaaft"):
        raise ValueError(f"method must be 'phase' or 'iaaft', got {method!r}")
    if alternative not in ("less", "greater", "two-sided"):
        raise ValueError(f"alternative must be 'less', 'greater', or 'two-sided', got {alternative!r}")
    checked_match = _check_match(match) if method == "iaaft" else "amplitudes"
    iterations = check_positive_int(max_iter, "max_iter") if method == "iaaft" else 0
    rng = numpy.random.default_rng(seed)
    results = numpy.empty((*values.shape[:-1], 4))
    for dest, row in zip(results.reshape(-1, 4), float64_rows(values), strict=True):
        observed = _score(measure, row)
        copies = _copies(row, n, rng, method, iterations, match=checked_match)
        scores = numpy.fromiter((_score(measure, copy) for copy in copies), numpy.float64, count=n)
        with numpy.errstate(invalid="ignore", over="ignore"):
            mean = float(scores.mean())
        if not numpy.isfinite(mean) and numpy.isfinite(scores).all():  # Finite sums can overflow (+inf or +inf-inf=nan).
            scale = numpy.max(numpy.abs(scores))
            mean = float((scores / scale).mean() * scale) if scale > 0 else 0.0
        dest[:] = observed, mean, observed - mean, _pvalue(observed, scores, alternative)
    if values.ndim == 1:
        return SurrogateTestResult(*results.tolist())
    observed, mean, delta, pvalue = numpy.moveaxis(results, -1, 0)
    return SurrogateTestResult(observed, mean, delta, pvalue)
