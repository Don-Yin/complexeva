"""Fourier surrogates and empirical tests for real, time-last signals."""

from collections.abc import Callable
from typing import Literal, NamedTuple

import numpy
from numpy.typing import ArrayLike, NDArray

from ._validation import MAX_SAFE_AMPLITUDE, MIN_SAFE_AMPLITUDE, as_signals, check_positive_int, float64_rows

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


def _spectral_project(
    copies: NDArray[numpy.float64], target: NDArray[numpy.float64], dc: complex, scale: float, size: int
) -> NDArray[numpy.float64]:
    """Replace Fourier magnitudes with target while keeping each copy's phases and the original DC bin."""
    current = numpy.fft.rfft(copies if scale == 1 else copies / scale)
    magnitude = numpy.abs(current)
    # Compute unit phases via angle rather than complex division, which overflows to inf+nanj on subnormals.
    phase = numpy.where(magnitude != 0, numpy.exp(1j * numpy.angle(current)), 1.0 + 0j)
    projected = target * phase
    projected[:, 0] = dc
    return numpy.fft.irfft(projected, n=size)


def _iaaft_copies(
    row: NDArray[numpy.float64],
    n: int,
    rng: numpy.random.Generator,
    scale: float,
    max_iter: int,
    match: Match = "amplitudes",
) -> NDArray[numpy.float64]:
    """Alternate a Fourier-magnitude projection and an exact rank remapping."""
    reference = numpy.fft.rfft(row if scale == 1 else row / scale)
    target = numpy.abs(reference)
    amplitudes = numpy.broadcast_to(numpy.sort(row), (n, row.size))
    copies = rng.permuted(amplitudes, axis=-1)
    updated = numpy.empty_like(copies)
    for _ in range(max_iter):
        spectral = _spectral_project(copies, target, reference[0], scale, row.size)
        order = spectral.argsort(axis=-1, kind="stable")
        numpy.put_along_axis(updated, order, amplitudes, axis=-1)
        if numpy.array_equal(updated, copies):
            if match == "spectrum":
                return _restore_scale(spectral, scale, "IAAFT surrogate")
            return updated
        copies, updated = updated, copies
    if match == "spectrum":
        spectral = _spectral_project(copies, target, reference[0], scale, row.size)
        return _restore_scale(spectral, scale, "IAAFT surrogate")
    return copies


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
