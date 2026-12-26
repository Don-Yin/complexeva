"""Compare sample entropy against Fourier phase-randomized surrogates."""

from typing import NamedTuple

import numpy
import torch
from numpy.typing import NDArray

from .._validation import MAX_SAFE_AMPLITUDE, MIN_SAFE_AMPLITUDE, _is_constant, as_signals, check_positive_int, float64_rows
from ..sample_entropy import sample_entropy
from ._inputs import Device, Signal, _real_tensor, scalar_or_batch, select_device, tensor_rows

_FFT_BYTES = 32 * 1024**2
Seed = int | numpy.integer | numpy.random.Generator | None


class SpectrumShuffleResult(NamedTuple):
    """Observed entropy, surrogate entropies, and lower-tail Monte Carlo p-values."""

    observed: float | NDArray[numpy.float64]
    shuffled: NDArray[numpy.float64]
    pvalue: float | NDArray[numpy.float64]


def _phase_shuffles(x: torch.Tensor, count: int, rng: numpy.random.Generator) -> torch.Tensor:
    """Randomize the Fourier phases independently, preserving DC, Nyquist, and constant rows."""
    rows, n = x.shape
    bins = n // 2 + 1
    # Use a host RNG so a seed specifies the same phases on every device.
    angles = torch.from_numpy(rng.uniform(-numpy.pi, numpy.pi, (rows, count, bins))).to(dtype=x.dtype).to(x.device)
    const = (x == x[:, :1]).all(dim=-1)
    # Center and unit-scale each non-constant row so FFTs neither lose DC precision on MPS nor overflow.
    origin = x[:, :1]
    shifted = x - origin
    bad = ~shifted.isfinite().all(dim=-1, keepdim=True)
    pre_scale = torch.ones_like(origin)
    if bool(bad.any()):
        largest = x.abs().amax(dim=-1, keepdim=True)
        pre_scale = torch.where(bad & (largest > 0), largest, pre_scale)
        scaled_x = x / pre_scale
        shifted = torch.where(bad, scaled_x - scaled_x[:, :1], shifted)
        origin = torch.where(bad, scaled_x[:, :1], origin)
    mean_offset = shifted.mean(dim=-1, keepdim=True)
    centered = shifted - mean_offset
    scale = centered.abs().amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scaled = centered / safe_scale
    complex_dtype = torch.complex64 if x.dtype == torch.float32 else torch.complex128
    spectrum = torch.empty((rows, bins), dtype=complex_dtype, device=x.device)
    torch.fft.rfft(scaled, out=spectrum)
    rotation = torch.complex(angles.cos(), angles.sin())
    rotation[..., 0] = 1
    if n % 2 == 0:
        rotation[..., -1] = 1
    copies = x.new_empty((rows, count, n))
    torch.fft.irfft(spectrum[:, None] * rotation, n=n, out=copies)
    copies = (copies * safe_scale[:, None, :] + (origin + mean_offset)[:, None, :]) * pre_scale[:, None, :]
    if bool(const.any()):
        copies[const] = x[const, None, :]
    if not bool(copies.isfinite().all()):
        raise ValueError(f"phase surrogate exceeds the {x.dtype} range in the units of x")
    return copies


def _normalize_float64_rows_factored(
    original: NDArray,
) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.bool_]]:
    """Center and unit-scale float64 rows, keeping pre_scale and centered scale separate to prevent overflow/underflow."""
    n = original.shape[-1]
    n_rows = original.size // n
    unit = numpy.zeros((n_rows, n), dtype=numpy.float64)
    pre_scales = numpy.ones(n_rows, dtype=numpy.float64)
    unit_scales = numpy.ones(n_rows, dtype=numpy.float64)
    const = numpy.zeros(n_rows, dtype=numpy.bool_)
    for i, row in enumerate(float64_rows(original)):
        if _is_constant(row):
            const[i] = True
            continue
        largest = float(numpy.max(numpy.abs(row)))
        pre_scale = largest if largest < MIN_SAFE_AMPLITUDE or largest > MAX_SAFE_AMPLITUDE else 1.0
        scaled = row if pre_scale == 1.0 else row / pre_scale
        shifted = scaled - scaled[0]
        centered = shifted - float(shifted.mean())
        sc = float(numpy.max(numpy.abs(centered)))
        if sc == 0.0:
            const[i] = True
        else:
            unit[i] = centered / sc
            pre_scales[i] = pre_scale
            unit_scales[i] = sc
    return unit, pre_scales, unit_scales, const


def _normalize_float64_rows(original: NDArray) -> tuple[NDArray[numpy.float64], NDArray[numpy.float64], NDArray[numpy.bool_]]:
    """Center and unit-scale float64 rows before transfer so float32 MPS matches float64 CPU without DC or scale drift."""
    unit, pre_scales, unit_scales, const = _normalize_float64_rows_factored(original)
    with numpy.errstate(over="ignore", under="ignore"):
        scales = unit_scales * pre_scales
    return unit, scales, const


def spectrum_shuffle_test(
    x: Signal,
    order: int | numpy.integer = 2,
    tolerance: float | numpy.floating | numpy.integer | None = None,
    *,
    n_shuffles: int = 39,
    seed: Seed = None,
    device: Device = None,
) -> SpectrumShuffleResult:
    """Test whether sample entropy is lower than in phase-randomized copies.

    Each surrogate retains the original mean and Fourier magnitudes (up to
    roundoff), not the original sample histogram. The test conditions on the
    real DC and (even lengths only) Nyquist bins; it is not a time permutation.
    Use it to compare against a stationary, random-phase null, not to prove a
    specific nonlinear mechanism.

    The selected device generates the surrogates after centering and unit-scaling
    each non-constant row in float64 (preserving full precision under DC offsets
    and extreme amplitudes, even on float32 Apple Metal). Constant rows return
    exact copies without FFT roundoff jitter. The original and surrogate scores
    use CPU :func:`complexeva.sample_entropy`, including its ``order`` and
    ``tolerance`` options. A fixed ``seed`` gives repeatable phases. ``observed``
    and ``pvalue`` have the usual batch shape; ``shuffled`` adds a final axis of
    length ``n_shuffles``. The p-value is
    ``(1 + number of surrogates <= observed) / (n_shuffles + 1)``. A row with
    any NaN entropy has a NaN p-value.
    """
    n_shuffles = check_positive_int(n_shuffles, "n_shuffles")
    rng = numpy.random.default_rng(seed)
    target = select_device(x, device)
    if isinstance(x, torch.Tensor):
        original_t = _real_tensor(x)
        if not bool(original_t.isfinite().all()):
            index = tuple((~original_t.isfinite()).nonzero()[0].tolist())
            raise ValueError(f"x must be finite in {original_t.dtype} on {original_t.device}, got {original_t[index].item()} at index {index}")
        original = original_t.cpu().to(dtype=torch.float64).numpy()
    else:
        original = as_signals(x)
    observed = numpy.asarray(sample_entropy(original, order, tolerance)).reshape(-1)
    shape = tuple(original.shape[:-1])
    n = original.shape[-1]
    n_rows = len(observed)
    shuffled = numpy.empty((n_rows, n_shuffles), dtype=numpy.float64)
    if n_rows > 0:
        unit_rows, pre_scales, unit_scales, const_rows = _normalize_float64_rows_factored(original)
        rows, _ = tensor_rows(unit_rows, target)
        chunk = max(1, _FFT_BYTES // (n_shuffles * n * 32))
        tol_value = None if tolerance is None else float(tolerance)
        for start in range(0, n_rows, chunk):
            stop = min(n_rows, start + chunk)
            batch = rows[start:stop]
            copies = _phase_shuffles(batch, n_shuffles, rng).cpu().numpy().astype(numpy.float64, copy=False)
            if tol_value is None:
                scores = numpy.asarray(sample_entropy(copies.reshape(-1, n), order, None)).reshape(stop - start, n_shuffles)
            else:
                scores = numpy.empty((stop - start, n_shuffles), dtype=numpy.float64)
                for idx in range(stop - start):
                    row_i = start + idx
                    if const_rows[row_i]:
                        scores[idx] = observed[row_i]
                    elif tol_value == 0.0:
                        scores[idx] = numpy.nan
                    else:
                        with numpy.errstate(over="ignore", under="ignore"):
                            tol_scaled = (tol_value / pre_scales[row_i]) / unit_scales[row_i]
                        if not numpy.isfinite(tol_scaled):
                            scores[idx] = 0.0
                        else:
                            if tol_scaled == 0.0:
                                tol_scaled = float(numpy.nextafter(0.0, numpy.inf))
                            scores[idx] = sample_entropy(copies[idx], order, tol_scaled)
            for idx in range(stop - start):
                if const_rows[start + idx]:
                    scores[idx] = observed[start + idx]
            shuffled[start:stop] = scores
    pvalue = (1 + (shuffled <= observed[:, None]).sum(axis=-1)) / (n_shuffles + 1)
    pvalue[numpy.isnan(observed) | numpy.isnan(shuffled).any(axis=-1)] = numpy.nan
    return SpectrumShuffleResult(
        scalar_or_batch(observed, shape), shuffled.reshape((*shape, n_shuffles)), scalar_or_batch(pvalue, shape)
    )
