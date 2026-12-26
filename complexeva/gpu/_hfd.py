"""Higuchi fractal dimension on the selected PyTorch device."""

import numpy
import torch
from numpy.typing import NDArray

from .._validation import as_signals, check_positive_int
from ._inputs import Device, Signal, _real_tensor, scalar_or_batch, select_device, tensor_rows


def _hfd_rows(x: torch.Tensor, k_max: int) -> torch.Tensor:
    """Compute the Higuchi curve-length regression of each prepared row."""
    n = x.shape[-1]
    # Center and unit-scale each non-constant row so extreme ranges (+/-1e308 f64, +/-3e38 f32) stay finite.
    origin = x[:, :1]
    centered = x - origin
    bad = ~centered.isfinite().all(dim=-1, keepdim=True)
    if bool(bad.any()):
        largest = x.abs().amax(dim=-1, keepdim=True)
        safe_largest = torch.where(largest > 0, largest, torch.ones_like(largest))
        scaled = x / safe_largest
        centered = torch.where(bad, scaled - scaled[:, :1], centered)
    max_abs = centered.abs().amax(dim=-1, keepdim=True)
    x = centered / torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    lengths = []
    for k in range(1, k_max + 1):
        diff = (x[:, k:] - x[:, :-k]).abs()
        # Interleave offsets in the last dimension; pad incomplete groups with zero increments.
        paths = torch.nn.functional.pad(diff, (0, -diff.shape[-1] % k)).reshape(len(x), (n - 1) // k, k).sum(dim=1)
        steps = (n - 1 - torch.arange(k, device=x.device)) // k
        lm = paths * ((n - 1) / (steps.to(x.dtype) * k * k))
        lengths.append(lm.mean(dim=-1).log())
    y = torch.stack(lengths, dim=-1)
    log_inverse_k = -torch.arange(1, k_max + 1, device=x.device, dtype=x.dtype).log()
    centered_k = log_inverse_k - log_inverse_k.mean()
    return ((y - y.mean(dim=-1, keepdim=True)) * centered_k).sum(dim=-1) / centered_k.square().sum()


def _normalize_hfd_array(arr: NDArray[numpy.float64]) -> NDArray[numpy.float64]:
    """Center and unit-scale each row in float64 without overflowing on extreme ranges."""
    shape = arr.shape
    rows = arr.reshape(-1, shape[-1]).copy()
    for i in range(len(rows)):
        row = rows[i]
        with numpy.errstate(over="ignore"):
            shifted = row - row[0]
        if not numpy.isfinite(shifted).all():
            largest = float(numpy.max(numpy.abs(row)))
            shifted = (row / largest) - (row[0] / largest)
        scale = float(numpy.max(numpy.abs(shifted)))
        rows[i] = shifted / scale if scale > 0 else 0.0
    return rows.reshape(shape)


def _prepare_hfd_input(x: Signal, device: Device) -> Signal:
    """Normalize host arrays and non-MPS tensors in float64 before float32 MPS transfer."""
    if select_device(x, device).type != "mps":
        return x
    if isinstance(x, torch.Tensor):
        values = _real_tensor(x)
        if values.device.type == "mps":
            return values
        finite = values.isfinite()
        if not bool(finite.all()):
            index = tuple((~finite).nonzero()[0].tolist())
            raise ValueError(
                f"x must be finite in {values.dtype} on {values.device}, got {values[index].item()} at index {index}"
            )
        if values.numel() == 0:
            return values
        return _normalize_hfd_array(values.cpu().to(dtype=torch.float64).numpy())
    values_np = as_signals(x)
    if values_np.size == 0:
        return values_np
    return _normalize_hfd_array(numpy.asarray(values_np, dtype=numpy.float64))


def hfd(x: Signal, k_max: int | numpy.integer = 10, *, device: Device = None) -> float | NDArray[numpy.float64]:
    """Higuchi fractal dimension along the last axis, using PyTorch.

    As in :func:`complexeva.hfd`, ``2 <= k_max <= x.shape[-1] // 2``. The
    result is a Python float or a NumPy float64 batch. Undefined regressions
    return NaN. MPS computes in float32; CPU and CUDA use float64.
    """
    rows, shape = tensor_rows(_prepare_hfd_input(x, device), device)
    n = rows.shape[-1]
    k_max = check_positive_int(k_max, "k_max", minimum=2)
    if k_max > n // 2:
        raise ValueError(f"k_max must be between 2 and x.shape[-1] // 2 = {n // 2}, got {k_max}")
    result = _hfd_rows(rows, k_max).cpu().numpy().astype(numpy.float64, copy=False) if len(rows) else numpy.empty(0)
    return scalar_or_batch(result, shape)
