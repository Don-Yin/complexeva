import numpy
from numpy.typing import ArrayLike, NDArray
from scipy.fft import fft, ifft

from ._validation import MAX_SAFE_AMPLITUDE, MIN_SAFE_AMPLITUDE, _is_constant, as_finite_1d


def hilbert_envelope(x: ArrayLike, name: str = "x", *, allow_unit_scale: bool = False) -> NDArray[numpy.float64]:
    """Validate a nonempty signal and return abs(scipy.signal.hilbert(x)), identical in every bit.

    Importing scipy.signal costs about 0.4 s, four times numba's import, so its spectrum arithmetic is kept here.
    When allow_unit_scale is True and extreme amplitudes (< MIN_SAFE_AMPLITUDE or > MAX_SAFE_AMPLITUDE) were
    rescaled, returns the positively scaled unit envelope directly to prevent both ~1e308 Hilbert overshoot
    overflow and deep-subnormal (~1e-320..5e-324) mantissa quantization (exact for scale-invariant measures
    like HFD and Lempel-Ziv).
    """
    values = as_finite_1d(x, name)
    if values.size == 0:
        raise ValueError(f"{name} must contain at least one sample for the Hilbert transform, got len({name})=0")
    if _is_constant(values):
        return numpy.abs(values).copy()
    largest = float(numpy.max(numpy.abs(values)))
    scale = largest if 0 < largest < MIN_SAFE_AMPLITUDE or largest > MAX_SAFE_AMPLITUDE else 1.0
    # asarray only narrows scipy.fft's uarray return type; it does not copy.
    spectrum = numpy.asarray(fft(values if scale == 1.0 else values / scale))
    spectrum[1 : (len(values) + 1) // 2] *= 2.0
    spectrum[len(values) // 2 + 1 :] = 0.0
    # The spectrum is private, so the inverse may overwrite it.
    envelope = numpy.abs(numpy.asarray(ifft(spectrum, overwrite_x=True)))
    if scale == 1.0 or allow_unit_scale:
        return envelope
    return envelope * scale
