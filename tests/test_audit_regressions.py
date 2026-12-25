"""Regression and false-positive calibration tests for audited edge cases."""

import warnings
from functools import partial

import numpy
import pytest

import complexeva as ce


def _periodic_bandpass_bold(rng: numpy.random.Generator, n: int = 150, tr: float = 0.72) -> numpy.ndarray:
    """Generate an exact periodic linear Gaussian 0.01-0.10 Hz BOLD signal."""
    freqs = numpy.fft.rfftfreq(n, d=tr)
    mask = (freqs >= 0.01) & (freqs <= 0.10)
    spec = numpy.zeros(len(freqs), dtype=numpy.complex128)
    spec[mask] = rng.normal(size=mask.sum()) + 1j * rng.normal(size=mask.sum())
    x = numpy.fft.irfft(spec, n=n)
    return (x - x.mean()) / x.std()


def test_hilbert_constant_signals_have_no_fft_ripple():
    for n in (50, 140, 141, 150, 196, 261):
        for val in (0.1, 1.0, 5.0, 100.0, 1e308):
            const = numpy.full(n, val)
            assert numpy.isnan(ce.hfd_hilbert(const))
            assert ce.lempel_ziv_hilbert(const, method="median") == 2
            assert ce.lempel_ziv_hilbert(const, method="mean") == 2
            assert ce.lempel_ziv_hilbert(const, method="diff") == 2


def test_iaaft_subnormal_does_not_collapse_to_sorted_ramp():
    x = numpy.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1e-320])
    sorted_x = numpy.sort(x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        copies = ce.iaaft_surrogates(x, 100, seed=1, max_iter=20)
    assert len(caught) == 0
    assert numpy.isfinite(copies).all()
    collapsed = sum(numpy.array_equal(row, sorted_x) for row in copies)
    assert collapsed < 10
    # Extreme-scale IAAFT preserves exact sorted float64 samples and finite spectrum-matched output.
    big = numpy.random.default_rng(12).standard_normal(64) * 1e300
    amp_big = ce.iaaft_surrogates(big, 4, seed=2, max_iter=10, match="amplitudes")
    numpy.testing.assert_array_equal(numpy.sort(amp_big), numpy.broadcast_to(numpy.sort(big), (4, 64)))
    spec_big = ce.iaaft_surrogates(big, 4, seed=2, max_iter=10, match="spectrum")
    assert numpy.isfinite(spec_big).all()
    numpy.testing.assert_allclose(
        numpy.abs(numpy.fft.rfft(spec_big / 1e300)),
        numpy.broadcast_to(numpy.abs(numpy.fft.rfft(big / 1e300)), (4, 33)),
        atol=1e-12,
    )


def test_iaaft_spectrum_match_preserves_spectrum_and_controls_bold_fpr():
    rng = numpy.random.default_rng(2026)
    sample = _periodic_bandpass_bold(rng, n=150, tr=0.72)
    spec_copies = ce.iaaft_surrogates(sample, 10, seed=0, match="spectrum")
    ref_mag = numpy.abs(numpy.fft.rfft(sample))
    numpy.testing.assert_allclose(numpy.abs(numpy.fft.rfft(spec_copies)), numpy.broadcast_to(ref_mag, (10, ref_mag.size)), atol=1e-12)
    with pytest.raises(ValueError, match="match"):
        ce.iaaft_surrogates(sample, 2, match="bad")  # type: ignore[arg-type]

    # Empirical Type-I error on 120 exact periodic linear Gaussian BOLD signals (nominal <= 5%).
    n_trials = 120
    fp_spec = 0
    for trial in range(n_trials):
        bold = _periodic_bandpass_bold(rng, n=150, tr=0.72)
        res = ce.surrogate_test(ce.sample_entropy, bold, n=39, method="iaaft", match="spectrum", seed=trial)
        if res.pvalue <= 0.05:
            fp_spec += 1
    assert fp_spec / n_trials <= 0.11, f"Spectrum-matched IAAFT FPR too high: {fp_spec}/{n_trials}"


def test_shared_phases_preserves_cross_correlation_and_controls_bivariate_fpr():
    rng = numpy.random.default_rng(77)
    # Build correlated bivariate periodic linear Gaussian BOLD (r = 0.8).
    n_trials = 120
    fp_hfd = 0
    fp_sampen = 0
    for trial in range(n_trials):
        g1 = _periodic_bandpass_bold(rng, n=150, tr=0.72)
        g2 = _periodic_bandpass_bold(rng, n=150, tr=0.72)
        z1 = g1
        z2 = 0.8 * g1 + 0.6 * g2
        z2 = (z2 - z2.mean()) / z2.std()
        pair = numpy.stack([z1, z2], axis=0)
        surrs = ce.phase_randomized_surrogates(pair, 39, seed=trial, shared_phases=True)
        assert surrs.shape == (2, 39, 150)
        if trial == 0:
            obs_r = numpy.corrcoef(z1, z2)[0, 1]
            surr_rs = [numpy.corrcoef(surrs[0, k], surrs[1, k])[0, 1] for k in range(39)]
            numpy.testing.assert_allclose(surr_rs, obs_r, atol=1e-12)
        prod_obs = z1 * z2
        prod_surrs = surrs[0] * surrs[1]
        h_obs = ce.hfd(prod_obs)
        h_s = ce.hfd(prod_surrs)
        p_h = min(1.0, 2 * min((1 + numpy.sum(h_s <= h_obs)) / 40, (1 + numpy.sum(h_s >= h_obs)) / 40))
        if p_h <= 0.05:
            fp_hfd += 1
        s_obs = ce.sample_entropy(prod_obs)
        s_s = ce.sample_entropy(prod_surrs)
        p_s = min(1.0, 2 * min((1 + numpy.sum(s_s <= s_obs)) / 40, (1 + numpy.sum(s_s >= s_obs)) / 40))
        if p_s <= 0.05:
            fp_sampen += 1
    assert fp_hfd / n_trials <= 0.11, f"Shared-phase HFD FPR inflated: {fp_hfd}/{n_trials}"
    assert fp_sampen / n_trials <= 0.11, f"Shared-phase SampEn FPR inflated: {fp_sampen}/{n_trials}"
    with pytest.raises(ValueError, match="shared_phases"):
        ce.phase_randomized_surrogates(numpy.arange(10.0), 2, shared_phases=1)  # type: ignore[arg-type]


def test_surrogate_test_finite_mean_overflow_cancellation():
    vals = iter([0.0] + [1e308] * 4 + [-1e308] * 4)
    res = ce.surrogate_test(lambda _: next(vals), numpy.arange(10.0), n=8, seed=0)
    assert res.surrogate_mean == 0.0 and res.delta == 0.0 and res.pvalue == 1.0


def test_svd_entropy_unembedded_gap_does_not_corrupt_or_crash():
    x = numpy.random.default_rng(7).standard_normal(24)
    ref = ce.svd_entropy(x, order=3, delay=10)
    for gap_val in (1e8, 1e155):
        mod = x.copy()
        mod[5] = gap_val  # never enters delay embedding for order=3, delay=10, N=24
        assert ce.svd_entropy(mod, order=3, delay=10) == pytest.approx(ref, abs=1e-12)


def test_dfa_zero_fluctuation_windows_and_extreme_scales():
    x = numpy.array([0.0] * 99 + [1.0])
    assert ce.dfa(x) == pytest.approx(0.644612, abs=1e-5)
    assert numpy.isnan(ce.dfa(x, nvals=[6, 8, 9]))
    x140 = numpy.array([100.0] * 139 + [101.0])
    assert ce.dfa(x140) == pytest.approx(0.644612, abs=1e-5)
    w = numpy.random.default_rng(5).standard_normal(200)
    ref = ce.dfa(w)
    for scale in (1e-200, 1e200):
        assert ce.dfa(w * scale) == pytest.approx(ref, abs=1e-11)


def test_lyapunov_constant_rejection_and_extreme_scale_invariance():
    for n in (100, 140, 261):
        for val in (0.1, -7.3, 1e308):
            with pytest.raises(ValueError, match="constant"):
                ce.lyapunov_exponent(numpy.full(n, val))
    rng = numpy.random.default_rng(11)
    x = -1e153 + rng.uniform(-1e152, 1e152, 55)
    x[0] = 1e155
    assert ce.lyapunov_exponent(x, min_tsep=5) == pytest.approx(ce.lyapunov_exponent(x / 1e155, min_tsep=5), abs=1e-12)
    w = rng.standard_normal(120)
    ref = ce.lyapunov_exponent(w)
    for scale in (1e-200, 1e200):
        assert ce.lyapunov_exponent(w * scale) == pytest.approx(ref, abs=1e-12)


def test_correlation_dimension_closely_spaced_radii_exact_zero():
    x = numpy.random.default_rng(3).standard_normal(150)
    r0 = 0.5
    r1 = numpy.nextafter(r0, numpy.inf)
    r2 = numpy.nextafter(r1, numpy.inf)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val = ce.correlation_dimension(x, radii=numpy.array([r0, r1, r2]))
    assert len(caught) == 0
    assert val == 0.0


def test_extreme_amplitude_guards_across_entropy_hjorth_katz_lz():
    w = numpy.random.default_rng(9).standard_normal(80)
    # Approximate entropy on constant 1e308 and extreme scales
    assert ce.approximate_entropy(numpy.full(20, 1e308)) == 0.0
    for scale in (1e-200, 1e200):
        assert ce.approximate_entropy(w * scale) == pytest.approx(ce.approximate_entropy(w), abs=1e-12)
        assert ce.sample_entropy(w * scale) == pytest.approx(ce.sample_entropy(w), abs=1e-12)
        assert ce.hjorth(w * scale) == pytest.approx(ce.hjorth(w), abs=1e-12)
    # Fuzzy entropy overflow at 1e308
    x_f = numpy.array([1e308, 1e308, 1e308, 0.5e308, 1e308, 1e308, 0.5e308, 1e308])
    assert ce.fuzzy_entropy(x_f, order=2, r=1e308, n=1) == pytest.approx(
        ce.fuzzy_entropy(x_f / 1e308, order=2, r=1.0, n=1), abs=1e-12
    )
    # Multiscale entropy coarse overflow & bool scale rejection
    numpy.testing.assert_array_equal(ce.multiscale_entropy(numpy.full(20, 1e308), scales=[1, 2], r=1.0), [0.0, 0.0])
    with pytest.raises(ValueError, match="scales"):
        ce.multiscale_entropy(w, scales=[True, 2])
    # Katz FD overflow at 1e200
    assert numpy.isfinite(ce.katz_fd(w * 1e200))
    # Lempel-Ziv mean/median overflow at 1e308
    x_lz = numpy.array([1e308, 1e308, 1.5e308, 1.5e308])
    assert ce.lempel_ziv(x_lz, method="median") == ce.lempel_ziv(x_lz * 1e-308, method="median")
    assert ce.lempel_ziv(x_lz, method="mean") == ce.lempel_ziv(x_lz * 1e-308, method="mean")
    assert ce.lempel_ziv(x_lz[None, :], method="median")[0] == ce.lempel_ziv(x_lz, method="median")
    assert ce.lempel_ziv(x_lz[None, :], method="mean")[0] == ce.lempel_ziv(x_lz, method="mean")
    # Default radius underflow/overflow sanity via partial surrogate_test
    res = ce.surrogate_test(partial(ce.sample_entropy, order=2), w * 1e-200, n=5, seed=0)
    assert numpy.isfinite(res.observed) and numpy.isfinite(res.pvalue)
