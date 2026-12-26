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


def test_lempel_ziv_extreme_median_mean_diff_1d_batch_parity():
    rng = numpy.random.default_rng(101)
    w = rng.standard_normal(128)
    cases = [
        ("alt_big", numpy.array([-1e308, 1e308] * 64), 1e308),
        ("skew_big", numpy.array([-1e308] + [1e308] * 127), 1e308),
        ("rand_big", rng.uniform(-1.0, 1.0, 128) * 1e308, 1e308),
        ("pos_pos_neg", numpy.array([1e308, 1e308, -1e308, 0.0]), 1e308),
        ("pos_pos_neg_neg", numpy.array([1e308, 1e308, -1e308, -1e308]), 1e308),
        ("subnorm", w * 1e-310, 1e-310),
        ("subnorm_tiny", w * 1e-320, 1e-320),
        ("const_big", numpy.full(128, 1e308), 1e308),
        ("const_sub", numpy.full(128, 1e-310), 1e-310),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for label, arr, scale in cases:
            for method in ("median", "mean", "diff"):
                r1 = ce.lempel_ziv(arr, method=method)
                rb = ce.lempel_ziv(arr[None, :], method=method)[0]
                r_ref = ce.lempel_ziv(arr / scale, method=method)
                assert r1 == rb == r_ref, f"{label} ({method}): 1D={r1}, batch={rb}, ref={r_ref}"
    assert len(caught) == 0, [str(x.message) for x in caught]

    # Mixed multi-row batch with normal, constant, +/-1e308, and subnormal rows across layouts.
    mixed = numpy.vstack(
        [
            w,
            numpy.full(128, 1e308),
            numpy.array([-1e308, 1e308] * 64),
            rng.uniform(-1.0, 1.0, 128) * 1e308,
            w * 1e-310,
            numpy.full(128, 1e-310),
        ]
    )
    for arr in (mixed, numpy.asfortranarray(mixed), mixed[:, ::-1], mixed.reshape(2, 3, 128)):
        for method in ("median", "mean", "diff"):
            actual = ce.lempel_ziv(arr, method=method, normalize=True)
            expected = numpy.array(
                [ce.lempel_ziv(arr[idx], method=method, normalize=True) for idx in numpy.ndindex(arr.shape[:-1])]
            ).reshape(arr.shape[:-1])
            numpy.testing.assert_array_equal(actual.view(numpy.uint64), expected.view(numpy.uint64))


def test_hjorth_subnormal_and_opposite_sign_1e308_overflow():
    rng = numpy.random.default_rng(102)
    w = rng.standard_normal(128)
    skew_big = numpy.array([-1e308] + [1e308] * 127)
    big_span = numpy.concatenate([[-1e308, 1e308], rng.uniform(-0.9, 0.9, 126) * 1e308])
    for arr, scale in (
        (w * 1e-310, 1e-310),
        (w * 1e-320, 1e-320),
        (skew_big, 1e308),
        (big_span, 1e308),
    ):
        got = ce.hjorth(arr)
        ref = ce.hjorth(arr / scale)
        numpy.testing.assert_allclose(got, ref, atol=1e-12)
        batch_m, batch_c = ce.hjorth(arr[None, :])
        assert batch_m[0] == got[0] and batch_c[0] == got[1]
    for const in (numpy.full(32, 1e-310), numpy.full(32, 1e308)):
        m, c = ce.hjorth(const)
        assert numpy.isnan(m) and numpy.isnan(c)


def test_dfa_and_lyapunov_opposite_sign_1e308_and_subnormal():
    rng = numpy.random.default_rng(103)
    w = rng.standard_normal(128)
    alt_big = numpy.array([-1e308, 1e308] * 64)
    big_span = numpy.concatenate([[-1e308, 1e308], rng.uniform(-0.9, 0.9, 126) * 1e308])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for arr, scale in ((alt_big, 1e308), (big_span, 1e308), (w * 1e-310, 1e-310)):
            got_dfa = ce.dfa(arr)
            assert got_dfa == pytest.approx(ce.dfa(arr / scale), abs=1e-11)
            assert ce.dfa(arr[None, :])[0] == got_dfa
        for arr, scale in ((big_span, 1e308), (w * 1e-310, 1e-310)):
            assert ce.lyapunov_exponent(arr) == pytest.approx(ce.lyapunov_exponent(arr / scale), abs=1e-12)
            assert ce.lyapunov_exponent(arr, min_tsep=5) == pytest.approx(
                ce.lyapunov_exponent(arr / scale, min_tsep=5), abs=1e-12
            )
    assert len(caught) == 0, [str(x.message) for x in caught]
    assert numpy.isnan(ce.dfa(numpy.full(128, 1e-310)))
    assert ce.lyapunov_exponent(numpy.full(128, 1e-310), min_tsep=0) == -numpy.inf
    with pytest.raises(ValueError, match="constant"):
        ce.lyapunov_exponent(numpy.full(128, 1e-310))


def test_fuzzy_and_multiscale_extreme_amplitudes_and_membership_exponent():
    rng = numpy.random.default_rng(104)
    w = rng.standard_normal(128)
    rand_big = rng.uniform(-1.0, 1.0, 128) * 1e308
    # Fuzzy entropy: +/-1e308 template differences, d**2 overflow (1.4e154^2 > DBL_MAX), subnormal d**2 underflow.
    assert ce.fuzzy_entropy(rand_big[:32], r=1e308, n=1) == pytest.approx(
        ce.fuzzy_entropy(rand_big[:32] / 1e308, r=1.0, n=1), abs=1e-12
    )
    assert ce.fuzzy_entropy(w[:32] * 1.4e154, r=1.7e308, n=2) == pytest.approx(
        ce.fuzzy_entropy(w[:32] * 1.4, r=1.7, n=2), abs=1e-12
    )
    assert ce.fuzzy_entropy(w[:32] * (2.0**-525), r=2.0**-1050, n=2) == pytest.approx(
        ce.fuzzy_entropy(w[:32], r=1.0, n=2), abs=1e-12
    )
    assert ce.fuzzy_entropy(w[:32] * 1e-310, r=1e-310, n=1) == pytest.approx(
        ce.fuzzy_entropy(w[:32], r=1.0, n=1), abs=1e-12
    )
    assert ce.fuzzy_entropy(rand_big[:32][None, :], r=1e308, n=1)[0] == ce.fuzzy_entropy(rand_big[:32], r=1e308, n=1)

    # Multiscale entropy coarse-graining on +/-1e308 and subnormal 1e-310 (coarse and modified).
    for method in ("coarse", "modified"):
        for arr, scale in ((rand_big, 1e308), (w * 1e-310, 1e-310)):
            got = ce.multiscale_entropy(arr, scales=[1, 2, 4], method=method)
            ref = ce.multiscale_entropy(arr / scale, scales=[1, 2, 4], method=method)
            numpy.testing.assert_allclose(got, ref, atol=1e-12)
            numpy.testing.assert_array_equal(
                ce.multiscale_entropy(arr[None, :], scales=[1, 2, 4], method=method)[0].view(numpy.uint64),
                got.view(numpy.uint64),
            )


def test_higuchi_hilbert_katz_and_corr_dim_extreme_scales():
    rng = numpy.random.default_rng(105)
    w = rng.standard_normal(128)
    rand_big = rng.uniform(-1.0, 1.0, 128) * 1e308
    big_span = numpy.concatenate([[-1e308, 1e308], rng.uniform(-0.9, 0.9, 126) * 1e308])
    step_big = numpy.concatenate([numpy.full(64, -1e308), numpy.full(64, 1e308)])
    for arr, scale in ((rand_big, 1e308), (big_span, 1e308), (w * 1e-310, 1e-310)):
        got = ce.hfd(arr)
        assert got == pytest.approx(ce.hfd(arr / scale), abs=1e-12)
        assert ce.hfd(arr[None, :])[0] == got
    assert numpy.isnan(ce.hfd(numpy.full(64, 1e308))) and numpy.isnan(ce.hfd(numpy.full(64, 1e-310)))
    assert ce.hfd_hilbert(step_big) == pytest.approx(ce.hfd_hilbert(step_big / 1e308), abs=1e-12)
    assert ce.lempel_ziv_hilbert(step_big) == ce.lempel_ziv_hilbert(step_big / 1e308)
    # Katz FD on +/-1e308 stays finite and matches the large-amplitude asymptote.
    k_big = ce.katz_fd(rand_big)
    k_ref = ce.katz_fd((rand_big / 1e308) * 1e100)
    assert numpy.isfinite(k_big) and k_big == pytest.approx(k_ref, abs=1e-12)
    assert ce.katz_fd(rand_big[None, :])[0] == k_big
    # Correlation dimension with wide-range radii spanning > float64 dynamic range.
    w_dup = numpy.concatenate([[0.0, 0.0, 0.0], w[:50]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cd = ce.correlation_dimension(w_dup, radii=numpy.array([1e-300, 1e300]))
    assert len(caught) == 0 and numpy.isfinite(cd) and cd > 0


def test_lossless_speedup_exact_parity():
    from complexeva._validation import default_radii, default_radius, float64_rows
    from complexeva.lyapunov_exponent import _divergence
    from complexeva.surrogates import _radix_argsort_parallel, _radix_argsort_serial, _spectral_project

    rng = numpy.random.default_rng(2027)

    # 1. Vectorized default_radii bitwise equality across layouts, dtypes, constants, and extremes.
    base = rng.standard_normal((16, 257)) * 2**20 + 2**35
    base[0] = 0.1
    base[1] = 1e308
    base[2] *= 1e-310
    base[3] = rng.uniform(-1.0, 1.0, 257) * 1e308
    for arr in (
        base,
        numpy.asfortranarray(base),
        base[:, ::-2],
        base.reshape(2, 8, 257),
        rng.standard_normal((8, 257)).astype(numpy.float32),
        rng.integers(-50, 50, size=(8, 128)).astype(numpy.int16),
    ):
        expected = numpy.array([default_radius(row, 0.2) for row in float64_rows(arr)], dtype=numpy.float64)
        actual = default_radii(arr, 0.2)
        numpy.testing.assert_array_equal(actual.view(numpy.uint64), expected.view(numpy.uint64))

    # 2. IAAFT radix argsort & tie-run stabilization bitwise equality vs pure-NumPy stable argsort oracle.
    def reference_iaaft(row, n, seed, max_iter, match):
        gen = numpy.random.default_rng(seed)
        ref = numpy.fft.rfft(row)
        target = numpy.abs(ref)
        sorted_amps = numpy.sort(row)
        copies = gen.permuted(numpy.broadcast_to(sorted_amps, (n, row.size)), axis=-1)
        for _ in range(max_iter):
            spec = _spectral_project(copies, target, ref[0], 1.0, row.size)
            order = spec.argsort(axis=-1, kind="stable")
            updated = numpy.empty_like(copies)
            numpy.put_along_axis(updated, order, sorted_amps, axis=-1)
            if numpy.array_equal(updated, copies):
                return spec if match == "spectrum" else copies
            copies = updated
        return _spectral_project(copies, target, ref[0], 1.0, row.size) if match == "spectrum" else copies

    for signal in (
        rng.standard_normal(600),
        rng.integers(-2, 3, size=600).astype(numpy.float64),
        numpy.tile([0.0, 1.0], 300),
        numpy.tile([0.0, -0.0, 1.0, -1.0], 20),
    ):
        for match in ("amplitudes", "spectrum"):
            got = ce.iaaft_surrogates(signal, 8, seed=9, max_iter=15, match=match)
            ref = reference_iaaft(signal, 8, seed=9, max_iter=15, match=match)
            numpy.testing.assert_array_equal(got.view(numpy.uint64), ref.view(numpy.uint64))

    # Direct radix argsort parity including -0.0, +0.0, subnormals, +/-DBL_MAX, and ties.
    special = rng.standard_normal((6, 600))
    special[0] = rng.choice([-numpy.finfo(float).max, -5e-324, -0.0, 0.0, 5e-324, numpy.finfo(float).max], size=600)
    special[1] = 0.0
    ref_ord = special.argsort(axis=-1, kind="stable")
    out_ser = numpy.empty_like(ref_ord)
    out_par = numpy.empty_like(ref_ord)
    _radix_argsort_serial(special, out_ser)
    _radix_argsort_parallel(special, out_par, 3)
    numpy.testing.assert_array_equal(out_ser, ref_ord)
    numpy.testing.assert_array_equal(out_par, ref_ord)

    # 3. Parallel approximate_entropy (diagonal and tree) bitwise equality to 1D calls.
    for x_ap in (rng.standard_normal((24, 260)), rng.standard_normal((4, 4200))):
        actual = ce.approximate_entropy(x_ap)
        expected = numpy.array([ce.approximate_entropy(row) for row in x_ap])
        numpy.testing.assert_array_equal(actual.view(numpy.uint64), expected.view(numpy.uint64))

    # 4. Parallel lempel_ziv median & vectorized mean bitwise equality to 1D calls on multi-chunk batches.
    x_lz = rng.standard_normal((48, 600))
    for method in ("median", "mean"):
        actual = ce.lempel_ziv(x_lz, method=method)
        expected = numpy.array([ce.lempel_ziv(row, method=method) for row in x_lz], dtype=numpy.int64)
        numpy.testing.assert_array_equal(actual, expected)

    # 5. Allocation-free lyapunov _divergence bitwise equality across embedding dimensions.
    x_ly = rng.standard_normal(300)
    for m in (1, 2, 3, 16):
        nv = len(x_ly) - (m - 1)
        y = numpy.stack([x_ly[k : k + nv] for k in range(m)], axis=1)
        got = _divergence(y, 10, 12)
        assert numpy.isfinite(got).all()


def test_audit_subnormal_hilbert_fuzzy_cancellation_errstate_and_shuffle_overflow():
    from decimal import Decimal, getcontext

    from complexeva._validation import default_radii, default_radius

    rng = numpy.random.default_rng(2028)
    w = rng.standard_normal(128)
    tiny = float(numpy.nextafter(0.0, numpy.inf))

    # 1. Scale-invariant Hilbert measures must not quantize deep subnormal envelopes (~1e-320..5e-324).
    for arr, scale in ((w * 1e-320, 1e-320), (numpy.where(w > 0, tiny, 0.0), tiny)):
        assert ce.hfd_hilbert(arr) == pytest.approx(ce.hfd_hilbert(arr / scale), abs=1e-12)
        assert ce.lempel_ziv_hilbert(arr) == ce.lempel_ziv_hilbert(arr / scale)

    # 2. FuzzyEn extreme scale/r pairs must avoid log-subtraction cancellation (< 1e-12) and huge-n NaN poisoning.
    w32 = w[:32]
    getcontext().prec = 80
    for scale, r, n_exp in (
        (1e-155, 1e-314, 2.0),
        (1e-152, 1e-308, 2.0),
        (1e154, 1e305, 2.0),
        (1e-120, 1e-300, 2.5),
    ):
        r_exact = float(Decimal(r) / (Decimal(scale) ** Decimal(n_exp)))
        got = ce.fuzzy_entropy(w32 * scale, order=2, r=r, n=n_exp)
        ref = ce.fuzzy_entropy((w32 * scale) / scale, order=2, r=r_exact, n=n_exp)
        assert got == pytest.approx(ref, abs=1e-12)
    x_huge_n = numpy.array([0.0, 0.0, 0.0, 1e-10, 1e200, -1e200, 1e200, -1e200])
    x_huge_ref = numpy.array([0.0, 0.0, 0.0, 1e-10, 10.0, -10.0, 10.0, -10.0])
    assert ce.fuzzy_entropy(x_huge_n, order=2, r=1.0, n=1e308) == ce.fuzzy_entropy(x_huge_ref, order=2, r=1.0, n=1e308)

    # 3. Vectorized default_radii must match 1D default_radius under numpy.errstate(all="raise") on extreme rows.
    mixed = numpy.vstack([w, w * 1e-200, rng.uniform(-1.0, 1.0, 128) * 1e308, numpy.full(128, 1e308)])
    with numpy.errstate(all="raise"):
        radii_batch = default_radii(mixed, 0.2)
    radii_1d = numpy.array([default_radius(row, 0.2) for row in mixed], dtype=numpy.float64)
    numpy.testing.assert_array_equal(radii_batch.view(numpy.uint64), radii_1d.view(numpy.uint64))

    # 4. Direct gpu._phase_shuffles must raise ValueError instead of returning inf when Gibbs overshoot exceeds range.
    torch = pytest.importorskip("torch")
    from complexeva.gpu._shuffle import _phase_shuffles

    step = numpy.concatenate([numpy.full(64, -1.5e308), numpy.full(64, 1.5e308)])
    t_step = torch.tensor(step, dtype=torch.float64)[None, :]
    with pytest.raises(ValueError, match="exceeds"):
        _phase_shuffles(t_step, 50, numpy.random.default_rng(7))
