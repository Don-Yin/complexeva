# changelog

## 0.7.2 (2026-12-25)

- Lossless speedups (exact float64 bit-parity verified across all 2,742 tests):
  - `iaaft_surrogates`: stable `O(n)` 11-bit LSB radix argsort (parallel/serial, canonical `-0.0/+0.0`) with `O(L log L)` tie-run fallback (`3.4–28.9x` faster across continuous and tied signals).
  - `approximate_entropy`: parallel batch execution bounded by the 12 MiB dual-tree workspace budget (`6.1–7.3x` faster on batches).
  - `sample_entropy`, `approximate_entropy`, `fuzzy_entropy`, and `multiscale_entropy`: shared cache-chunked vectorized `default_radii` (`6.2x` faster batch tolerances).
  - `lempel_ziv`: parallel buffer-reusing `_median_thresholds` (`6.3x` faster; `3.2x` end-to-end batch median) and chunked vectorized `_batch_means` (`1.7x` faster).
  - `lyapunov_exponent`: allocation-free scalar `_divergence` inner loop (`2.0x` faster).
- Numerical hardening and GPU/MPS fixes across 16 modules:
  - `lempel_ziv`: overflow-safe exact IEEE-754 midpoint in `_row_median` (restoring exact 1D-vs-batch parity on `±1e308`), magnitude-scaled `_safe_mean` fallback, and warning-free `vector[1:] > vector[:-1]` diff binarization.
  - `gpu.hfd` and `gpu.spectrum_shuffle_test`: normalize CPU `float64` tensors in `float64` before `float32` MPS transfer, factor extreme pre-scale/unit-scale products cleanly, guard `tolerance == 0.0` and `±1e308` subtraction overflows, and fail loudly on step-wave `_phase_shuffles` dtype overflow.
  - `fuzzy_entropy`: `frexp`/`ldexp` rescaling eliminates log-cancellation error (`9.15e-12` to `2.84e-13`) and huge-`n` `NaN` poisoning while preserving a branch-free fast path (`1.05x` faster than `0.7.1`).
  - `_hilbert` (`hfd_hilbert`, `lempel_ziv_hilbert`): keep unit-scaled envelope under `allow_unit_scale=True` to avoid deep-subnormal (`5e-324`) mantissa quantization and `1e308` Gibbs overshoot overflow.
  - `hjorth`, `dfa`, `higuchi`, `katz_petrosian`, `lyapunov_exponent`, `multiscale_entropy`, `correlation_dimension`, and `_validation`: fix remaining `±1e308` / subnormal (`1e-310`–`5e-324`) overflows, underflows, and `errstate(all="raise")` issues.

## 0.7.1 (2026-12-25)

- Faster, leaner `iaaft_surrogates` and `surrogate_test(..., method="iaaft")` (`2.6–3.0x` faster on fMRI/EEG batches and `1.35x` lower peak memory at `N = 10,000`, with identical `amplitudes` output bit for bit and `<= 2e-15` parity for `match="spectrum"`):
  - Replaces `numpy.exp(1j * numpy.angle(...))` trig calls with an in-place Numba phase scaler that preserves subnormal and extreme-scale safety.
  - Retires each surrogate copy as soon as it converges and compacts active copies in-place instead of iterating the whole batch until the last copy finishes.
  - Uses `quicksort` plus an `O(N)` tie-stabilization pass inside Numba to match `kind="stable"` tie semantics exactly.

## 0.7.0 (2026-12-25)

- New CPU surrogate API: `phase_randomized_surrogates`, `iaaft_surrogates`, `surrogate_test`, and `SurrogateTestResult`.
  - `phase_randomized_surrogates(..., shared_phases=True)` applies shared interior phase shifts across batch channels (Prichard & Theiler 1994), preserving pairwise cross-spectra and linear correlations.
  - `iaaft_surrogates(..., match="spectrum")` and `surrogate_test(..., match="spectrum")` end IAAFT on the exact Fourier-magnitude projection (preventing stopband power leakage on narrowband signals such as `0.01–0.10 Hz` fMRI).
  - Fixed subnormal complex division overflow in IAAFT that could collapse surrogates to `numpy.sort(x)`, and fixed `(+inf) + (-inf)` finite-sum mean cancellation in `surrogate_test`.
- New optional PyTorch backend (`pip install 'complexeva[gpu]'`): `gpu.hfd` and `gpu.spectrum_shuffle_test`.
  - Centers and unit-scales non-constant rows in `float64` before GPU/Metal transfer and preserves constant rows exactly, preventing DC-offset `float32` false-positive inflation on Apple Metal, constant-signal `p = 0.05` roundoff artifacts, and extreme-amplitude overflow/underflow.
- Numerical hardening across CPU measures:
  - `hilbert_envelope` (`hfd_hilbert`, `lempel_ziv_hilbert`) short-circuits constant signals and rescales extreme amplitudes, removing non-power-of-2 FFT roundoff ripple (`N = 140, 261`, etc.).
  - `svd_entropy` no longer walks its sliding Gram update across unembedded gaps when `order <= count < delay`.
  - `dfa` skips residual passes on exact piecewise-linear windows (preventing `~1e-18` roundoff noise from corrupting slopes) and rescales extreme amplitudes.
  - `lyapunov_exponent` rejects constant signals across all lengths in `_mean_period`, never leaves `-1` neighbour indices on distance overflow, and rescales extreme amplitudes.
  - `correlation_dimension` fits slopes with shifted `log1p` centred OLS instead of uncentred `numpy.polyfit`.
  - `default_radius`, `approximate_entropy`, `fuzzy_entropy`, `multiscale_entropy`, `hjorth`, `katz_fd`, and `lempel_ziv` guard against extreme-amplitude (`1e-200`, `1e200`–`1e308`) underflow/overflow; `multiscale_entropy` rejects `bool` elements inside sequence `scales`.

## 0.6.2 (2026-11-01)

- `sample_entropy` returns NaN for a constant signal whose float standard deviation is not exactly zero (for example `numpy.full(100, 0.1)`), as documented; it returned -0.0 or raised before.
- Simpler internals: dead tree-counting code removed and shared constants given one home; `sample_entropy` and `multiscale_entropy` are about 10% faster at N = 100k.

## 0.6.1 (2026-10-31)

- `multiscale_entropy(x, method="modified")` computes modified multiscale entropy (Wu et al. 2013). It follows the paper's equations; NeuroKit2 and EntropyHub use other conventions, so their raw values differ.
- Faster `sample_entropy` and `multiscale_entropy`: one search tree counts both template lengths (100k SampEn 1.24x faster, 10% lower peak), and `multiscale_entropy` batches run in parallel (2-9x faster). Outputs are unchanged bit for bit.

## 0.6.0 (2026-10-31)

- New measures, each batched like the others and checked against every package that implements it: `approximate_entropy`, `multiscale_entropy`, `fuzzy_entropy`, `katz_fd`, `petrosian_fd`, `hjorth`, `spectral_entropy`, `svd_entropy`, `correlation_dimension`.
- `katz_fd` follows Katz 1988 and measures distances on (time, amplitude) points; antropy, NeuroKit2 and MNE-Features use amplitude only, so their values differ.

## 0.5.0 (2026-10-31)

- Breaking: every measure names its signal argument `x`. It was `X` in `hfd` and `hfd_hilbert`, `time_series` in `lempel_ziv` and `lempel_ziv_hilbert`, and `data` in `lyapunov_exponent` and `compression_complexity`; positional calls are unaffected.

## 0.4.1 (2026-10-30)

- `hfd`, `dfa`, `permutation_entropy`, `sample_entropy` and numeric `lempel_ziv` accept a batch with time on the last axis, e.g. (channels, time), and return one value per signal, identical bit for bit to the 1D call. `hfd_hilbert`, `lempel_ziv_hilbert`, string input, `lyapunov_exponent` and `compression_complexity` stay 1D.
- `dfa` fits its slope with a centred two-pass least squares in compiled code instead of `numpy.polyfit`; against a 60-digit reference the worst error falls from 1.6e-9 to 3.0e-11.
- `permutation_entropy` (orders 2-7) computes entropy in compiled code; values may change in the last bits (at most 5e-14).
- Every memory layout gives the same result; batches are processed row by row without copying the whole input.
- Leaner: a batch call uses less peak heap than a loop of antropy calls, on every measure and shape benchmarked. `dfa` no longer stores the profile; `sample_entropy` uses int32 tree indices and caps concurrent trees at 12 MiB; `lempel_ziv` uses a packed-bit occurrence index instead of a suffix automaton (about 4x less peak memory per signal at N = 100k; worst-case time is no longer linear); `hfd` and `permutation_entropy` batches run serially.

## 0.4.0 (2026-10-29)

- Added type hints, a PEP 561 `py.typed` marker, and complete parameter/return docstrings for the existing measures.
- Replaced assertion-based input checks with `ValueError` messages naming invalid shapes or values; numeric measures validate finite real 1D input, and Lempel-Ziv rejects nonbinary strings and unknown numeric binarization methods.
- float32/integer inputs are now computed in float64; results can differ in the last digits. `compression_complexity` is exempt and preserves the original dtype and bytes.
- `lyapunov_exponent` validates embedding, trajectory, fitting and sampling parameters; constant signals require an explicit `min_tsep` rather than failing during the default period estimate.
- `compression_complexity` now rejects non-1D arrays and empty byte representations with informative `ValueError` messages; NaN and infinity remain valid raw-byte input.

- Added `sample_entropy(x, order=2, tolerance=None)`: sample entropy in nats, with strict Chebyshev matches, no self-matches and default tolerance 0.2 × population standard deviation.
- Added `permutation_entropy(x, order=3, delay=1, normalize=False)`: ordinal-pattern entropy in bits, optional normalization by log2(order!), and deterministic temporal ordering for ties.
- Added `dfa(x, nvals=None)`: DFA-1 scaling exponent with non-overlapping windows, linear detrending and configurable window sizes.
- New measures are exported at the top level and have known-answer tests checked against antropy/nolds; neither reference package is a dependency.

- Faster, with unchanged results: `lempel_ziv` counts with a suffix automaton in linear time (N = 100000: about 1.7 s to 5 ms for the core count; identical integers); `lyapunov_exponent` computes neighbour distances without temporary arrays (about 28x at N = 20000; identical output); `hfd` fits its slope natively instead of with `lstsq` (about 3x at N = 300; differences below 1e-14); `permutation_entropy` counts ordinal patterns in a fixed histogram for orders up to 7 (about 450x at N = 100000); `sample_entropy` counts template matches with an exact dual tree on long series (N = 100000: about 8.8 s to 0.26 s); `lyapunov_exponent` prunes its exact neighbour search by sorting (N = 100000: about 9 s to 0.09 s); `dfa` and `hfd_hilbert` allocate less (1.2-1.9x faster).
- Further speed and memory work: `dfa` fits every window size in one compiled kernel (N = 1000: about 105 to 48 µs); `sample_entropy` counts without branches (N = 100000: about 263 to 144 ms); `lyapunov_exponent` skips blocks inside the Theiler window, so trending series are no longer quadratic (noisy line, N = 100000: 2.5 s to 0.15 s); `lempel_ziv` uses about 32 instead of 80 MB per million samples and rejects series of 2**30 samples or more. `dfa` now matches an exact reference to within κ ulp instead of reproducing NumPy's summation order; slopes on ill-conditioned adjacent window sizes can differ from 0.3.x by up to about 1e-10.
- Faster start: Numba kernels are cached on disk and `scipy.signal` is no longer imported (import 0.56 to 0.20 s). Read-only installs should set `NUMBA_CACHE_DIR`.

## 0.3.0 (2026-10-28)

Numerical results of three measures change. To reproduce earlier results, pin `complexeva==0.2.3`.

- Breaking: measures are imported from the top level (`from complexeva import hfd`); `complexeva.sequence` is removed.
- Breaking: removed unexported helpers (`hfd_hilbert_envelope/transform/frequency`, `lempel_ziv_hilbert_envelope/transform/frequency`, `time_series_to_binary`) and the unused `**kwargs` of `lempel_ziv`.

- `hfd`, `hfd_hilbert`: default `k_max` is now 10 (was 64), which gives lower error and better discrimination on series of a few hundred points.
- `hfd`: raises `ValueError` when `k_max` is outside 2 to len(X) // 2 (previously `ZeroDivisionError` or NaN on short series).
- `hfd`: now returns the standard Higuchi fractal dimension D; 0.2.3 returned D - 1 (missing `/k` in L_m(k)) and skipped the last increment of each subsequence.
- `lempel_ziv`: now counts the final unfinished component as in Kaspar & Schuster (1987); 0.2.3 undercounted by 1 on most inputs. New `normalize=True` option returns c*log2(n)/n.
- `lyapunov_exponent`: rewritten as the Rosenstein et al. (1993) largest Lyapunov exponent with a Theiler window; 0.2.3 averaged one-step log distances and depended on signal amplitude. New options `min_tsep`, `trajectory_len`, `fit_offset`.
