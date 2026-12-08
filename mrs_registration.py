"""ANTs-inspired groupwise MRS frequency/zero-order phase registration.

Dependencies: numpy, scipy. Input: complex, coil-combined FIDs, or complex
centered FFT spectra on one common sampling grid. No interpolation, amplitude
fitting, line broadening, or nonlinear spectral warping is applied to outputs.
All reported frequency and phase values are CORRECTIONS applied to the input.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import numpy as np
from scipy.fft import fft, ifft, fftshift, ifftshift, fftfreq, next_fast_len
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar


@dataclass
class RegistrationResult:
    aligned: np.ndarray
    frequency_hz: np.ndarray | float
    phase_deg: np.ndarray | float
    similarity: np.ndarray | float
    similarity_before: np.ndarray | float
    normalized_rmse: np.ndarray | float
    at_bound: np.ndarray | bool


@dataclass
class TemplateResult(RegistrationResult):
    template: np.ndarray
    weights: np.ndarray
    history: list[dict]
    converged: bool
    seed_index: int | None
    template_scale: float
    phase_centered: bool


def _as_fid(x, domain):
    x = np.asarray(x)
    if not np.iscomplexobj(x):
        raise ValueError('Input must be complex; magnitude/real-only spectra lose phase.')
    if x.ndim not in (1, 2) or x.shape[-1] < 8 or not np.all(np.isfinite(x)):
        raise ValueError('Expected finite complex array (points,) or (spectra, points), >=8 points.')
    x = x.astype(np.complex128, copy=False)
    if domain == 'fid':
        return x
    if domain == 'spectrum':
        return ifft(ifftshift(x, axes=-1), axis=-1)
    raise ValueError("domain must be 'fid' or 'spectrum'")


def _output(x, domain):
    return x if domain == 'fid' else fftshift(fft(x, axis=-1), axes=-1)


def _time(n, dwell_time, fit_duration_s, max_frequency_hz):
    if not np.isfinite(dwell_time) or dwell_time <= 0:
        raise ValueError('dwell_time must be positive seconds (1 / spectral width in Hz).')
    if not np.isfinite(max_frequency_hz) or not 0 < max_frequency_hz < .5 / dwell_time:
        raise ValueError('max_frequency_hz must be positive and below Nyquist.')
    if fit_duration_s is None:
        m = n
    else:
        if not np.isfinite(fit_duration_s) or fit_duration_s <= 0:
            raise ValueError('fit_duration_s must be positive or None.')
        m = min(n, int(np.ceil(fit_duration_s / dwell_time)))
    if m < 8:
        raise ValueError('Fit window must contain >=8 acquired points.')
    return np.arange(n) * dwell_time, m


def _norm(x, m):
    norms = np.linalg.norm(x[..., :m], axis=-1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= np.finfo(float).tiny):
        raise ValueError('Every FID must have nonzero finite energy in the fit window.')
    return norms


def _rotate(fid, t, freq, phase_rad):
    return fid * np.exp(1j * (2 * np.pi * freq * t + phase_rad))


def _wrap_deg(x):
    return (np.degrees(x) + 180.) % 360. - 180.


def _workers(n_jobs, n):
    if not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0 or n_jobs < -1:
        raise ValueError('n_jobs must be a positive integer or -1.')
    return min(n, (os.cpu_count() or 1) if n_jobs == -1 else n_jobs)


class _FrequencySearch:
    """Shared coarse FFT grid; continuous refinement gives sub-bin precision."""
    def __init__(self, t, m, bound):
        self.t = t[:m]
        self.m = m
        self.bound = bound
        dt = t[1] - t[0]
        step = min(1., 1. / (8 * self.t[-1]))
        self.nfft = next_fast_len(max(m, int(np.ceil(1 / (dt * step)))))
        f = fftfreq(self.nfft, dt)
        self.indices = np.flatnonzero((f > -bound) & (f < bound))
        self.indices = self.indices[np.argsort(f[self.indices])]
        self.grid = np.r_[-bound, f[self.indices], bound]

    def fit(self, moving, reference, t):
        # Normalize for parameter estimation only; return original amplitude.
        x, r = moving[:self.m], reference[:self.m]
        x = x / np.linalg.norm(x)
        r = r / np.linalg.norm(r)
        cross = np.conj(x) * r

        def corr(f):
            return np.sum(cross * np.exp(-2j * np.pi * f * self.t))

        grid = self.grid
        values = np.r_[abs(corr(grid[0])), abs(fft(cross, self.nfft)[self.indices]), abs(corr(grid[-1]))]
        # Consider both endpoints and up to 5 coarse local maxima. No frequency
        # interpolation of the actual spectrum occurs during correction.
        loc = np.flatnonzero((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])) + 1
        loc = loc[np.argsort(values[loc])[-5:]]
        # Always refine end intervals too (a maximum can be near a bound).
        candidates = [(float(values[0]), grid[0]), (float(values[-1]), grid[-1])]
        intervals = [(grid[0], grid[1]), (grid[-2], grid[-1])]
        for k in loc:
            candidates.append((float(values[k]), grid[k]))
            intervals.append((grid[k-1], grid[k+1]))
        for lo, hi in set(intervals):
            opt = minimize_scalar(lambda f: -abs(corr(f)), bounds=(lo, hi),
                                  method='bounded', options={'xatol': 1e-7})
            if opt.success:
                candidates.append((-float(opt.fun), float(opt.x)))
        _, freq = max(candidates, key=lambda v: v[0])
        c = corr(freq)
        phase = np.angle(c)
        sim = float(np.clip(abs(c), 0., 1.))
        before = float(np.clip(np.real(np.sum(cross)), -1., 1.))
        err = float(np.sqrt(max(0., 2. - 2. * sim)))
        at_bound = abs(freq) >= self.bound - max(1e-3, self.bound * 1e-5)
        return _rotate(moving, t, freq, phase), freq, _wrap_deg(phase), sim, before, err, bool(at_bound)


def _register_fids(moving, reference, t, search, n_jobs):
    _norm(moving, search.m)
    _norm(reference, search.m)
    def work(row):
        return search.fit(row, reference, t)
    workers = _workers(n_jobs, len(moving))
    if workers == 1:
        result = list(map(work, moving))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(work, moving))
    columns = [np.asarray(col) for col in zip(*result)]
    return RegistrationResult(*columns)


def MRS_registration(moving, reference, dwell_time, *, domain='fid',
                     max_frequency_hz=50., fit_duration_s=.2, n_jobs=1):
    """Align one or many complex FIDs/spectra to a fixed reference.

    moving: (points,) or (n_spectra, points); reference: (points,).
    dwell_time: seconds, e.g. 0.0005 for a 2000 Hz spectral width.
    domain: 'fid' or 'spectrum' = fftshift(fft(fid)), no ppm reversal.
    max_frequency_hz: symmetric bound on the CORRECTION to apply (Hz).
    fit_duration_s: first seconds used for estimation; None uses full FID.
    n_jobs: independent registrations; -1 uses all available CPUs (threads).

    Returns RegistrationResult. Scalar metrics for one input, arrays for batch.
    aligned = original * exp(i*(2*pi*frequency_hz*t + phase_deg*pi/180)).
    Similarity is the amplitude-normalized complex overlap after correction;
    normalized_rmse is the L2 distance between unit-norm fit-window FIDs.
    similarity_before is signed real normalized overlap, in [-1, 1].
    at_bound flags a potentially truncated search; inspect before use.
    """
    x = _as_fid(moving, domain)
    r = _as_fid(reference, domain)
    if r.ndim != 1 or r.shape[-1] != x.shape[-1]:
        raise ValueError('reference must be 1D and match the moving sample grid.')
    single = x.ndim == 1
    x = np.atleast_2d(x)
    if len(x) == 0:
        raise ValueError('No moving spectra.')
    t, m = _time(x.shape[-1], dwell_time, fit_duration_s, max_frequency_hz)
    reg = _register_fids(x, r, t, _FrequencySearch(t, m, max_frequency_hz), n_jobs)
    reg.aligned = _output(reg.aligned, domain)
    if single:
        return RegistrationResult(reg.aligned[0], float(reg.frequency_hz[0]),
            float(reg.phase_deg[0]), float(reg.similarity[0]), float(reg.similarity_before[0]),
            float(reg.normalized_rmse[0]), bool(reg.at_bound[0]))
    return reg


def _seed(x, m, dwell_time):
    # Phase-invariant, mildly shift-tolerant representative, not a complex mean
    # that may cancel when input phases are widely dispersed.
    mag = abs(fft(x[:, :m], axis=-1))
    sigma_bins = 8. * m * dwell_time  # smoothing only for seed selection
    mag = gaussian_filter1d(mag, sigma=max(.5, sigma_bins), axis=-1, mode='wrap')
    mag /= np.linalg.norm(mag, axis=1, keepdims=True)
    med = np.median(mag, axis=0)
    return int(np.argmin(np.linalg.norm(mag - med, axis=1)))


def _qc_weights(reg, robust, min_similarity, reject_at_bound):
    valid = (reg.similarity >= min_similarity)
    if reject_at_bound:
        valid &= ~reg.at_bound
    if np.count_nonzero(valid) < 2:
        raise RuntimeError('Fewer than two valid spectra; inspect artifacts, seed, fit window, and frequency bound.')
    w = valid.astype(float)
    if robust:
        err = reg.normalized_rmse[valid]
        med = np.median(err)
        mad = 1.4826 * np.median(abs(err - med))
        # Reject unusually large residuals; a floor avoids brittle zero-MAD weights.
        u = np.maximum(0., reg.normalized_rmse - med) / (4.685 * max(mad, .03))
        w *= np.maximum(0., 1. - u*u)**2
    if np.count_nonzero(w > 0) < 2:
        raise RuntimeError('Fewer than two spectra have positive template weights.')
    return w / np.sum(w)


def MRS_build_template(spectra, dwell_time, *, domain='fid', initial_template=None,
                       max_frequency_hz=50., fit_duration_s=.2, n_iterations=8,
                       tolerance=1e-4, robust=True, min_similarity=.55,
                       reject_at_bound=True, center=True, n_jobs=1):
    """Build an iterative, group-centered, complex spectral template.

    spectra: (n_spectra, n_points), >=2 spectra on identical sampling grid.
    initial_template: optional complex seed (same domain/grid), NOT a fixed
        absolute reference. Otherwise choose representative magnitude spectrum.
    n_iterations: max template updates. tolerance: relative complex FID change
        in the fit window, plus stabilization of normalized QC weights.
    robust: one-sided Tukey-type residual weights; min_similarity: hard QC floor.
    reject_at_bound: exclude bound hits from template averaging (still returned).
    center: remove weighted mean frequency correction and circular mean phase
        correction each iteration; skip phase centering if resultant <0.2.
    n_jobs: independent registration threads within each iteration.

    TemplateResult includes template, aligned originals, direct corrections to
    final template, final QC weights (sum=1), iteration history, convergence.
    Weights are diagnostic, not a claim of invalid biology. For cross-subject
    templates use comparable sequence/voxel/sampling and inspect residuals.
    Template averaging uses equal-energy normalized FIDs, then scales to median
    input fit-window norm. Returned individual spectra retain original amplitude.
    Absolute chemical shift and absorptive phase need a separate physical anchor.
    """
    raw = _as_fid(spectra, domain)
    if raw.ndim != 2 or raw.shape[0] < 2:
        raise ValueError('spectra must have shape (n_spectra >= 2, n_points).')
    if not isinstance(n_iterations, (int, np.integer)) or n_iterations < 1:
        raise ValueError('n_iterations must be a positive integer.')
    if not np.isfinite(tolerance) or tolerance <= 0 or not 0 <= min_similarity <= 1:
        raise ValueError('tolerance must be positive; min_similarity in [0,1].')
    t, m = _time(raw.shape[-1], dwell_time, fit_duration_s, max_frequency_hz)
    norms = _norm(raw, m)
    x = raw / norms[:, None]
    scale = float(np.median(norms))
    seed_index = None
    if initial_template is None:
        seed_index = _seed(x, m, dwell_time)
        ref = x[seed_index].copy()
    else:
        ref = _as_fid(initial_template, domain)
        if ref.shape != (raw.shape[-1],):
            raise ValueError('initial_template must be 1D and match the sampling grid.')
        ref = ref / _norm(ref, m)
    search = _FrequencySearch(t, m, max_frequency_hz)
    history = []
    converged = False
    previous_w = None
    phase_centered = False
    for k in range(n_iterations):
        # Always register original normalized FIDs to current reference.
        reg = _register_fids(x, ref, t, search, n_jobs)
        w = _qc_weights(reg, robust, min_similarity, reject_at_bound)
        average = np.sum(w[:, None] * reg.aligned, axis=0)
        f_mean = float(np.dot(w, reg.frequency_hz))
        phase_vector = np.dot(w, np.exp(1j * np.deg2rad(reg.phase_deg)))
        concentration = float(abs(phase_vector))
        phase_centered = bool(center and concentration >= .2)
        p_mean = float(np.angle(phase_vector)) if phase_centered else 0.
        if center:
            average = _rotate(average, t, -f_mean, -p_mean)
        ref_next = average / _norm(average, m)
        change = float(np.linalg.norm(ref_next[:m] - ref[:m]))
        weight_change = None if previous_w is None else float(np.sum(abs(w - previous_w)))
        history.append(dict(iteration=k+1, template_change=change, weight_change=weight_change,
            mean_similarity=float(np.dot(w, reg.similarity)), effective_n=float(1./np.sum(w*w)),
            included=int(np.count_nonzero(w)), bound_hits=int(np.count_nonzero(reg.at_bound)),
            frequency_recentering_hz=-f_mean if center else 0.,
            phase_recentering_deg=float(_wrap_deg(-p_mean)), phase_resultant=concentration,
            phase_centered=phase_centered))
        ref = ref_next
        if change < tolerance and weight_change is not None and weight_change < tolerance:
            converged = True
            break
        previous_w = w
    # Re-register ORIGINAL (unscaled) FIDs to the final template. These are
    # direct corrections, not sums of optimizer steps from different targets.
    final = _register_fids(raw, ref, t, search, n_jobs)
    w_final = _qc_weights(final, robust, min_similarity, reject_at_bound)
    return TemplateResult(aligned=_output(final.aligned, domain), frequency_hz=final.frequency_hz,
        phase_deg=final.phase_deg, similarity=final.similarity,
        similarity_before=final.similarity_before, normalized_rmse=final.normalized_rmse,
        at_bound=final.at_bound, template=_output(ref * scale, domain), weights=w_final,
        history=history, converged=converged, seed_index=seed_index, template_scale=scale,
        phase_centered=phase_centered)
