# ANTs-inspired MRS registration (research prototype)

## Install and run

Python 3.10+, NumPy, SciPy; matplotlib is optional for the demonstration.

```bash
pip install numpy scipy matplotlib
python -m unittest -v
python demo.py
```

## Usage

```python
from mrs_registration import MRS_build_template, MRS_registration

# Complex coil-combined FIDs: shape (N, points), same acquisition grid.
# Example: 2000 Hz spectral width => dwell_time=0.0005 seconds.
result = MRS_build_template(
    fids, dwell_time=0.0005,
    max_frequency_hz=50, fit_duration_s=0.2,
    n_iterations=8, n_jobs=4,
)
template = result.template
aligned = result.aligned
frequency_corrections_hz = result.frequency_hz
phase_corrections_deg = result.phase_deg
qc_weights = result.weights

# Register new data against the fixed template (no updating the template).
reg = MRS_registration(new_fid, template, dwell_time=0.0005)
corrected_fid = reg.aligned
print(reg.frequency_hz, reg.phase_deg, reg.similarity, reg.at_bound)
```

For complex frequency-domain data use `domain='spectrum'` in both functions. The exact convention is `spectrum = fftshift(fft(fid))`; undo a reversed ppm display, conjugation or alternative FFT convention before calling. Spectrum input must include all complex samples on the common native grid. Magnitude-only or real-only spectra are rejected. Do not pass zero-filled spectra with inconsistent time-domain length/dwell conventions. Output uses the same domain as input. Input FIDs are never mutated.

## Method and decisions

- Global frequency and zero-order phase correction: `fid * exp(1j*(2*pi*f*t + phi))`. Reported parameters are corrections applied, so injected +10 Hz / +20 degrees offsets are recovered as -10 Hz / -20 degrees against a calibrated reference.
- Complex normalized least squares is equivalent to maximizing `abs(sum(conj(moving) * reference * exp(-2j*pi*f*t)))` over frequency. Phase is the argument of that correlation. Normalization is only for estimation; corrected individual FIDs retain their original amplitude and sampling. A coarse zero-padded FFT search plus bounded scalar refinement of candidate peaks supplies fractional-Hz corrections without interpolating the input.
- Seed: median-proximal smoothed magnitude spectrum; smoothing is only for initialization. The template is an equal-energy, robustly weighted complex average. It is rescaled to median input fit-window energy (L2 norm), not an absolute concentration standard.
- Parallel workers within each iteration align the ORIGINAL inputs to the same frozen reference. Robust one-sided Tukey-type weights downweight residual outliers; a similarity floor and optional rejection of bound hits protect the average. No data are silently removed from the aligned output. If fewer than two spectra remain, template building stops with an error.
- Centering: subtract the weighted mean correction in Hz and circular mean phase correction from the averaged template. Phase recentering is skipped if the circular resultant is <0.2. Absolute chemical shift and absorptive phase are not identifiable without an external anchor. `center=False` removes recentering but does not make the initial template a fixed anchor. Use `MRS_registration()` against a calibrated reference for a fixed coordinate.
- Final pass: directly re-register original FIDs to the final template and recompute QC weights. For a nonconverged run these final diagnostic weights may differ from weights used in the last template update. `history` records the iteration changes, weight stabilization, bound hits, effective sample count, and recentering values.
- Default values (0.2-second fit, +/-50 Hz, 0.55 similarity floor, robust weight parameters) are adjustable prototype settings, not clinically validated thresholds. A frequency bound should accommodate the largest pairwise shift relative to the seed. Inspect suspicious solutions even without a bound flag.
- Threads are exposed as `n_jobs` (1 default, -1 all available). No speedup is guaranteed for small arrays; benchmark on target hardware.

## Output fields

Both functions return dataclasses. `aligned` has the input shape; `frequency_hz`, `phase_deg` (wrapped [-180,180)), `similarity`, `similarity_before`, `normalized_rmse`, and `at_bound` are scalar for single-spectrum registration or per-spectrum arrays for batches. `similarity` is the post-registration magnitude of unit-norm complex overlap, `similarity_before` is its real part before correction, and `normalized_rmse` is the L2 difference between normalized fit-window FIDs (equivalently RMSE normalized by reference RMS).

Template result also includes `template`, `weights` (normalized sum=1; zero denotes excluded from template), `history`, `converged`, `seed_index`, `template_scale`, and `phase_centered`. The latter indicates whether phase centering was applied in the last template update.

## Scientific limitations

This is not a reproduction of ANTs, rSR, or the Ma et al. DL method. It uses ANTs' general alternating register/average/recenter idea in a two-parameter transformation group. It does not correct first-order phase, eddy currents, baseline drift, linewidth differences, dynamic artifacts, motion-induced voxel changes, or water/lipid contamination. Use like-with-like acquisitions; register distinct editing states separately unless an explicit cross-state alignment procedure is validated. Strongly different spectral composition, low SNR, unremoved residual water/lipids or ambiguous peaks can yield incorrect corrections. QC weights may preferentially downweight biologically distinct spectra: examine group-wise distributions and do not use weighting as automatic biological exclusion. For predictive studies, estimate the template only from training subjects, then freeze it for validation/test data.

The test suite uses only synthetic MRS-like damped sinusoids and additive noise; it is not in vivo validation. The demonstration plot uses known simulated truth to remove the global gauge for display and scoring only. See `validation.txt` for executed tests.

## References

- Near et al. Frequency and phase drift correction of magnetic resonance spectroscopy data by spectral registration in the time domain. Magn Reson Med 2015;73:44-50. DOI: 10.1002/mrm.25094.
- Mikkelsen et al. Correcting frequency and phase offsets in MRS data using robust spectral registration. NMR Biomed 2020;33:e4368. DOI: 10.1002/nbm.4368.
- Ma et al. Magnetic Resonance Spectroscopy Spectral Registration Using Deep Learning. J Magn Reson Imaging 2024;59:964-975. DOI: 10.1002/jmri.28868.
- ANTsX. antsMultivariateTemplateConstruction2.sh: https://github.com/ANTsX/ANTs/blob/main/Scripts/antsMultivariateTemplateConstruction2.sh
