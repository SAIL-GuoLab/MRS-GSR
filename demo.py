"""Synthetic demonstration; run python demo.py (requires matplotlib)."""
from pathlib import Path
import numpy as np
from scipy.fft import fft, fftfreq, fftshift
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mrs_registration import MRS_registration, MRS_build_template
from test_mrs_registration import simulate, wrap_deg

x, truth, t, dt, f, p, _ = simulate()
g = MRS_build_template(x, dt, n_jobs=4)
fixed = MRS_registration(x, truth, dt, n_jobs=4)
# Only for visual comparison: map the population template to the known simulated
# truth. This physical anchor is not used during template building.
a = MRS_registration(g.template, truth, dt)
y = g.aligned * np.exp(1j*(2*np.pi*a.frequency_hz*t + np.deg2rad(a.phase_deg)))
freq = fftshift(fftfreq(len(t), dt))
spec = lambda z: fftshift(fft(z,axis=-1),axes=-1).real
fig, ax = plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
for axis, data, title in [(ax[0,0],x,'A  Before registration'),(ax[0,1],y,'B  After groupwise registration')]:
    axis.plot(freq,spec(data[:16]).T,alpha=.24,linewidth=.8)
    axis.plot(freq,spec(data.mean(axis=0)),color='black',lw=1.9,label='Complex average')
    axis.set(xlim=(250,-300),xlabel='Frequency (Hz; reversed display)',ylabel='Real signal (a.u.)',title=title)
    axis.legend(frameon=False,loc='upper left',fontsize=8)
# Evaluate relative corrections because the population coordinate is free.
fe = g.frequency_hz + f
phase_offset=np.angle(np.mean(np.exp(1j*np.deg2rad(g.phase_deg+p))))
predf = -g.frequency_hz + np.mean(fe)
predp = wrap_deg(-g.phase_deg+np.rad2deg(phase_offset))
for axis, actual, predicted, unit, title in [(ax[1,0],f,predf,'Hz','C  Frequency offset recovery'),(ax[1,1],p,predp,'degrees','D  Phase offset recovery')]:
    lim = [min(actual.min(),predicted.min()), max(actual.max(),predicted.max())]
    axis.scatter(actual,predicted,s=18,alpha=.8)
    axis.plot(lim,lim,'k--',lw=.8)
    axis.set(xlabel=f'Injected offset ({unit})',ylabel=f'Recovered offset ({unit})',title=title)
fig.suptitle('ANTs-inspired MRS registration | 48 simulated FIDs',fontweight='bold')
fig.savefig(Path(__file__).with_name('synthetic_validation.png'),dpi=220)
print('Saved synthetic_validation.png. Display in B and C-D uses the free global gauge; no real MRS data used.')
