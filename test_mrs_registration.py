"""Deterministic synthetic validation; run: python -m unittest -v."""
import unittest
import numpy as np
from scipy.fft import fft, fftshift
from mrs_registration import MRS_registration, MRS_build_template


def wrap_deg(x):
    return (np.asarray(x) + 180) % 360 - 180


def simulate(seed=42, n=48):
    rng = np.random.default_rng(seed)
    dt = .0005
    t = np.arange(1024)*dt
    # Illustrative MRS-like lines, not a metabolite basis simulation.
    f = [-220, -85, -75, 0, 25, 120, 160]
    amp = [0.8, .22, .17, 1, .52, .3, .15]
    lw = [6, 12, 12, 7, 8, 14, 10]
    truth = sum(a*np.exp(-np.pi*l*t+2j*np.pi*p*t) for a,p,l in zip(amp,f,lw))
    offsets_f = rng.uniform(-20, 20, n)
    offsets_p = rng.uniform(-120, 120, n)
    scales = rng.uniform(.7, 1.3, n)
    noiseless = scales[:,None]*truth*np.exp(1j*(2*np.pi*offsets_f[:,None]*t+np.deg2rad(offsets_p[:,None])))
    x = noiseless + .04*(rng.normal(size=noiseless.shape)+1j*rng.normal(size=noiseless.shape))
    return x, truth, t, dt, offsets_f, offsets_p, scales


class TestRegistration(unittest.TestCase):
    def test_exact_sign_and_amplitude(self):
        _, truth, t, dt, *_ = simulate(n=2)
        x = 2.4*truth*np.exp(1j*(2*np.pi*17.321*t+np.deg2rad(153.2)))
        r = MRS_registration(x,truth,dt)
        self.assertAlmostEqual(r.frequency_hz,-17.321,places=4)
        self.assertAlmostEqual(r.phase_deg,-153.2,places=3)
        np.testing.assert_allclose(r.aligned,2.4*truth,atol=1e-6)
        np.testing.assert_allclose(abs(r.aligned),abs(x),atol=1e-12)
        self.assertFalse(r.at_bound)

    def test_domain_and_parallel(self):
        x, truth, _, dt, *_ = simulate(n=8)
        a = MRS_registration(x,truth,dt,n_jobs=1)
        b = MRS_registration(x,truth,dt,n_jobs=4)
        np.testing.assert_allclose(a.aligned,b.aligned,atol=1e-12)
        c = MRS_registration(fftshift(fft(x,axis=-1),axes=-1),fftshift(fft(truth)),dt,domain='spectrum',n_jobs=2)
        np.testing.assert_allclose(a.frequency_hz,c.frequency_hz,atol=1e-5)
        np.testing.assert_allclose(a.phase_deg,c.phase_deg,atol=1e-4)
        np.testing.assert_allclose(fftshift(fft(a.aligned,axis=-1),axes=-1),c.aligned,atol=1e-4)

    def test_noisy_reference(self):
        x,truth,_,dt,f,p,_ = simulate()
        r = MRS_registration(x,truth,dt,n_jobs=4)
        fe = np.sqrt(np.mean((r.frequency_hz+f)**2))
        pe = np.sqrt(np.mean(wrap_deg(r.phase_deg+p)**2))
        print(f'\nFixed reference frequency RMSE={fe:.5f} Hz, phase RMSE={pe:.5f} deg')
        self.assertLess(fe,.2)
        self.assertLess(pe,2.)

    def test_groupwise_and_outlier(self):
        x,truth,t,dt,f,p,_ = simulate()
        rng=np.random.default_rng(101)
        artifact = 2.5*np.exp(-np.pi*5*t+2j*np.pi*620*t) + .1*(rng.normal(size=t.shape)+1j*rng.normal(size=t.shape))
        data = np.vstack([x,artifact])
        g = MRS_build_template(data,dt,n_jobs=4,n_iterations=10)
        # Groupwise target has a free global gauge; evaluate after removing it.
        errf = g.frequency_hz[:-1]+f
        errp = np.deg2rad(g.phase_deg[:-1]+p)
        fe = np.sqrt(np.mean((errf-errf.mean())**2))
        pe = np.sqrt(np.mean(wrap_deg(np.rad2deg(errp-np.angle(np.mean(np.exp(1j*errp)))))**2))
        print(f'\nGroupwise gauge-adjusted frequency RMSE={fe:.5f} Hz, phase RMSE={pe:.5f} deg')
        print(f'Converged={g.converged}, iterations={len(g.history)}, outlier weight={g.weights[-1]:.5f}, median similarity={np.median(g.similarity[:-1]):.5f}')
        print(f'Weighted mean correction: {np.dot(g.weights,g.frequency_hz):.7f} Hz, {np.rad2deg(np.angle(np.dot(g.weights,np.exp(1j*np.deg2rad(g.phase_deg))))):.7f} deg')
        self.assertLess(fe,.2)
        self.assertLess(pe,2.)
        self.assertEqual(g.weights[-1],0.)
        self.assertTrue(g.converged)
        self.assertLess(abs(np.dot(g.weights,g.frequency_hz)),.01)
        np.testing.assert_allclose(abs(g.aligned),abs(data),atol=1e-12)
        direct = MRS_registration(data,g.template,dt,n_jobs=2)
        np.testing.assert_allclose(g.frequency_hz,direct.frequency_hz,atol=1e-5)
        np.testing.assert_allclose(g.phase_deg,direct.phase_deg,atol=1e-4)

    def test_wrap_and_bound(self):
        _,truth,t,dt,*_ = simulate(n=2)
        x = truth*np.exp(1j*(2*np.pi*12*t+np.deg2rad(179.5)))
        r = MRS_registration(x,truth,dt,max_frequency_hz=10)
        self.assertTrue(r.at_bound)
        self.assertAlmostEqual(r.frequency_hz,-10,places=4)
        r = MRS_registration(x,truth,dt,max_frequency_hz=30)
        self.assertLess(abs(wrap_deg(r.phase_deg+179.5)),1e-3)

    def test_validation(self):
        _,truth,_,dt,*_ = simulate(n=2)
        for bad in [truth.real, np.zeros_like(truth), truth*np.nan]:
            with self.assertRaises(ValueError): MRS_registration(bad,truth,dt)
        with self.assertRaises(ValueError): MRS_registration(truth,truth,0.)
        with self.assertRaises(ValueError): MRS_build_template(truth,dt)

if __name__ == '__main__':
    unittest.main(verbosity=2)
