import unittest
import numpy as np

from modular_otoc.dynamics import PairSpectrum, top_curvature_share


class DynamicTests(unittest.TestCase):
    def test_quartet_and_precision(self):
        for p in [np.array([.1,.2,.3,.4]), np.array([.25+1e-11,.25,.25,.25-1e-11]),
                  np.array([1-3e-10,1e-10,1e-10,1e-10])]:
            sp = PairSpectrum.from_probabilities(p,1,2)
            delta = np.log(p[1])-np.log(p[0])+np.log(p[2])-np.log(p[3])
            np.testing.assert_allclose(sp.delta,delta,atol=6e-15)
            times = np.array([0.,1e-5,.2,-.2,10.])
            curves = sp.evaluate(times)
            for name,chi in [("C",sp.chi),("D",sp.chi_reg)]:
                f = curves[name]
                self.assertEqual(f[0],0)
                self.assertEqual(f[2],f[3])
                self.assertTrue(np.all((f>=0)&(f<=2+3e-15)))
                np.testing.assert_allclose(2*f[1]/times[1]**2,chi,rtol=2e-8,atol=1e-30)
            np.testing.assert_allclose(curves["raw"],sp.baseline*np.cos(times*delta),atol=3e-14)

    def test_nonmonotone_first_crossing(self):
        sp = PairSpectrum.from_probabilities([.1,.2,.3,.4],1,2)
        period = 2*np.pi/abs(sp.delta[0])
        # Both grid endpoints are zero. Chord certification must find the first lobe.
        ts = np.array([0.,period])
        lo,hi,status = sp.arrival(.5,"C",ts,sp.evaluate(ts)["C"])
        self.assertEqual(status,"bracket")
        self.assertLessEqual(lo,period/6)
        self.assertGreaterEqual(hi,period/6)

    def test_independent_factors(self):
        for p in [.0001,.2,.49999,.5]:
            q = np.array([1.0])
            for _ in range(6):
                q = np.concatenate([q*(1-p),q*p])
            spec = PairSpectrum.from_probabilities(q,1,8)
            self.assertLess(spec.chi,1e-25)
            self.assertAlmostEqual(spec.baseline,4*p*(1-p),13)
            self.assertAlmostEqual(spec.a_w,2*np.sqrt(p*(1-p)),13)
            np.testing.assert_allclose(spec.evaluate([.2,20.])["connected"],0,atol=4e-15)
        with self.assertRaises(ValueError):
            PairSpectrum.from_probabilities([1.,0.,0.,0.],1,2)
        self.assertAlmostEqual(top_curvature_share(np.array([1,10]),np.array([.995,.005])),
                               (.005+.005*100)/(.995+.005*100))
