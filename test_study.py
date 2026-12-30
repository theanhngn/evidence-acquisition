import unittest
import numpy as np
from study import evaluate, run


class Evidence(unittest.TestCase):
    def test_three_states(self):
        batch = np.zeros((3, 2)), np.arange(3), np.ones(3), np.zeros(3)
        m = evaluate(batch, np.ones(3, bool), .25)
        self.assertAlmostEqual(m['accuracy'], 2/3)
        self.assertAlmostEqual(m['unnecessary'], 2/3)
        self.assertAlmostEqual(m['abstain'], 1/3)

    def test_budget(self):
        for m in run(0):
            self.assertLessEqual(m['accuracy'] + m['abstain'], 1.000001)
            self.assertLessEqual(m['unnecessary'], m['calls'])
            if m['method'] == 'always':
                self.assertEqual(m['missed'], 0)


class Sweep(unittest.TestCase):
    def test_pairing(self):
        from sweep import sweep
        import pandas as pd
        d = pd.DataFrame(sweep(0)).pivot(index=['cost','reliability'], columns='policy')
        np.testing.assert_array_equal(d.calls.learned, d.calls.random)
        self.assertTrue((d.utility.max(axis=1) <= d.utility.oracle + 1e-12).all())
        self.assertTrue((d.utility.always.groupby(level=0).std() == 0).all())

    def test_audit(self):
        from sweep import audit
        x = np.zeros((500, 2))
        self.assertEqual(audit(x, np.zeros(400, bool), .25).sum(), 400)
        with self.assertRaises(ValueError):
            audit(x, np.zeros(500, bool), .25)


class Feedback(unittest.TestCase):
    def test_paid_and_past_only(self):
        from feedback import decisions
        rng = np.random.default_rng(3)
        x = rng.random((500, 2))
        pay = np.arange(500) % 4 == 0
        y = rng.random(500) < .4
        a = decisions(x, y, pay, .25)
        self.assertTrue(a[pay].all())
        y[~pay] ^= True
        np.testing.assert_array_equal(a, decisions(x, y, pay, .25))
        y[300:] ^= True
        np.testing.assert_array_equal(a[:300], decisions(x, y, pay, .25)[:300])

    def test_timing_pairing(self):
        from timing import trial, schedules
        import pandas as pd
        for mask in schedules(np.random.default_rng(0)).values():
            self.assertEqual(mask.sum(), 400)
        d = pd.DataFrame(trial(0, [2000])).set_index('policy')
        ref = pd.read_csv('feedback.csv').query("seed==0 and scenario=='late_shift'").set_index('policy')
        np.testing.assert_allclose(d.utility, ref.loc[d.index, 'utility'], atol=1e-12)
        self.assertTrue((d.loc[['periodic','scattered'],'calls'] >= .1).all())
