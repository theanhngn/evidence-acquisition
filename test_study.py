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
