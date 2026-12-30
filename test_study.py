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
