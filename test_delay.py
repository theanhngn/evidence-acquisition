import unittest
import numpy as np
import pandas as pd
from delay import schedule, trial, SEEDS
from feedback import decisions


class TimingControl(unittest.TestCase):
    def test_hold_changes_only_availability(self):
        base, release = schedule(0, 'move')
        for delay in range(0, 901, 100):
            same, late = schedule(delay, 'hold')
            moved, now = schedule(delay, 'move')
            np.testing.assert_array_equal(base, same)
            np.testing.assert_array_equal(now, release)
            self.assertEqual(moved.sum(), 400)
            np.testing.assert_array_equal(late-release, delay*((release > 2000) & (release <= 2100)))
            self.assertTrue(moved[2000+delay:2100+delay].all())

    def test_unreleased_outcomes_cannot_affect_decisions(self):
        rng = np.random.default_rng(19)
        x = rng.random((4000,2))
        y = rng.random(4000) < .4
        mask, release = schedule(900, 'hold')
        original = decisions(x,y,mask,.25,release)
        y[2000:2100] ^= True
        other = decisions(x,y,mask,.25,release)
        np.testing.assert_array_equal(original[:3000],other[:3000])
        with self.assertRaises(ValueError):
            decisions(x,y,mask,.25,np.arange(len(x)))

    def test_replay(self):
        data = pd.DataFrame(r for seed in SEEDS for r in trial(seed))
        pd.testing.assert_frame_equal(data,pd.read_csv('delay.csv'),rtol=1e-7,atol=1e-9)
        ref = pd.read_csv('timing.csv').query("shift==2000 and policy=='periodic'")
        for _, g in data[data.delay==0].groupby('mode'):
            np.testing.assert_allclose(g.utility,ref.utility,atol=1e-9)
