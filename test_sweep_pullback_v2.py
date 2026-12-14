import unittest
import pandas as pd
from skills.sweep_pullback_v2 import SweepConfig, entry_intents, features


def fixture(side=1):
    idx = pd.date_range("2025-01-01", periods=100, freq="15min", tz="UTC")
    d = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=10.), index=idx)
    d.iloc[96] = [100, 104, 100, 103, 30]
    d.iloc[97] = [102, 103, 101, 102.5, 10]
    if side == -1:
        d[["open", "close"]] = 200-d[["open", "close"]]
        hi, lo = d.high.copy(), d.low.copy()
        d["high"], d["low"] = 200-lo, 200-hi
    return d


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SweepConfig(use_trend=False)

    def test_long_and_short(self):
        for side in (1, -1):
            d = fixture(side)
            signals = list(entry_intents(d, self.cfg))
            self.assertEqual(len(signals), 1)
            s = signals[0]
            self.assertEqual(s["side"], side)
            self.assertEqual(s["signal_time"], d.index[98])
            self.assertGreater(side*(s["reference_price"]-s["stop"]), 0)
            self.assertAlmostEqual(side*(s["target"]-s["reference_price"]),
                                   2*side*(s["reference_price"]-s["stop"]))

    def test_no_breakout_bar_entry(self):
        self.assertEqual(list(entry_intents(fixture().iloc[:97], self.cfg)), [])

    def test_volume_rejection(self):
        d = fixture()
        d.iloc[96, 4] = 10
        self.assertEqual(list(entry_intents(d, self.cfg)), [])

    def test_trend_warmup(self):
        self.assertEqual(list(entry_intents(fixture())), [])

    def test_prefix_invariance(self):
        d = fixture()
        full = features(d, self.cfg)
        for n in (96, 97, 98, 99):
            pd.testing.assert_frame_equal(full.iloc[:n], features(d.iloc[:n], self.cfg),
                                          check_freq=False)

    def test_missing_bar(self):
        with self.assertRaises(ValueError):
            features(fixture().drop(fixture().index[10]), self.cfg)


if __name__ == "__main__":
    unittest.main()
