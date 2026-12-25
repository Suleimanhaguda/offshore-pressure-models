"""Checks on small invented examples. No well records are needed."""

import unittest

import numpy as np

from prepare import MPA_PER_PSI, METRES_PER_FOOT, field_fold, profile
from reproduce import ordered, summary


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.stations = [
            [0, 0, [98, 102]],
            [510, 500, [243, 245, 251]],
            [790, 700, [380]],
            [880, 800, [412]],
            [1200, 1000, [460]],
        ]

    def test_medians_depths_and_tie(self):
        data, extra, later, y = profile(self.stations, False)
        self.assertEqual(data["steps"], [[500, 245]])
        self.assertEqual(extra, [[510, 3, 243, 251]])
        self.assertAlmostEqual(data["surface"], 100 * MPA_PER_PSI)
        self.assertAlmostEqual(data["depth"], 1000 * METRES_PER_FOOT)
        self.assertEqual(later["count"], 2)
        self.assertEqual(later["normal"], later["shallower"])
        self.assertAlmostEqual(later["deeper"][0], 800 * METRES_PER_FOOT)
        self.assertAlmostEqual(y, 460 * MPA_PER_PSI)

    def test_target_does_not_enter_inputs(self):
        old = profile(self.stations, True)
        self.stations[-1][2] = [720]
        new = profile(self.stations, True)
        self.assertEqual(new[:3], old[:3])
        self.assertNotEqual(new[3], old[3])

    def test_missing_measurements(self):
        before = self.stations[:2] + self.stations[-1:]
        later = profile(before, False)[2]
        self.assertEqual(later["count"], 0)
        self.assertEqual(later["normal"], [0, 0])

    def test_reject_conflicting_endpoints(self):
        self.stations[0][2] = [91, 150]
        with self.assertRaises(ValueError):
            profile(self.stations, False)

    def test_keys(self):
        rows = [{"survey": "a"}, {"survey": "b"}]
        self.assertEqual(ordered(rows, ["b", "a"]), list(reversed(rows)))
        for invalid in ([rows[0], rows[0]], rows[:1]):
            with self.assertRaises(ValueError):
                ordered(invalid, ["a", "b"])

    def test_field_groups_stay_together(self):
        labels = ["delta", "east", "delta", "west", "east"]
        groups = list(map(field_fold, labels))
        self.assertEqual(groups[0], groups[2])
        self.assertEqual(groups[1], groups[4])
        self.assertTrue(all(0 <= j < 5 for j in groups))

    def test_accuracy(self):
        n, mae, mape, r2, within = summary(
            np.array([10.0, 20.0]), np.array([9.0, 23.0])
        )
        self.assertEqual(n, 2)
        np.testing.assert_allclose([mae, mape, r2, within], [2, 12.5, 0.8, 50])


if __name__ == "__main__":
    unittest.main()
