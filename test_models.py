"""Small checks with artificial values only. Run with python -m unittest -v."""

import unittest

import numpy as np

from offshore_pressure import offshore, study
from offshore_pressure.base import G


class PressureTests(unittest.TestCase):
    def test_hydrostatic_pressure_and_local_gradient(self):
        pressure = 2.5
        density = 850.0
        target = 2000.0
        upper = [[z, pressure + z * G * density] for z in (250.0, 800.0)]
        x = offshore.features(dict(target=target, surface=pressure, upper=upper))[None, :]
        self.assertEqual(x.shape, (1, 59))
        self.assertAlmostEqual(
            offshore.pressure(x, [density])[0], pressure + G * target * density
        )
        self.assertAlmostEqual(x[0, 17], pressure + G * target * density)

    def test_density_bounds(self):
        np.testing.assert_allclose(offshore.bound([-15, 900, 1700]), [0, 900, 1500])

    def test_depth_effect_both_orders(self):
        result = study.depth_effect(18, 15, 17, 5, 11, 1000, 500)
        self.assertAlmostEqual(result["total"], 2.0)
        self.assertAlmostEqual(result["position_first"], 1.0)
        self.assertAlmostEqual(result["density_second"], 1.0)
        self.assertAlmostEqual(result["density_first"], 2.0)
        self.assertAlmostEqual(result["position_second"], 0.0)

    def test_unchanged_density_and_larger_error(self):
        change = study.depth_effect(17, 17, 18, 7, 13, 1000, 500)
        self.assertAlmostEqual(change["total"], -1.0)
        self.assertAlmostEqual(change["density_first"], 0.0)
        self.assertAlmostEqual(change["density_second"], 0.0)

    def test_invalid_column_height(self):
        with self.assertRaises(ValueError):
            study.depth_effect(18, 15, 17, 5, 11, 0, 500)

    def test_selection_direction_and_ties(self):
        ids = ["c", "b", "a"]
        pred = dict(expected_gain=[1, 2, 2], reliability=[0.45, 0.15, 0.9])
        np.testing.assert_array_equal(study.rank_wells(ids, pred, 2), [2, 1])
        np.testing.assert_array_equal(study.rank_wells(ids, pred, 2, "reliability"), [1, 0])
        self.assertEqual(len(study.rank_wells(ids, pred, 0)), 0)

    def test_selection_requires_complete_scores(self):
        with self.assertRaises(ValueError):
            study.rank_wells(["a", "b"], {"expected_gain": [0.5, np.nan]}, 1)
        with self.assertRaises(ValueError):
            study.rank_wells(["a", "a"], {"expected_gain": [1, 2]}, 1)

    def test_prevent_target_leakage(self):
        with self.assertRaises(ValueError):
            study.predict_regional({}, [dict(actual=12)])
        with self.assertRaises(ValueError):
            study.predict_gulf({}, [dict(y=12)], {})
        with self.assertRaises(ValueError):
            study.predict_gulf({"families": {"group1"}}, [{"family": "group1"}], {})

    def test_reject_data_beyond_the_allowed_depth(self):
        first = dict(surface=2.5, target=1000, upper=[[600, 4.0]])
        with self.assertRaises(ValueError):
            study.predict_regional({}, [first])
        first["upper"] = [[400, 4.0]]
        with self.assertRaises(ValueError):
            study.predict_regional({}, [first], [[980, 8.0]])


if __name__ == "__main__":
    unittest.main()
