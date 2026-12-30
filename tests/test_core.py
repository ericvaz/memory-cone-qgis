import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "memory_cone"))
from core import cube, hexgrid, legends, predict, tests_of_memory as tm  # noqa: E402


def lattice(n):
    q, r = np.meshgrid(np.arange(n), np.arange(n))
    return q.ravel(), r.ravel()


class HexGrid(unittest.TestCase):
    def test_centres_map_back_to_their_hexagon(self):
        q, r = lattice(20)
        a, b = hexgrid.to_axial(*hexgrid.centres(q - 10, r - 10, 3.7), 3.7)
        np.testing.assert_array_equal(a, q - 10)
        np.testing.assert_array_equal(b, r - 10)

    def test_points_go_to_the_nearest_centre(self):
        rng = np.random.default_rng(0)
        x, y = rng.uniform(-50, 50, (2, 2000))
        cx, cy = hexgrid.centres(*hexgrid.to_axial(x, y, 4.0), 4.0)
        q, r = np.meshgrid(np.arange(-40, 41), np.arange(-40, 41))
        ax, ay = hexgrid.centres(q.ravel(), r.ravel(), 4.0)
        nearest = np.hypot(x[:, None] - ax, y[:, None] - ay).min(1)
        np.testing.assert_allclose(np.hypot(x - cx, y - cy), nearest)

    def test_area(self):
        p = hexgrid.corners([0], [0], hexgrid.size_from_area(105000.0))[0]
        area = 0.5 * abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1]))
        self.assertAlmostEqual(area, 105000.0, places=4)

    def test_rings(self):
        q, r = lattice(9)
        rings = hexgrid.ring_tables(q, r)
        mid = np.flatnonzero((q == 4) & (r == 4))[0]
        x, y = hexgrid.centres(q, r, 1.0)
        for d, tab in rings.items():
            self.assertEqual(len(set(tab[mid])), 6 * d)
            self.assertTrue((tab[mid] >= 0).all())
        np.testing.assert_allclose(np.hypot(x[rings[1][mid]] - x[mid], y[rings[1][mid]] - y[mid]), np.sqrt(3))
        core = hexgrid.core_mask(rings)
        self.assertTrue(core[mid])
        self.assertEqual(core.sum(), 9)


class Cube(unittest.TestCase):
    def test_counts_do_not_depend_on_the_blocks(self):
        rng = np.random.default_rng(1)
        x, y = np.meshgrid(np.arange(60) + 0.5, np.arange(60) + 0.5)
        maps = rng.integers(-1, 3, (4, 60, 60))
        whole = cube.HexCounter(5.0, 4, 3)
        whole.add(x.ravel(), y.ravel(), maps.reshape(4, -1))
        parts = cube.HexCounter(5.0, 4, 3)
        for a in range(0, 60, 7):
            parts.add(x[a:a + 7].ravel(), y[a:a + 7].ravel(), maps[:, a:a + 7].reshape(4, -1))
        for one, two in zip(whole.result(), parts.result()):
            np.testing.assert_allclose(one, two)
        np.testing.assert_allclose(whole.result()[2].sum(2), 1)

    def test_short_stays_are_absorbed(self):
        m = np.array([[0, 0, 0, 1, 0, 0, 2, 2, 2, 2]]).T
        self.assertEqual(cube.min_run(m, 3)[:, 0].tolist(), [0] * 6 + [2] * 4)

    def test_trailing_median_never_looks_ahead(self):
        s = np.random.default_rng(2).random((8, 5, 2))
        later = s.copy()
        later[5:] = 0
        np.testing.assert_array_equal(cube.trailing_median(s)[:5], cube.trailing_median(later)[:5])

    def test_memory_of_a_constant_is_the_constant(self):
        np.testing.assert_allclose(cube.residual_memory(np.full((6, 3), 0.4)), 0.4)

    def test_last_held(self):
        got = cube.last_held(np.array([[False, True], [True, False], [False, False]]))
        self.assertEqual(got.tolist(), [[-1, 0], [1, 0], [1, 0]])


class Legends(unittest.TestCase):
    def test_parse_and_classify(self):
        names, ranges = legends.parse("Built up: 1-3\nForest: 5, 7-8")
        self.assertEqual(names, ["built_up", "forest"])
        got = legends.classify(np.array([0, 1, 3, 4, 5, 6, 8]), ranges, nodata=8)
        self.assertEqual(got.tolist(), [-1, 0, 0, -1, 1, -1, -1])

    def test_mistakes_are_explained(self):
        for text in ("a: 1-3\nb: 3", "a: 1", "a 1\nb: 2", "a: 5-2\nb: 9", "a: 1\na: 2", "a: x\nb: 2"):
            with self.assertRaises(ValueError):
                legends.parse(text)

    def test_presets_parse(self):
        for text in legends.PRESETS.values():
            legends.parse(text)

    def test_years(self):
        self.assertEqual(legends.years_from_names(["lc_2000_epsg3035_v2020", "lc_2001_epsg3035_v2020"]), [2000, 2001])
        self.assertIsNone(legends.years_from_names(["a", "b"]))
        self.assertEqual(legends.parse_years("2000-2002, 2005"), [2000, 2001, 2002, 2005])


def simulate(memory, n=45, T=20, seed=3):
    """Two classes. With memory, land that once held class 1 re-enters it four times as often."""
    rng = np.random.default_rng(seed)
    q, r = lattice(n)
    state, held = (rng.random(q.size) < 0.3).astype(int), np.zeros(q.size, bool)
    maps = []
    for _ in range(T):
        maps.append(state)
        held |= state == 1
        enter = np.where(held & memory, 0.16, 0.04)
        state = np.where(state == 1, rng.random(q.size) > 0.15, rng.random(q.size) < enter).astype(int)
    m = np.array(maps)
    return q, r, m, np.stack([m == 0, m == 1], axis=2).astype(float)


class Memory(unittest.TestCase):
    def ratio(self, memory):
        q, r, m, share = simulate(memory)
        rings = hexgrid.ring_tables(q, r)
        rec = tm.reversion_records(m, share, hexgrid.core_mask(rings), rings[1])
        key = tm.reversion_keys(rec, m.shape[0], 2)["mix"]
        k = rec["k"] == 1
        x, y = hexgrid.centres(q, r, 100.0)
        block = tm.spatial_blocks(x, y, 1000)
        return tm.risk_ratio(k & (rec["gap"] >= 3) & (rec["gap"] <= 7), k & (rec["gap"] == 0), rec["y"], key,
                             block[rec["hex"]], tm.bootstrap_weights(block.max() + 1, 100, 1))

    def test_memory_is_found_when_it_is_there(self):
        r = self.ratio(True)
        self.assertGreater(r["low"], 2.5)
        self.assertLess(r["high"], 6)

    def test_memory_is_not_found_when_it_is_not_there(self):
        r = self.ratio(False)
        self.assertLess(r["low"], 1.1)
        self.assertGreater(r["high"], 0.9)

    def test_margin_uses_the_leading_other_class(self):
        share = np.array([[0.50, 0.30, 0.20], [0.10, 0.45, 0.45], [0.60, 0.40, 0.0]])
        np.testing.assert_array_equal(tm.margin_bin(share, 1), np.searchsorted(tm.MARGIN_BINS, [0.20, 0.0, 0.20]))
        self.assertGreater(tm.margin_bin(share, 2)[2], tm.margin_bin(share, 2)[0])

    def test_margin_control_removes_threshold_effects(self):
        """Pixels that forget everything still flip hexagons near one half. Fixing the margin takes that away."""
        rng = np.random.default_rng(11)
        q, r = lattice(60)
        now = rng.random((q.size, 100)) < rng.uniform(0.2, 0.6, q.size)[:, None]
        maps = []
        for _ in range(20):
            maps.append(now.mean(1))
            now = np.where(now, rng.random(now.shape) > 0.02, rng.random(now.shape) < 0.012)
        share = np.stack([1 - np.array(maps), np.array(maps)], axis=2)
        rings = hexgrid.ring_tables(q, r)
        rec = tm.reversion_records(share.argmax(2), share, hexgrid.core_mask(rings), rings[1], share)
        keys, k = tm.reversion_keys(rec, 20, 2), rec["k"] == 1
        broad, fine = (tm.risk_ratio(k & (rec["gap"] > 0), k & (rec["gap"] == 0), rec["y"], keys[c], None)["ratio"]
                       for c in ("mix", "margin"))
        self.assertGreater(broad, 1.3)
        self.assertLess(abs(fine - 1), 0.15)

    def test_ratio_by_hand(self):
        # one stratum, 4 of 10 exposed and 2 of 10 controls
        e = np.arange(20) < 10
        y = np.isin(np.arange(20), [0, 1, 2, 3, 10, 11])
        r = tm.risk_ratio(e, ~e, y, np.zeros(20, int), None)
        self.assertAlmostEqual(r["ratio"], 2.0)
        self.assertLess(r["low"], 2.0)
        self.assertGreater(r["high"], 2.0)


class Prediction(unittest.TestCase):
    def test_split_leaves_no_overlap(self):
        train, test = predict.split_years(20)
        self.assertEqual((train, test), (list(range(3, 10)), list(range(12, 17))))

    def test_logistic_recovers_coefficients(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(20000, 2))
        y = rng.random(20000) < 1 / (1 + np.exp(-(-1 + 2 * X[:, 0] - X[:, 1])))
        np.testing.assert_allclose(predict.Logistic().fit(X, y).beta, [-1, 2, -1], atol=0.1)

    def test_ties_are_shared(self):
        self.assertAlmostEqual(predict.expected_hits(np.array([.9, .5, .5, .1]), np.array([1, 1, 0, 0], bool), 2), 1.5)

    def test_history_helps_when_land_remembers(self):
        q, r, m, share = simulate(True)
        rings = hexgrid.ring_tables(q, r)
        p = predict.Predictors(share, rings, hexgrid.core_mask(rings), 1)
        res = predict.evaluate(p)
        self.assertGreater(res["fom"]["history"], res["fom"]["present"])
        chance, _ = predict.forecast(p)
        self.assertTrue(np.isnan(chance[m[-1] == 1]).all())

    def test_predictors_never_look_ahead(self):
        q, r, m, share = simulate(True)
        rings = hexgrid.ring_tables(q, r)
        later = share.copy()
        later[11:] = later[11:, :, ::-1]
        core = hexgrid.core_mask(rings)
        a, b = (predict.Predictors(s, rings, core, 1).design(10, True)[core] for s in (share, later))
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
