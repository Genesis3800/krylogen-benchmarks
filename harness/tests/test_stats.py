import math
import unittest

from s2zbench import stats


class QuantileTests(unittest.TestCase):
    def test_median_even(self):
        self.assertEqual(stats.median([4, 1, 3, 2]), 2.5)

    def test_quantile_bounds(self):
        xs = [10, 20, 30]
        self.assertEqual(stats.quantile(xs, 0.0), 10)
        self.assertEqual(stats.quantile(xs, 1.0), 30)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            stats.median([])

    def test_ecdf_merges_ties(self):
        self.assertEqual(stats.ecdf([2, 1, 2]), [(1, 1 / 3), (2, 1.0)])


class WilsonTests(unittest.TestCase):
    def test_zero_of_ten(self):
        lo, hi = stats.wilson_interval(0, 10)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.27753, places=4)

    def test_half(self):
        lo, hi = stats.wilson_interval(5, 10)
        self.assertAlmostEqual(lo, 0.23659, places=4)
        self.assertAlmostEqual(hi, 0.76341, places=4)

    def test_no_trials(self):
        self.assertEqual(stats.wilson_interval(0, 0), (0.0, 1.0))


class BootstrapTests(unittest.TestCase):
    def test_deterministic_and_contains_median(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        a = stats.bootstrap_ci(xs, seed=7)
        b = stats.bootstrap_ci(xs, seed=7)
        self.assertEqual(a, b)
        self.assertLessEqual(a[0], 5.0)
        self.assertGreaterEqual(a[1], 5.0)

    def test_cluster_bootstrap(self):
        lo, hi = stats.cluster_bootstrap_ci({"h1": [1, 1, 1], "h2": [3, 3, 3]}, seed=1)
        self.assertGreaterEqual(lo, 1)
        self.assertLessEqual(hi, 3)


class OlsTests(unittest.TestCase):
    def test_exact_line(self):
        slope, intercept, r2 = stats.ols([0, 1, 2, 3], [1, 3, 5, 7])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)
        self.assertAlmostEqual(r2, 1.0)

    def test_bootstrap_ci_brackets_slope(self):
        xs = [float(i) for i in range(20)]
        ys = [2 * x + 1 + (0.1 if i % 2 else -0.1) for i, x in enumerate(xs)]
        ci = stats.ols_bootstrap_ci(xs, ys, seed=3)
        self.assertLess(ci["slope"][0], 2.0 + 1e-6)
        self.assertGreater(ci["slope"][1], 2.0 - 1e-6)


class NnlsTests(unittest.TestCase):
    def test_exact_non_negative_solution(self):
        x = stats.nnls([[1, 0], [0, 1], [1, 1]], [1, 2, 3])
        self.assertAlmostEqual(x[0], 1.0, places=9)
        self.assertAlmostEqual(x[1], 2.0, places=9)

    def test_clamps_negative_component(self):
        # Unconstrained solution is (3, -1); the constrained optimum is (1.5, 0).
        x = stats.nnls([[1, 1], [1, 2]], [2, 1])
        self.assertAlmostEqual(x[0], 1.5, places=9)
        self.assertAlmostEqual(x[1], 0.0, places=9)

    def test_all_zero_when_b_negative(self):
        self.assertEqual(stats.nnls([[1.0], [1.0]], [-1.0, -2.0]), [0.0])

    def test_matches_scipy_on_random_problems(self):
        try:
            import numpy as np
            from scipy.optimize import nnls as scipy_nnls
        except ImportError:
            self.skipTest("scipy not installed")
        rng = np.random.default_rng(20261205)
        for _ in range(50):
            m, n = int(rng.integers(3, 30)), int(rng.integers(1, 6))
            a = rng.normal(size=(m, n))
            b = rng.normal(size=m) * 3
            ours = stats.nnls(a.tolist(), b.tolist())
            ref, _ = scipy_nnls(a, b)
            ours_res = np.linalg.norm(a @ np.array(ours) - b)
            ref_res = np.linalg.norm(a @ ref - b)
            self.assertLessEqual(ours_res, ref_res + 1e-7)


class FisherTests(unittest.TestCase):
    def test_textbook_table(self):
        self.assertAlmostEqual(stats.fisher_exact_greater(3, 1, 1, 3), 17 / 70, places=12)

    def test_extreme(self):
        # 4/4 resumed with FlashBoot on, 0/4 with it off.
        self.assertAlmostEqual(stats.fisher_exact_greater(4, 0, 0, 4), 1 / 70, places=12)

    def test_no_difference_is_not_significant(self):
        self.assertGreater(stats.fisher_exact_greater(0, 4, 0, 4), 0.99)


class PermutationTests(unittest.TestCase):
    """PROTOCOL 7 / ARCHITECTURE C2 [M7]: the endpoint-level sensitivity test shuffles the FlashBoot
    label between endpoints within each model, keeping each model's per-arm endpoint counts."""

    def test_one_e2_and_one_e3_endpoint_per_model_gives_sixteen_assignments(self):
        # PROTOCOL 7: with one E2 and one E3 endpoint per model there are 2^4 = 16 label
        # assignments, so the smallest attainable p-value is 1/16 = 0.0625.
        units = [(model, on, 4 if on else 0, 4) for model in ("schnell", "krea", "hidream", "qwen") for on in (True, False)]
        result = stats.share_difference_permutation(units)
        self.assertEqual((result.assignments, result.evaluated, result.exact, result.seed), (16, 16, True, None))
        self.assertEqual(result.observed, 1.0)
        self.assertEqual(result.p_value, 1 / 16)

    def test_no_difference_has_p_value_one(self):
        units = [(model, on, 2, 4) for model in ("a", "b") for on in (True, False)]
        result = stats.share_difference_permutation(units)
        self.assertEqual((result.observed, result.p_value), (0.0, 1.0))

    def test_shares_are_pooled_over_starts_not_averaged_over_endpoints(self):
        # Treated: 1/1 and 0/9 -> pooled 1/10; untreated: 0/1 -> 0. An endpoint mean would say 0.5.
        units = [("m1", True, 1, 1), ("m1", False, 0, 1), ("m2", True, 0, 9)]
        result = stats.share_difference_permutation(units)
        self.assertAlmostEqual(result.observed, 0.1, places=12)
        # m2's only endpoint keeps its label in every assignment: 2 assignments in all.
        self.assertEqual(result.assignments, 2)
        # Swapping m1's labels gives 0/10 - 1/1 = -0.9 < 0.1, so only the observed assignment counts.
        self.assertEqual(result.p_value, 0.5)

    def test_ties_are_compared_exactly(self):
        # 1/3 - 1/3 == 0 exactly; floats would also give 0 here, but 0.1 + 0.2 style noise never decides.
        units = [("m", True, 1, 3), ("m", False, 1, 3)]
        self.assertEqual(stats.share_difference_permutation(units).p_value, 1.0)

    def test_labels_never_cross_strata(self):
        # A model whose endpoints all ran with FlashBoot on cannot lend its label to another model.
        units = [("on-only", True, 5, 5), ("on-only", True, 5, 5), ("mixed", True, 0, 5), ("mixed", False, 5, 5)]
        result = stats.share_difference_permutation(units)
        self.assertEqual(result.assignments, 2)  # comb(2, 2) * comb(2, 1)

    def test_above_the_exact_limit_it_draws_with_a_seed(self):
        units = [(m, on, 3 if on else 1, 4) for m in range(6) for on in (True, False)]
        self.assertEqual(stats.stratified_assignments((2, 1) for _ in range(6)), 64)
        exact = stats.share_difference_permutation(units)
        drawn = stats.share_difference_permutation(units, max_exact=10, draws=500, seed=7)
        again = stats.share_difference_permutation(units, max_exact=10, draws=500, seed=7)
        self.assertTrue(exact.exact)
        self.assertEqual((drawn.exact, drawn.assignments, drawn.evaluated, drawn.seed), (False, 64, 500, 7))
        self.assertEqual(drawn, again)
        self.assertAlmostEqual(drawn.p_value, exact.p_value, delta=0.05)
        self.assertEqual(exact.p_value, 1 / 64)  # every unit's treated label on its better endpoint

    def test_bad_units_are_refused(self):
        with self.assertRaises(ValueError):
            stats.share_difference_permutation([("m", True, 1, 1), ("m", True, 1, 1)])  # no untreated unit
        with self.assertRaises(ValueError):
            stats.share_difference_permutation([("m", True, 1, 0), ("m", False, 0, 1)])  # n < 1
        with self.assertRaises(ValueError):
            stats.share_difference_permutation([("m", True, 3, 2), ("m", False, 0, 1)])  # k > n
        with self.assertRaises(TypeError):
            stats.share_difference_permutation([("m", 1, 1, 1), ("m", False, 0, 1)])  # not a bool
        with self.assertRaises(ValueError):
            stats.stratified_assignments([(2, 3)])


if __name__ == "__main__":
    unittest.main()
