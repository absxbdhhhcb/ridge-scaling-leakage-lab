import unittest
import numpy as np
from ridge_lab import fit_ridge, fit_standardized, fit_at_cutoff, expanding_splits


class ResearchChecks(unittest.TestCase):
    def setUp(self):
        self.x = np.array([-3., -1., 0., 2., 4., 5.])
        self.y = np.array([1., 0., 2., 1., 5., 3.])
        self.probe = np.array([-10., 0., 7.])

    def test_closed_form_against_augmented_least_squares(self):
        # Independent numerical solution: append a penalty row to the design.
        for penalty in [0., .1, 10., 100.]:
            center, scale = 17., 3.2
            z = (self.x-center)/scale
            design = np.column_stack([np.ones(len(z)), z])
            design = np.vstack([design, [0., np.sqrt(penalty)]])
            a, b = np.linalg.lstsq(design, np.r_[self.y, 0.], rcond=None)[0]
            model = fit_ridge(self.x, self.y, penalty, center, scale)
            np.testing.assert_allclose(model.predict(self.probe), a+b*(self.probe-center)/scale, atol=1e-11)

    def test_all_fitted_lines_pass_through_centroid(self):
        for penalty in [0., 1., 100.]:
            model = fit_standardized(self.x, self.y, penalty)
            self.assertAlmostEqual(float(model.predict(self.x.mean())), self.y.mean())

    def test_center_change_is_absorbed_by_free_intercept(self):
        a = fit_ridge(self.x, self.y, 8., center=0., scale=2.)
        b = fit_ridge(self.x, self.y, 8., center=100., scale=2.)
        np.testing.assert_allclose(a.predict(self.probe), b.predict(self.probe), atol=1e-12)

    def test_ols_predictions_invariant_to_feature_units(self):
        a = fit_ridge(self.x, self.y)
        b = fit_ridge(self.x, self.y, center=10., scale=7.)
        np.testing.assert_allclose(a.predict(self.probe), b.predict(self.probe), atol=1e-12)

    def test_raw_effective_penalty(self):
        a = fit_ridge(self.x, self.y, 8., center=10., scale=3.)
        b = fit_ridge(self.x, self.y, 8.*3.**2)
        np.testing.assert_allclose(a.predict(self.probe), b.predict(self.probe), atol=1e-12)

    def test_rescaling_lambda_restores_same_prediction(self):
        a = fit_ridge(self.x, self.y, 8., scale=2.)
        b = fit_ridge(self.x, self.y, 8.*(2./7.)**2, scale=7.)
        np.testing.assert_allclose(a.predict(self.probe), b.predict(self.probe), atol=1e-12)

    def test_future_perturbation_cannot_change_safe_prediction(self):
        # The probe and all training observations are held fixed.
        future_a = np.r_[self.x, [6., 7., 8.]]
        future_b = np.r_[self.x, [600., 700., 800.]]
        labels_a = np.r_[self.y, [10., 20., 30.]]
        labels_b = np.r_[self.y, [np.nan, np.nan, np.nan]]
        safe_a = fit_at_cutoff(future_a, labels_a, len(self.x), 8.)
        safe_b = fit_at_cutoff(future_b, labels_b, len(self.x), 8.)
        np.testing.assert_array_equal(safe_a.predict(self.probe), safe_b.predict(self.probe))
        leak_a = fit_at_cutoff(future_a, labels_a, len(self.x), 8., leak=True)
        leak_b = fit_at_cutoff(future_b, labels_b, len(self.x), 8., leak=True)
        self.assertGreater(np.max(np.abs(leak_a.predict(self.probe)-leak_b.predict(self.probe))), .1)

    def test_time_boundary_and_exact_test_coverage(self):
        covered = []
        for train, test in expanding_splits():
            # Row j has target time j+1; fit at first test decision time.
            self.assertLessEqual(int(train[-1]+1), int(test[0]))
            self.assertLess(int(train[-1]), int(test[0]))
            covered.extend(test.tolist())
        self.assertEqual(covered, list(range(160, 480)))

    def test_invalid_inputs_rejected(self):
        for kwargs in [dict(penalty=-1), dict(scale=0), dict(scale=np.inf), dict(center=np.nan)]:
            with self.assertRaises(ValueError):
                fit_ridge(self.x, self.y, **kwargs)
        for x, y in [(np.ones(4), np.arange(4)), ([1, np.nan], [1, 2]), ([1, 2], [1, 2, 3])]:
            with self.assertRaises(ValueError):
                fit_ridge(x, y)


if __name__ == "__main__":
    unittest.main()
