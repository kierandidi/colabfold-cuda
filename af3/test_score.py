import unittest

import score


class ScoreKabschTests(unittest.TestCase):
    def test_pure_python_rejects_nan_and_inf_coordinates(self):
        saved_np = score.np
        try:
            score.np = None
            ref = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            nan_pred = [[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            inf_pred = [[float("inf"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
            with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                score.kabsch_rmsd(nan_pred, ref)
            with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                score.kabsch_rmsd(inf_pred, ref)
            self.assertAlmostEqual(score.kabsch_rmsd(ref, ref), 0.0, places=9)
        finally:
            score.np = saved_np

    def test_numpy_path_rejects_nan_when_available(self):
        if score.np is None:
            self.skipTest("numpy not installed")
        ref = score.np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        nan_pred = score.np.array([[float("nan"), 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # (numpy's LinAlgError is a ValueError: without the message, the SVD failing on a NaN passes this too)
        with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
            score.kabsch_rmsd(nan_pred, ref)
        huge = score.np.array([[1e308, 0.0, 0.0], [1e308, 0.0, 0.0], [1e308, 1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
            score.kabsch_rmsd(huge, ref)

    def test_anisotropic_equal_diagonal_jacobi_rotation(self):
        p = [[1e9, 0, 0], [-1e9, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 2], [0, 0, -2]]
        q = [[1e9, 0, 0], [-1e9, 0, 0], [0, 0, 1], [0, 0, -1], [0, -2, 0], [0, 2, 0]]
        if score.np is not None:
            self.assertLess(score.kabsch_rmsd(p, q), 1e-12)
        saved_np = score.np
        try:
            score.np = None
            self.assertLess(score.kabsch_rmsd(p, q), 1e-12)
            huge = [[1e308, 0.0, 0.0], [1e308, 0.0, 0.0], [1e308, 1.0, 0.0]]
            with self.assertRaisesRegex(ValueError, "non-finite coordinates"):
                score.kabsch_rmsd(huge, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        finally:
            score.np = saved_np


if __name__ == "__main__":
    unittest.main()
