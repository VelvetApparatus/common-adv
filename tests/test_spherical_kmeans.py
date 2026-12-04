import unittest

import numpy as np

from src.experimental.spherical_kmeans import spherical_kmeans


class SphericalKMeansTests(unittest.TestCase):
    def test_known_directions_reproducibility_and_internal_selection(self):
        x = np.repeat(np.eye(3, dtype=np.float32), 12, axis=0)
        first = spherical_kmeans(x, k=3, n_init=5, seed=3)
        second = spherical_kmeans(x, k=3, n_init=5, seed=3)
        np.testing.assert_array_equal(first["labels"], second["labels"])
        np.testing.assert_allclose(np.linalg.norm(first["centroids"], axis=1), 1)
        self.assertAlmostEqual(first["objective"], 1, places=6)
        self.assertEqual(first["best_run"], np.argmax([r["objective"] for r in first["runs"]]))
        for block in np.split(first["labels"], 3):
            self.assertEqual(len(np.unique(block)), 1)
        self.assertEqual(len(np.unique(first["labels"])), 3)

    def test_empty_clusters_and_identical_points_are_finite(self):
        x = np.tile(np.array([[1, 0]], dtype=np.float32), (20, 1))
        result = spherical_kmeans(x, k=10, n_init=2, max_iter=4)
        self.assertTrue(np.isfinite(result["centroids"]).all())
        np.testing.assert_allclose(np.linalg.norm(result["centroids"], axis=1), 1)
        self.assertGreater(result["runs"][0]["empty_restarts"], 0)

    def test_zero_and_nonunit_vectors_rejected(self):
        for x in (np.zeros((20, 4)), np.ones((20, 4))):
            with self.assertRaises(ValueError):
                spherical_kmeans(x)


if __name__ == "__main__":
    unittest.main()
