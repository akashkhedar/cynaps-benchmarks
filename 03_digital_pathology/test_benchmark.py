"""Regression checks for paired metrics, masks, transforms and output alignment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import run
from metrics import CONDITIONS, classification_metrics, paired_interval, segmentation_metrics, transform
from models import stratified_indices


class MetricsTests(unittest.TestCase):
    def test_identical_and_disjoint_instances(self):
        truth = np.array([[0, 1, 1], [0, 3, 3]])
        ignore = np.zeros_like(truth, dtype=bool)
        self.assertEqual(segmentation_metrics(truth, truth, ignore)["panoptic_quality"], 1)
        self.assertEqual(segmentation_metrics(truth, np.zeros_like(truth), ignore)["dice"], 0)
        ignore[1, :] = True
        result = segmentation_metrics(truth, truth, ignore)
        self.assertEqual(result["truth_count"], 1)
        self.assertEqual(result["instance_f1"], 1)

    def test_classification(self):
        result = classification_metrics(np.array([0, 1, 1, 2]), np.array([0, 1, 0, 2]))
        self.assertAlmostEqual(result["accuracy"], .75)
        self.assertAlmostEqual(result["balanced_accuracy"], 5 / 6)
        self.assertEqual(result["confusion_matrix"][1][0], 1)

    def test_transforms(self):
        rgb = np.random.default_rng(42).integers(0, 256, (28, 28, 3), dtype=np.uint8)
        for condition in CONDITIONS:
            transformed = transform(rgb, condition)
            self.assertEqual(transformed.shape, rgb.shape)
            self.assertEqual(transformed.dtype, np.uint8)
            np.testing.assert_array_equal(transformed, transform(rgb, condition))
        np.testing.assert_array_equal(rgb, transform(rgb, "baseline"))

    def test_paired_alignment(self):
        self.assertEqual(paired_interval([0, 0, 0], ["a", "b", "c"], 42), [0, 0])
        self.assertEqual(len(set(stratified_indices([0, 0, 1, 1, 2], 3, 42))), 3)
        image = np.full((28, 28, 3), 180, dtype=np.uint8)
        cases = [("a", "a", image, 1, None), ("b", "b", image, 1, None)]
        with tempfile.TemporaryDirectory(dir=".") as folder:
            result = run("classification", cases, lambda images: [1] + [0] * 7, Path(folder), 42)
            self.assertEqual(result["sample_count"], 2)
            self.assertEqual(result["metrics"]["baseline"]["accuracy"], 1)
            self.assertEqual(result["metrics"]["blur"]["accuracy_delta"], -1)
            self.assertTrue((Path(folder) / "blur_1.png").is_file())


if __name__ == "__main__":
    unittest.main()
