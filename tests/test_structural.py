"""Basic tests for the showcase package."""
from __future__ import annotations

import unittest

from src.structural import FACTOR_NAMES, NOISE_SD, WEIGHTS, W_FIXED


class TestStructuralShowcase(unittest.TestCase):
    def test_factor_names(self) -> None:
        self.assertEqual(len(FACTOR_NAMES), 7)
        self.assertEqual(len(set(FACTOR_NAMES)), 7)

    def test_weights_shape_and_scale(self) -> None:
        self.assertEqual(len(WEIGHTS), 7)
        self.assertTrue((WEIGHTS > 0).all())
        self.assertAlmostEqual(float(WEIGHTS.sum()), 1.0, places=12)

    def test_fixed_weight_scaling(self) -> None:
        self.assertAlmostEqual(float(W_FIXED[0]), float(WEIGHTS[0] / NOISE_SD), places=12)


if __name__ == "__main__":
    unittest.main()
