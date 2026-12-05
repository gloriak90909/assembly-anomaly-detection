import unittest

import cv2
import numpy as np

from evaluate_methods import image_auroc
from improved_pipeline import (
    estimate_alignment,
    warp_from_reference,
    warp_to_reference,
)


def _pattern(shift=(0, 0)):
    image = np.zeros((512, 512, 3), dtype=np.float32) + 0.2
    cv2.rectangle(image, (150 + shift[0], 180 + shift[1]),
                  (330 + shift[0], 300 + shift[1]), (0.9, 0.6, 0.3), -1)
    cv2.circle(image, (380 + shift[0], 120 + shift[1]), 40, (0.1, 0.8, 0.9), -1)
    return cv2.GaussianBlur(image, (0, 0), 3)


class AlignmentTests(unittest.TestCase):
    def test_alignment_recovers_small_shift(self):
        template = _pattern()
        shifted = _pattern(shift=(8, -6))
        warp = estimate_alignment(shifted, template)
        self.assertAlmostEqual(float(warp[0, 2]), 8, delta=1.5)
        self.assertAlmostEqual(float(warp[1, 2]), -6, delta=1.5)
        aligned = warp_to_reference(shifted, warp)
        self.assertLess(np.abs(aligned - template).mean(),
                        np.abs(shifted - template).mean() / 3)

    def test_large_shift_is_rejected(self):
        template = _pattern()
        shifted = _pattern(shift=(60, 0))
        warp = estimate_alignment(shifted, template, max_shift=24)
        np.testing.assert_allclose(warp, np.eye(2, 3), atol=1e-6)

    def test_mask_maps_back_to_original_frame(self):
        warp = np.array([[1, 0, 10], [0, 1, 5]], dtype=np.float32)
        mask = np.zeros((64, 64), np.uint8)
        mask[20:30, 20:30] = 255
        back = warp_from_reference(mask, warp)
        ys, xs = np.nonzero(back)
        self.assertEqual((ys.min(), xs.min()), (25, 30))


class AurocTests(unittest.TestCase):
    def test_auroc_values(self):
        self.assertEqual(image_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertEqual(image_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]), 0.0)
        self.assertEqual(image_auroc([0.5, 0.5], [0, 1]), 0.5)


if __name__ == "__main__":
    unittest.main()
