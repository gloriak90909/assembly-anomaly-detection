import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from detection import (
    build_cable_color_reference,
    create_cable_color_mask,
    create_defect_mask,
)
from preprocessing import preprocess_image
from reference import build_reference, calculate_difference


class StagePipelineTests(unittest.TestCase):
    def test_preprocessing_output_shape_range_and_blur(self):
        image = np.zeros((32, 48, 3), dtype=np.uint8)
        image[:, 24:] = 255

        processed = preprocess_image(image, blur_kernel=5)

        self.assertEqual(processed.shape, (512, 512, 3))
        self.assertEqual(processed.dtype, np.float32)
        self.assertGreaterEqual(float(processed.min()), 0)
        self.assertLessEqual(float(processed.max()), 1)
        self.assertGreater(processed[256, 254, 0], 0)
        self.assertLess(processed[256, 257, 0], 1)

    def test_preprocessing_rejects_even_blur_kernel(self):
        with self.assertRaises(ValueError):
            preprocess_image(np.zeros((8, 8, 3), dtype=np.uint8), blur_kernel=4)

    def test_mean_reference_and_difference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            images = [
                np.full((32, 32, 3), 64, dtype=np.uint8),
                np.zeros((32, 32, 3), dtype=np.uint8),
            ]
            images[1][:, 16:] = 255
            for index, image in enumerate(images):
                self.assertTrue(cv2.imwrite(str(data_dir / f"{index}.png"), image))

            reference = build_reference(data_dir)
            first = preprocess_image(
                np.full((32, 32, 3), 64, dtype=np.uint8)
            )
            difference = calculate_difference(first, reference)

        self.assertEqual(reference.shape, (512, 512, 3))
        self.assertEqual(difference.shape, (512, 512))
        self.assertGreater(float(difference.mean()), 0)

    def test_threshold_creates_binary_mask(self):
        difference = np.array([[0.1, 0.3], [0.2, 0.0]], dtype=np.float32)
        mask = create_defect_mask(difference, threshold=0.2)

        np.testing.assert_array_equal(mask, np.array([[0, 255], [0, 0]], dtype=np.uint8))

    def test_cable_color_mask_detects_swapped_wire_colors(self):
        image = np.full((128, 128, 3), 255, dtype=np.uint8)
        image[:, :42] = (220, 20, 20)
        image[:, 43:85] = (240, 220, 20)
        image[:, 86:] = (20, 40, 220)

        with tempfile.TemporaryDirectory() as temp_dir:
            train_dir = Path(temp_dir)
            self.assertTrue(cv2.imwrite(
                str(train_dir / "good.png"),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            ))
            reference = build_cable_color_reference(train_dir)

        processed = preprocess_image(image)
        normal_mask = create_cable_color_mask(
            processed, reference, allowed_shift=0
        )
        self.assertEqual(int(np.count_nonzero(normal_mask)), 0)

        swapped = image.copy()
        swapped[:, :42] = (20, 40, 220)
        swapped_processed = preprocess_image(swapped)
        swapped_mask = create_cable_color_mask(
            swapped_processed, reference, allowed_shift=0
        )
        self.assertGreater(int(np.count_nonzero(swapped_mask)), 0)


if __name__ == "__main__":
    unittest.main()
