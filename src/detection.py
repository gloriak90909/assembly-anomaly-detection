
from pathlib import Path

import cv2
import numpy as np

from decision import make_final_decision
from mask_cleanup import clean_defect_mask
from preprocessing import preprocess_image


# OpenCV HSV uses hue values in [0, 179]. These broad ranges detect the
# cable's red, yellow, and blue insulation; they can be tuned for the camera.
DEFAULT_CABLE_COLOR_RANGES = {
    "red": (
        ((0, 70, 40), (12, 255, 255)),
        ((168, 70, 40), (179, 255, 255)),
    ),
    "yellow": (((15, 70, 40), (40, 255, 255)),),
    "blue": (((90, 60, 30), (135, 255, 255)),),
}


def _color_masks(image, color_ranges):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an RGB image.")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("image must contain finite RGB values in [0, 1].")

    rgb = np.round(image * 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    masks = {}
    for color, ranges in color_ranges.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(
                mask,
                cv2.inRange(
                    hsv,
                    np.asarray(lower, dtype=np.uint8),
                    np.asarray(upper, dtype=np.uint8),
                ),
            )
        masks[color] = mask > 0
    return masks


def build_cable_color_reference(
    data_dir,
    max_images=None,
    color_ranges=DEFAULT_CABLE_COLOR_RANGES,
):
    """Build per-color pixel-occupancy references from good cable images."""
    paths = sorted(Path(data_dir).glob("*.png"))
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("max_images must be positive.")
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No training images found in {data_dir}.")

    occupancy = None
    for index, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        processed = preprocess_image(image)
        masks = _color_masks(processed, color_ranges)

        if occupancy is None:
            occupancy = {
                color: np.zeros(mask.shape, dtype=np.float32)
                for color, mask in masks.items()
            }
        if masks.keys() != occupancy.keys():
            raise ValueError("color_ranges must use consistent color names.")
        for color, mask in masks.items():
            occupancy[color] += (mask.astype(np.float32) - occupancy[color]) / index

    return occupancy


def create_defect_mask(difference_map, threshold=0.15):
    """
    Convert a difference map into a binary defect mask.

    0 = normal pixel
    255 = possible defect
    """
    difference_map = np.asarray(difference_map)
    if difference_map.ndim != 2:
        raise ValueError("difference_map must be a 2D array.")
    if not np.isfinite(difference_map).all():
        raise ValueError("difference_map must contain finite values.")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite.")

    mask = difference_map > threshold
    return (mask.astype(np.uint8) * 255)


def create_cable_color_mask(
    image,
    color_reference,
    color_ranges=DEFAULT_CABLE_COLOR_RANGES,
    occupancy_threshold=0.5,
    allowed_shift=3,
):
    """
    Mark cable pixels whose detected color differs from the good-part layout.

    The reference stores per-pixel color occupancy probabilities. A small
    dilation allows minor cable-position variation without hiding color swaps.
    """
    if not 0 <= occupancy_threshold <= 1:
        raise ValueError("occupancy_threshold must be in [0, 1].")
    if not isinstance(allowed_shift, (int, np.integer)) or allowed_shift < 0:
        raise ValueError("allowed_shift must be a non-negative integer.")

    current_masks = _color_masks(image, color_ranges)
    if current_masks.keys() != color_reference.keys():
        raise ValueError("color_reference and color_ranges must have matching colors.")

    kernel = None
    if allowed_shift:
        kernel_size = 2 * allowed_shift + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )

    anomaly = np.zeros(image.shape[:2], dtype=bool)
    for color, current in current_masks.items():
        expected_probability = np.asarray(color_reference[color])
        if expected_probability.shape != current.shape:
            raise ValueError(
                f"Reference mask for {color} must match the input image size."
            )
        if not np.isfinite(expected_probability).all():
            raise ValueError(f"Reference mask for {color} must be finite.")

        expected = expected_probability >= occupancy_threshold
        expected_u8 = expected.astype(np.uint8)
        current_u8 = current.astype(np.uint8)
        if kernel is not None:
            nearby_expected = cv2.dilate(expected_u8, kernel) > 0
            nearby_current = cv2.dilate(current_u8, kernel) > 0
        else:
            nearby_expected = expected
            nearby_current = current

        missing_color = expected & ~nearby_current
        unexpected_color = current & ~nearby_expected
        anomaly |= missing_color | unexpected_color

    return anomaly.astype(np.uint8) * 255
