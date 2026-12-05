import cv2
import numpy as np


def make_final_decision(mask, original_size, defect_area_threshold=1.0):
    """
    Classify a part from its flagged-pixel percentage and resize its mask.

    Args:
        mask: Cleaned binary mask at detector resolution.
        original_size: Original image size as (width, height).
        defect_area_threshold: Defective if flagged area is strictly greater
            than this percentage of the detector mask.

    Returns:
        (label, original_size_mask, flagged_percentage)
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a non-empty 2D array.")
    if not np.isfinite(mask).all():
        raise ValueError("mask must contain finite values.")
    if not isinstance(original_size, (tuple, list)) or len(original_size) != 2:
        raise ValueError("original_size must be a (width, height) pair.")
    if any(not isinstance(dimension, (int, np.integer)) or dimension <= 0
           for dimension in original_size):
        raise ValueError("original_size dimensions must be positive integers.")
    if (not np.isfinite(defect_area_threshold)
            or not 0 <= defect_area_threshold <= 100):
        raise ValueError("defect_area_threshold must be in [0, 100].")

    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    flagged_percentage = np.count_nonzero(binary_mask) / binary_mask.size * 100
    label = "defective" if flagged_percentage > defect_area_threshold else "good"
    original_mask = cv2.resize(
        binary_mask,
        tuple(int(dimension) for dimension in original_size),
        interpolation=cv2.INTER_NEAREST,
    )
    return label, original_mask, float(flagged_percentage)
