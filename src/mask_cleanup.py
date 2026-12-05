import cv2
import numpy as np


def clean_defect_mask(
    mask,
    enabled=True,
    median_kernel=3,
    morphology_kernel=3,
    opening_iterations=1,
    closing_iterations=1,
):
    """Remove isolated mask noise and close small gaps."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a non-empty 2D array.")
    if not np.isfinite(mask).all():
        raise ValueError("mask must contain finite values.")
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError("enabled must be a boolean.")
    for name, kernel_size in (
        ("median_kernel", median_kernel),
        ("morphology_kernel", morphology_kernel),
    ):
        if (not isinstance(kernel_size, (int, np.integer))
                or kernel_size <= 0 or kernel_size % 2 == 0):
            raise ValueError(f"{name} must be a positive odd integer.")
    for name, iterations in (
        ("opening_iterations", opening_iterations),
        ("closing_iterations", closing_iterations),
    ):
        if not isinstance(iterations, (int, np.integer)) or iterations < 0:
            raise ValueError(f"{name} must be a non-negative integer.")

    cleaned = np.where(mask > 0, 255, 0).astype(np.uint8)
    if not enabled:
        return cleaned

    cleaned = cv2.medianBlur(cleaned, int(median_kernel))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(morphology_kernel), int(morphology_kernel))
    )
    if opening_iterations:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_OPEN,
            kernel,
            iterations=int(opening_iterations),
        )
    if closing_iterations:
        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=int(closing_iterations),
        )
    return cleaned
