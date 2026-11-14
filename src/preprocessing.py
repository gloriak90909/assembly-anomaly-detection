
import cv2
import numpy as np


def preprocess_image(
    image,
    size=(512, 512),
    blur_kernel=5,
    target_brightness=0.5,
):
    """
    Preprocess an RGB image for anomaly detection.

    Args:
        image: RGB image with pixel values in [0, 255].
        size: Output size as (width, height).
        blur_kernel: Odd Gaussian kernel size.
        target_brightness: Target mean intensity in [0, 1].

    Returns:
        Float32 RGB image with values in [0, 1].
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image must be a non-empty RGB image.")
    if not np.issubdtype(image.dtype, np.number):
        raise TypeError("image must contain numeric pixel values.")
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("size must be a (width, height) pair.")
    if any(not isinstance(dimension, (int, np.integer)) or dimension <= 0
           for dimension in size):
        raise ValueError("size dimensions must be positive integers.")
    if (not isinstance(blur_kernel, (int, np.integer))
            or blur_kernel <= 0 or blur_kernel % 2 == 0):
        raise ValueError("blur_kernel must be a positive odd integer.")
    if not np.isfinite(target_brightness) or not 0 < target_brightness <= 1:
        raise ValueError("target_brightness must be in (0, 1].")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError("image pixel values must be finite and in [0, 255].")

    image = cv2.resize(image, size)
    image = image.astype(np.float32) / 255.0

    mean_brightness = np.mean(image)
    if mean_brightness > 0:
        image = image * (target_brightness / mean_brightness)

    image = np.clip(image, 0, 1)
    image = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)

    return image
