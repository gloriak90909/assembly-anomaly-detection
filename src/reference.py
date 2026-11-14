
from pathlib import Path

import cv2
import numpy as np

from preprocessing import preprocess_image


def build_reference(data_dir, max_images=None):
    """
    Build a mean reference image from good training images.

    Returns:
        512x512 RGB float32 image with values in [0, 1]
    """
    paths = sorted(Path(data_dir).glob("*.png"))

    if max_images is not None:
        paths = paths[:max_images]

    if not paths:
        raise ValueError("No training images found.")

    reference = None

    for index, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        processed = preprocess_image(image)

        if reference is None:
            reference = np.zeros_like(processed)
        reference += (processed - reference) / index

    return reference


def build_median_reference(data_dir, max_images=None):
    """
    Build a median reference image from good training images.

    Returns:
        512x512 RGB float32 image with values in [0, 1]
    """
    paths = sorted(Path(data_dir).glob("*.png"))

    if max_images is not None:
        paths = paths[:max_images]

    if not paths:
        raise ValueError("No training images found.")

    images = []

    for path in paths:
        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        processed = preprocess_image(image)

        images.append(processed)

    reference = np.median(
        np.stack(images, axis=0),
        axis=0
    ).astype(np.float32)

    return reference


def calculate_difference(image, reference):
    """
    Calculate the absolute difference between a preprocessed
    image and a reference image.

    Returns:
        2D difference map with values in [0, 1]
    """
    image = np.asarray(image)
    reference = np.asarray(reference)
    if image.shape != reference.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image and reference must have the same RGB shape.")
    if not np.isfinite(image).all() or not np.isfinite(reference).all():
        raise ValueError("image and reference must contain finite values.")

    difference = np.abs(image - reference)

    # Use the maximum difference across RGB channels
    difference_map = np.max(difference, axis=2)

    return difference_map



# build_reference() processes each good training image, adds them together, and divides by the number of images.
#
# For example, if the same pixel has brightness values of 0.4, 0.5, and 0.6 in three images:
# \[
# \text{Reference pixel}=\frac{0.4+0.5+0.6}{3}=0.5
# \]
#
# calculate_difference() then measures how different a new image is from that reference.