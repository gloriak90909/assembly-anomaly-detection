
from pathlib import Path

import cv2
import numpy as np

from preprocessing import preprocess_image


def build_reference(data_dir, max_images=None):
    """
    Create a mean reference from good training images.

    Returns:
        512x512 RGB float32 reference image
    """
    paths = sorted(Path(data_dir).glob("*.png"))

    if max_images is not None:
        paths = paths[:max_images]

    if not paths:
        raise ValueError("No training images found.")

    image_sum = None

    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        processed = preprocess_image(image)

        if image_sum is None:
            image_sum = np.zeros_like(processed)

        image_sum += processed

    reference = image_sum / len(paths)

    return reference


def calculate_difference(image, reference):
    """
    Compare a preprocessed RGB image to the reference.

    Returns:
        2D difference map with values in [0, 1]
    """
    difference = np.abs(image - reference)

    # Keep the largest difference across RGB channels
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