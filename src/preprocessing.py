
import cv2
import numpy as np


def preprocess_image(image, size=(512, 512), blur_kernel=5):
    """
    Preprocess an RGB image for anomaly detection.

    Input: RGB image with pixel values 0-255
    Output: 512x512 RGB image with values 0-1
    """

    # Step 1: Resize
    image = cv2.resize(image, size)

    # Step 2: Convert to float [0, 1]
    image = image.astype(np.float32) / 255.0

    # Step 3: Normalize brightness
    mean_brightness = np.mean(image)
    target_brightness = 0.5 #will tune


    if mean_brightness > 0:
        image = image * (target_brightness / mean_brightness)

    image = np.clip(image, 0, 1)

    # Step 4: Gaussian smoothing
    image = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)

    return image
