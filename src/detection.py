
import numpy as np


def create_defect_mask(difference_map, threshold=0.15):
    """
    Convert a difference map into a binary defect mask.

    0 = normal pixel
    255 = possible defect
    """
    mask = difference_map > threshold
    return (mask.astype(np.uint8) * 255)
