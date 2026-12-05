"""Improved classical pipeline: alignment, per-pixel z-scores, tuned threshold.

The original pipeline subtracts a mean good image and flags every pixel whose
difference exceeds a fixed 0.15. On real parts this flags 24-36% of the pixels
of good images, because (1) parts are not in exactly the same place in every
photo and (2) some regions (edges, specular highlights, cable texture) vary a
lot between good parts while others barely change.

This module keeps the same five stages but changes stage 2 and 3:

* Each image is aligned to the reference with a rigid (rotation and
  translation) ECC registration before subtraction. Large corrections are
  rejected so a misplaced part is not "aligned away".
* The reference stores a per-pixel mean and standard deviation over aligned
  good images, so the difference becomes a z-score: how unusual a pixel is
  relative to normal variation at that location.
* The z-score threshold is not hand-picked. It is set to a high quantile of
  z-scores measured on held-out good training images.
"""

from pathlib import Path

import cv2
import numpy as np

from decision import make_final_decision
from detection import create_cable_color_mask
from mask_cleanup import clean_defect_mask
from preprocessing import preprocess_image


ALIGN_SIZE = 128


def _read_processed(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image, preprocess_image(image)


def _gray_small(image):
    gray = cv2.cvtColor(
        np.round(np.clip(image, 0, 1) * 255).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
    return cv2.resize(gray, (ALIGN_SIZE, ALIGN_SIZE),
                      interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def estimate_alignment(image, template, max_shift=24.0, max_rotation=8.0):
    """Estimate a rigid warp that maps ``image`` onto ``template``.

    Both inputs are preprocessed RGB float images of the same size. Returns a
    2x3 matrix for ``cv2.warpAffine`` at full resolution. If registration
    fails or asks for more than ``max_shift`` pixels or ``max_rotation``
    degrees, the identity is returned.
    """
    height, width = image.shape[:2]
    identity = np.eye(2, 3, dtype=np.float32)
    warp = identity.copy()
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        _, warp = cv2.findTransformECC(
            _gray_small(template), _gray_small(image), warp,
            cv2.MOTION_EUCLIDEAN, criteria, None, 5,
        )
    except cv2.error:
        return identity

    scale_x = width / ALIGN_SIZE
    scale_y = height / ALIGN_SIZE
    warp = warp.astype(np.float32)
    warp[0, 2] *= scale_x
    warp[1, 2] *= scale_y
    angle = np.degrees(np.arctan2(warp[1, 0], warp[0, 0]))
    shift = np.hypot(warp[0, 2], warp[1, 2])
    if abs(angle) > max_rotation or shift > max_shift:
        return identity
    return warp


def warp_to_reference(image, warp):
    height, width = image.shape[:2]
    return cv2.warpAffine(
        image, warp, (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )


def warp_from_reference(mask, warp):
    height, width = mask.shape[:2]
    return cv2.warpAffine(
        mask, warp, (width, height),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


class AlignedReference:
    """Per-pixel mean and standard deviation of aligned good images."""

    def __init__(self, mean, std, template, align=True, std_floor=0.02):
        self.mean = mean
        self.std = np.maximum(std, std_floor).astype(np.float32)
        self.template = template
        self.align = align

    @classmethod
    def build(cls, train_paths, align=True, std_floor=0.02, passes=2):
        processed = [_read_processed(p)[1] for p in train_paths]
        if not processed:
            raise ValueError("No training images found.")
        stack = np.stack(processed)
        template = np.median(stack, axis=0).astype(np.float32)
        if align:
            # Re-estimate the template after aligning, so it gets sharper.
            for _ in range(passes):
                stack = np.stack([
                    warp_to_reference(image, estimate_alignment(image, template))
                    for image in processed
                ])
                template = np.median(stack, axis=0).astype(np.float32)
        mean = stack.mean(axis=0).astype(np.float32)
        std = stack.std(axis=0).astype(np.float32)
        return cls(mean, std, template, align=align, std_floor=std_floor)

    def z_map(self, processed):
        """Return (z_map, warp) for a preprocessed image."""
        warp = (estimate_alignment(processed, self.template)
                if self.align else np.eye(2, 3, dtype=np.float32))
        aligned = warp_to_reference(processed, warp)
        z = np.abs(aligned - self.mean) / self.std
        return np.max(z, axis=2), warp, aligned


def tune_z_threshold(reference, calibration_paths, pixel_quantile=0.995):
    """Pick the z-score threshold from held-out good images."""
    values = []
    for path in calibration_paths:
        z_map, _, _ = reference.z_map(_read_processed(path)[1])
        values.append(z_map[::4, ::4].ravel())
    return float(np.quantile(np.concatenate(values), pixel_quantile))


def analyze_image_improved(
    path,
    reference,
    z_threshold,
    cable_color_reference=None,
    allowed_shift=3,
    median_kernel=3,
    morphology_kernel=3,
    opening_iterations=1,
    closing_iterations=1,
    defect_area_threshold=1.0,
):
    """Run the aligned z-score pipeline on one image."""
    image, processed = _read_processed(path)
    z_map, warp, aligned = reference.z_map(processed)
    initial_mask = (z_map > z_threshold).astype(np.uint8) * 255

    if cable_color_reference is not None:
        color_mask = create_cable_color_mask(
            aligned, cable_color_reference, allowed_shift=allowed_shift,
        )
        initial_mask = cv2.bitwise_or(initial_mask, color_mask)

    cleaned = clean_defect_mask(
        initial_mask,
        median_kernel=median_kernel,
        morphology_kernel=morphology_kernel,
        opening_iterations=opening_iterations,
        closing_iterations=closing_iterations,
    )
    cleaned = warp_from_reference(cleaned, warp)
    label, original_mask, flagged = make_final_decision(
        cleaned,
        (image.shape[1], image.shape[0]),
        defect_area_threshold=defect_area_threshold,
    )
    return {
        "image": image,
        "z_map": z_map,
        "mask": original_mask,
        "label": label,
        "flagged_percentage": flagged,
    }


def build_aligned_color_reference(reference, train_paths, color_masks_fn):
    """Cable colour-occupancy reference built from aligned images."""
    occupancy = None
    for index, path in enumerate(train_paths, start=1):
        _, processed = _read_processed(path)
        _, _, aligned = reference.z_map(processed)
        masks = color_masks_fn(aligned)
        if occupancy is None:
            occupancy = {c: np.zeros(m.shape, np.float32) for c, m in masks.items()}
        for color, mask in masks.items():
            occupancy[color] += (mask.astype(np.float32) - occupancy[color]) / index
    return occupancy
