
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import preprocess_image
from reference import (
    build_median_reference,
    calculate_difference,
)
from detection import create_defect_mask

# Directories
train_dir = Path("data/transistor/train/good")
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

image_paths = sorted(train_dir.glob("*.png"))

if len(image_paths) < 21:
    raise ValueError("Need at least 21 good training images.")

# Build median reference from first 20 images
reference = build_median_reference(
    train_dir, max_images=20
)

# Load a separate good image
image = cv2.imread(str(image_paths[20]))

if image is None:
    raise ValueError("Could not load test image.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Preprocess
processed = preprocess_image(image)

# Calculate difference
difference = calculate_difference(
    processed, reference
)

# Create binary mask
threshold = 0.15
mask = create_defect_mask(difference, threshold)

# Display results
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(processed)
axes[0].set_title("Good Image")

axes[1].imshow(
    difference, cmap="gray", vmin=0, vmax=1
)
axes[1].set_title("Difference Map")

axes[2].imshow(
    mask, cmap="gray", vmin=0, vmax=255
)
axes[2].set_title(
    f"Binary Defect Mask (T={threshold})"
)

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# Save figure for presentation
plt.savefig(
    results_dir / "threshold_detection.png",
    dpi=200,
    bbox_inches="tight",
)

plt.show()

# Calculate flagged pixels
flagged = np.count_nonzero(mask) / mask.size * 100

print(f"\nFlagged pixels at T={threshold}: {flagged:.2f}%")

# Compare thresholds
print("\nThreshold comparison:")

for test_threshold in [0.10, 0.15, 0.20, 0.25]:
    test_mask = create_defect_mask(
        difference, test_threshold
    )

    flagged = (
        np.count_nonzero(test_mask)
        / test_mask.size
        * 100
    )

    print(
        f"Threshold {test_threshold}: "
        f"{flagged:.2f}% flagged"
    )

print("Saved: results/threshold_detection.png")
