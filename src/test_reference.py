
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import preprocess_image
from reference import (
    build_reference,
    build_median_reference,
    calculate_difference,
)

# Directories
train_dir = Path("data/transistor/train/good")
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

image_paths = sorted(train_dir.glob("*.png"))

if len(image_paths) < 30:
    raise ValueError("Need at least 30 good training images.")

# Build references using the first 20 good images
mean_reference = build_reference(train_dir, max_images=20)
median_reference = build_median_reference(train_dir, max_images=20)

# Select a good image not included in either reference
image = cv2.imread(str(image_paths[20]))

if image is None:
    raise ValueError("Could not load good image.")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
processed = preprocess_image(image)

# Calculate differences
mean_difference = calculate_difference(
    processed, mean_reference
)
median_difference = calculate_difference(
    processed, median_reference
)

# Display comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0, 0].imshow(processed)
axes[0, 0].set_title("Good Image")

axes[0, 1].imshow(mean_reference)
axes[0, 1].set_title("Mean Reference")

axes[0, 2].imshow(
    mean_difference, cmap="gray", vmin=0, vmax=1
)
axes[0, 2].set_title("Mean Difference Map")

axes[1, 0].imshow(processed)
axes[1, 0].set_title("Same Good Image")

axes[1, 1].imshow(median_reference)
axes[1, 1].set_title("Median Reference")

axes[1, 2].imshow(
    median_difference, cmap="gray", vmin=0, vmax=1
)
axes[1, 2].set_title("Median Difference Map")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

# Save figure for presentation
plt.savefig(
    results_dir / "reference_comparison.png",
    dpi=200,
    bbox_inches="tight",
)

plt.show()

# Compare references on 10 held-out good images
mean_scores = []
median_scores = []

for path in image_paths[20:30]:
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Could not read {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processed = preprocess_image(image)

    mean_diff = calculate_difference(
        processed, mean_reference
    )
    median_diff = calculate_difference(
        processed, median_reference
    )

    mean_scores.append(mean_diff.mean())
    median_scores.append(median_diff.mean())

mean_error = float(np.mean(mean_scores))
median_error = float(np.mean(median_scores))

reduction = (mean_error - median_error) / mean_error * 100

print("\nReference comparison:")
print(f"Mean reference average difference: {mean_error:.4f}")
print(f"Median reference average difference: {median_error:.4f}")
print(f"Reduction using median: {reduction:.2f}%")
print("Saved: results/reference_comparison.png")
