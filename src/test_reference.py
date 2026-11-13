
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from preprocessing import preprocess_image
from reference import (
    build_reference,
    build_median_reference,
    calculate_difference,
)

train_dir = Path("data/transistor/train/good")

# Build both reference images using the same 20 images
mean_reference = build_reference(train_dir, max_images=20)
median_reference = build_median_reference(train_dir, max_images=20)

# Select a good image NOT included in either reference
image_paths = sorted(train_dir.glob("*.png"))

image = cv2.imread(str(image_paths[20]))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
processed = preprocess_image(image)

# Calculate differences using each reference
mean_difference = calculate_difference(processed, mean_reference)
median_difference = calculate_difference(processed, median_reference)

# Display all results
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

axes[0, 0].imshow(processed)
axes[0, 0].set_title("Good Image")

axes[0, 1].imshow(mean_reference)
axes[0, 1].set_title("Mean Reference")

axes[0, 2].imshow(mean_difference, cmap="gray", vmin=0, vmax=1)
axes[0, 2].set_title("Mean Difference Map")

axes[1, 0].imshow(processed)
axes[1, 0].set_title("Same Good Image")

axes[1, 1].imshow(median_reference)
axes[1, 1].set_title("Median Reference")

axes[1, 2].imshow(median_difference, cmap="gray", vmin=0, vmax=1)
axes[1, 2].set_title("Median Difference Map")


for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.show()

# Compare numerical differences
print("Mean reference average difference:", mean_difference.mean())
print("Median reference average difference:", median_difference.mean())


# Compare both references across 10 held-out good images
print("\nComparing mean vs median on good images:")

mean_scores = []
median_scores = []

for path in image_paths[20:30]:
    image = cv2.imread(str(path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processed = preprocess_image(image)

    mean_diff = calculate_difference(processed, mean_reference)
    median_diff = calculate_difference(processed, median_reference)

    mean_scores.append(mean_diff.mean())
    median_scores.append(median_diff.mean())

print(f"Mean reference average error: {sum(mean_scores)/len(mean_scores):.4f}")
print(f"Median reference average error: {sum(median_scores)/len(median_scores):.4f}")
