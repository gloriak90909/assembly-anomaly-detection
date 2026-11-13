
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from preprocessing import preprocess_image
from reference import build_reference, calculate_difference


# Use the transistor category
train_dir = Path("data/transistor/train/good")

# Build reference using 20 images initially for speed
reference = build_reference(train_dir, max_images=20)

# Load a different good image for comparison
image_paths = sorted(train_dir.glob("*.png"))

if len(image_paths) < 21:
    raise ValueError("Need at least 21 training images.")

image = cv2.imread(str(image_paths[20]))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
processed = preprocess_image(image)

# Calculate difference
difference_map = calculate_difference(processed, reference)

# Display results
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(processed)
axes[0].set_title("Good Image")

axes[1].imshow(reference)
axes[1].set_title("Mean Reference")

axes[2].imshow(difference_map, cmap="gray", vmin=0, vmax=1)
axes[2].set_title("Difference Map")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("Difference map shape:", difference_map.shape)
print("Average difference:", difference_map.mean())
print("Maximum difference:", difference_map.max())
