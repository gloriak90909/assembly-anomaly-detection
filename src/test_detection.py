
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import preprocess_image
from reference import build_median_reference, calculate_difference
from detection import create_defect_mask

train_dir = Path("data/transistor/train/good")
paths = sorted(train_dir.glob("*.png"))

# First 20 images build the reference
reference = build_median_reference(train_dir, max_images=20)

# Use an image not included in the reference
image = cv2.imread(str(paths[20]))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
processed = preprocess_image(image)

# Calculate difference and binary mask
difference = calculate_difference(processed, reference)
mask = create_defect_mask(difference, threshold=0.15)

# Show the results
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(processed)
axes[0].set_title("Good Image")

axes[1].imshow(difference, cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Difference Map")

axes[2].imshow(mask, cmap="gray", vmin=0, vmax=255)
axes[2].set_title("Binary Defect Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

flagged = np.count_nonzero(mask) / mask.size * 100
print(f"Flagged pixels: {flagged:.2f}%")
