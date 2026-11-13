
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
test_dir = Path("data/transistor/test")
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# Build median reference from good training images
reference = build_median_reference(
    train_dir, max_images=20
)

# Select a good image outside the reference
good_paths = sorted(train_dir.glob("*.png"))

if len(good_paths) < 21:
    raise ValueError("Need at least 21 good images.")

good_path = good_paths[20]

# Select one defective test image
defect_paths = sorted(
    path
    for path in test_dir.glob("*/*.png")
    if path.parent.name != "good"
)

if not defect_paths:
    raise FileNotFoundError("No defective images found.")

defect_path = defect_paths[0]

print("Good image:", good_path)
print("Defective image:", defect_path)
print("Defect type:", defect_path.parent.name)


def analyze_image(path, reference, threshold=0.15):
    """
    Preprocess an image, calculate its difference
    from the reference, and create a defect mask.
    """
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    processed = preprocess_image(image)

    difference = calculate_difference(
        processed, reference
    )

    mask = create_defect_mask(
        difference, threshold
    )

    flagged = (
        np.count_nonzero(mask)
        / mask.size
        * 100
    )

    return processed, difference, mask, flagged


# Analyze both images
threshold = 0.15

good = analyze_image(
    good_path, reference, threshold
)

defective = analyze_image(
    defect_path, reference, threshold
)

# Display comparison
fig, axes = plt.subplots(2, 3, figsize=(15, 9))

results = [
    ("Good", good),
    ("Defective", defective),
]

for row, (label, result) in enumerate(results):
    image, difference, mask, flagged = result

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"{label} Image")

    axes[row, 1].imshow(
        difference,
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    axes[row, 1].set_title(
        f"{label} Difference Map"
    )

    axes[row, 2].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=255,
    )
    axes[row, 2].set_title(
        f"{label} Mask ({flagged:.2f}% flagged)"
    )

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()

# Save figure
plt.savefig(
    results_dir / "good_vs_defective.png",
    dpi=200,
    bbox_inches="tight",
)

plt.show()

# Print results
print("\nGood vs. defective comparison:")
print(f"Threshold: {threshold}")
print(f"Good flagged pixels: {good[3]:.2f}%")
print(f"Defective flagged pixels: {defective[3]:.2f}%")

print("\nSaved: results/good_vs_defective.png")
