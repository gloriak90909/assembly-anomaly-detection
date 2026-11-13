
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

from preprocessing import preprocess_image

# Find a good transistor image
image_paths = sorted(
    Path("data/transistor/train/good").glob("*.png")
)

if not image_paths:
    raise FileNotFoundError("No good transistor images found.")

# Load image and convert BGR to RGB
image = cv2.imread(str(image_paths[0]))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Preprocess
processed = preprocess_image(image)

# Display original vs processed
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(processed)
axes[1].set_title("Preprocessed Image")
axes[1].axis("off")

plt.tight_layout()
plt.show()

# Verify output
print("Shape:", processed.shape)
print("Minimum pixel value:", processed.min())
print("Maximum pixel value:", processed.max())
print("Data type:", processed.dtype)
