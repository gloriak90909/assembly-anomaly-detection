
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Locate the folder containing good transistor images
data_dir = Path("data/transistor/train/good")

# Find all PNG images
image_paths = sorted(data_dir.glob("*.png"))

print(f"Found {len(image_paths)} good transistor images")

if not image_paths:
    raise FileNotFoundError("No images found. Check your dataset path.")

# Display the first 6 good images
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for ax, path in zip(axes.flat, image_paths[:6]):

    # Read the image
    image = cv2.imread(str(path))

    # Convert BGR to RGB for correct colors
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize to 512 x 512
    image = cv2.resize(image, (512, 512))

    # Display
    ax.imshow(image)
    ax.set_title(path.name)
    ax.axis("off")

plt.tight_layout()
plt.show()



# Path(...)	Finds the folder containing images
# glob("*.png")	Gets all PNG image files
# cv2.imread()	Loads an image
# cv2.cvtColor()	Converts BGR colors to RGB
# cv2.resize()	Resizes images to 512 × 512
# plt.imshow()	Displays an image