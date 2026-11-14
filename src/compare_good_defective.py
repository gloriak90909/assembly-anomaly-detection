import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from detection import (
    build_cable_color_reference,
    create_cable_color_mask,
    create_defect_mask,
)
from preprocessing import preprocess_image
from reference import build_reference, calculate_difference


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analyze_image(
    path,
    reference,
    threshold,
    cable_color_reference=None,
    allowed_shift=3,
):
    """Run preprocessing, reference subtraction, and mask generation."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processed = preprocess_image(image)
    difference = calculate_difference(processed, reference)
    mask = create_defect_mask(difference, threshold)

    if cable_color_reference is not None:
        color_mask = create_cable_color_mask(
            processed,
            cable_color_reference,
            allowed_shift=allowed_shift,
        )
        mask = cv2.bitwise_or(mask, color_mask)

    flagged = np.count_nonzero(mask) / mask.size * 100
    return processed, difference, mask, flagged


def _show_comparison(results, category, output_path, threshold):
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for row, (label, path, result) in enumerate(results):
        image, difference, mask, flagged = result
        overlay = image.copy()
        overlay[mask > 0] = (
            0.55 * overlay[mask > 0] + 0.45 * np.array([1.0, 0.0, 0.0])
        )

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{label}: {path.name}")
        axes[row, 1].imshow(difference, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("Difference map")
        axes[row, 2].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].set_title(f"Binary mask ({flagged:.2f}% flagged)")
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title("Mask overlay")

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"{category.title()} | difference threshold={threshold}")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Compare one good and one defective MVTec test image."
    )
    parser.add_argument(
        "--category",
        choices=("transistor", "cable"),
        default="transistor",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory containing the transistor/ and cable/ folders.",
    )
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--reference-images", type=int, default=None)
    parser.add_argument("--good-index", type=int, default=0)
    parser.add_argument("--defect-index", type=int, default=0)
    parser.add_argument(
        "--allowed-shift",
        type=int,
        default=3,
        help="Cable color-position tolerance in pixels after resizing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Figure output path (default: results/<category>_comparison.png).",
    )
    args = parser.parse_args()

    category_dir = args.data_dir / args.category
    train_dir = category_dir / "train" / "good"
    test_dir = category_dir / "test"
    good_paths = sorted((test_dir / "good").glob("*.png"))
    defect_paths = sorted(
        path
        for path in test_dir.glob("*/*.png")
        if path.parent.name != "good"
    )
    if not good_paths:
        raise FileNotFoundError(f"No good test images found in {test_dir / 'good'}.")
    if not defect_paths:
        raise FileNotFoundError(f"No defective test images found in {test_dir}.")
    if not 0 <= args.good_index < len(good_paths):
        raise IndexError(f"--good-index must be in [0, {len(good_paths) - 1}].")
    if not 0 <= args.defect_index < len(defect_paths):
        raise IndexError(
            f"--defect-index must be in [0, {len(defect_paths) - 1}]."
        )

    reference = build_reference(train_dir, max_images=args.reference_images)
    cable_color_reference = None
    if args.category == "cable":
        cable_color_reference = build_cable_color_reference(
            train_dir,
            max_images=args.reference_images,
        )

    selected = [
        ("Good", good_paths[args.good_index]),
        ("Defective", defect_paths[args.defect_index]),
    ]
    results = [
        (
            label,
            path,
            analyze_image(
                path,
                reference,
                args.threshold,
                cable_color_reference=cable_color_reference,
                allowed_shift=args.allowed_shift,
            ),
        )
        for label, path in selected
    ]

    output_path = args.output or (
        PROJECT_ROOT / "results" / f"{args.category}_comparison.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _show_comparison(results, args.category, output_path, args.threshold)

    print(f"Reference images: {args.reference_images or 'all good training images'}")
    print(f"Difference threshold: {args.threshold}")
    for label, path, result in results:
        print(
            f"{label} ({path.parent.name}/{path.name}): "
            f"{result[3]:.2f}% of pixels flagged"
        )
    print(f"Saved comparison: {output_path}")


if __name__ == "__main__":
    main()
