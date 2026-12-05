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
from decision import make_final_decision
from mask_cleanup import clean_defect_mask
from preprocessing import preprocess_image
from reference import build_reference, calculate_difference


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def analyze_image(
    path,
    reference,
    threshold,
    cable_color_reference=None,
    allowed_shift=3,
    cleanup=True,
    median_kernel=3,
    morphology_kernel=3,
    opening_iterations=1,
    closing_iterations=1,
    defect_area_threshold=1.0,
    use_cable_color=True,
):
    """Run the full pipeline and return masks plus the part-level decision."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    processed = preprocess_image(image)
    difference = calculate_difference(processed, reference)
    initial_mask = create_defect_mask(difference, threshold)

    if use_cable_color and cable_color_reference is not None:
        color_mask = create_cable_color_mask(
            processed,
            cable_color_reference,
            allowed_shift=allowed_shift,
        )
        initial_mask = cv2.bitwise_or(initial_mask, color_mask)

    cleaned_mask = clean_defect_mask(
        initial_mask,
        enabled=cleanup,
        median_kernel=median_kernel,
        morphology_kernel=morphology_kernel,
        opening_iterations=opening_iterations,
        closing_iterations=closing_iterations,
    )
    label, original_mask, flagged_percentage = make_final_decision(
        cleaned_mask,
        (image.shape[1], image.shape[0]),
        defect_area_threshold=defect_area_threshold,
    )
    return {
        "image": image,
        "processed": processed,
        "difference": difference,
        "initial_mask": initial_mask,
        "cleaned_mask": cleaned_mask,
        "mask": original_mask,
        "label": label,
        "flagged_percentage": flagged_percentage,
    }


def _show_comparison(results, category, output_path, threshold):
    fig, axes = plt.subplots(2, 5, figsize=(21, 9))
    for row, (label, path, result) in enumerate(results):
        image = result["image"]
        mask = result["mask"]
        overlay = image.copy()
        overlay[mask > 0] = (
            0.55 * overlay[mask > 0]
            + 0.45 * np.array([255.0, 0.0, 0.0])
        )

        axes[row, 0].imshow(result["processed"])
        axes[row, 0].set_title(f"{label}: {path.name}")
        axes[row, 1].imshow(result["difference"], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("Difference map")
        axes[row, 2].imshow(result["initial_mask"], cmap="gray", vmin=0, vmax=255)
        axes[row, 2].set_title("Initial mask")
        axes[row, 3].imshow(result["cleaned_mask"], cmap="gray", vmin=0, vmax=255)
        axes[row, 3].set_title(
            f"Cleaned mask ({result['flagged_percentage']:.2f}% flagged)"
        )
        axes[row, 4].imshow(overlay)
        axes[row, 4].set_title(
            f"{result['label'].title()} decision and original-size overlay"
        )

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
    parser.add_argument(
        "--defect-area-threshold",
        type=float,
        default=1.0,
        help="Flag as defective when this percentage of mask pixels is exceeded.",
    )
    parser.add_argument("--reference-images", type=int, default=None)
    parser.add_argument("--good-index", type=int, default=0)
    parser.add_argument("--defect-index", type=int, default=0)
    parser.add_argument(
        "--allowed-shift",
        type=int,
        default=3,
        help="Cable color-position tolerance in pixels after resizing.",
    )
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--median-kernel", type=int, default=3)
    parser.add_argument("--morphology-kernel", type=int, default=3)
    parser.add_argument("--opening-iterations", type=int, default=1)
    parser.add_argument("--closing-iterations", type=int, default=1)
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
                cleanup=not args.no_cleanup,
                median_kernel=args.median_kernel,
                morphology_kernel=args.morphology_kernel,
                opening_iterations=args.opening_iterations,
                closing_iterations=args.closing_iterations,
                defect_area_threshold=args.defect_area_threshold,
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
    print(f"Defective if flagged area > {args.defect_area_threshold:.2f}%")
    for label, path, result in results:
        print(
            f"{label} ({path.parent.name}/{path.name}): "
            f"prediction={result['label']}, "
            f"flagged={result['flagged_percentage']:.2f}%"
        )
    print(f"Saved comparison: {output_path}")


if __name__ == "__main__":
    main()
