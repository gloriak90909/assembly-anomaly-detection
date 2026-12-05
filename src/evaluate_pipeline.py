import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from compare_good_defective import analyze_image
from detection import (
    build_cable_color_reference,
    create_defect_mask,
)
from decision import make_final_decision
from reference import build_reference


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("transistor", "cable")
FAILURE_CASE_LIMIT = 6
IOU_FAILURE_THRESHOLD = 0.5


def _read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _build_plain_reference(train_dir, max_images=None):
    paths = sorted(Path(train_dir).glob("*.png"))
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise FileNotFoundError(f"No good training images found in {train_dir}.")

    reference = None
    for index, path in enumerate(paths, start=1):
        image = _read_rgb(path)
        resized = cv2.resize(image, (512, 512)).astype(np.float32) / 255.0
        if reference is None:
            reference = np.zeros_like(resized)
        reference += (resized - reference) / index
    return reference


def _calculate_plain_difference(image, reference):
    resized = cv2.resize(image, (512, 512)).astype(np.float32) / 255.0
    return np.max(np.abs(resized - reference), axis=2)


def _mask_iou(prediction, truth):
    predicted = prediction > 0
    actual = truth > 0
    union = np.count_nonzero(predicted | actual)
    if union == 0:
        return 1.0
    return np.count_nonzero(predicted & actual) / union


def _new_counts():
    return {
        "good": 0,
        "false_positives": 0,
        "defects": 0,
        "true_positives": 0,
        "ious": [],
    }


def _record_result(counts, is_defect, label, prediction=None, truth=None):
    predicted_defective = label == "defective"
    if is_defect:
        counts["defects"] += 1
        counts["true_positives"] += int(predicted_defective)
        if prediction is not None and truth is not None:
            counts["ious"].append(_mask_iou(prediction, truth))
    else:
        counts["good"] += 1
        counts["false_positives"] += int(predicted_defective)


def _summary(counts):
    if counts["good"] == 0 or counts["defects"] == 0:
        raise ValueError("Evaluation requires both good and defective test images.")
    return {
        "recall": counts["true_positives"] / counts["defects"],
        "false_alarm_rate": counts["false_positives"] / counts["good"],
        "mean_iou": (
            float(np.mean(counts["ious"])) if counts["ious"] else float("nan")
        ),
        "good_count": counts["good"],
        "defect_count": counts["defects"],
    }


def _evaluate_category(
    category_dir,
    max_reference_images,
    max_test_images,
    difference_threshold,
    defect_area_threshold,
    calibration_good_quantile,
    median_kernel,
    morphology_kernel,
    opening_iterations,
    closing_iterations,
    allowed_shift,
):
    train_dir = category_dir / "train" / "good"
    test_dir = category_dir / "test"
    ground_truth_dir = category_dir / "ground_truth"
    train_paths = sorted(train_dir.glob("*.png"))
    if max_reference_images is not None:
        train_paths = train_paths[:max_reference_images]
    if not train_paths:
        raise FileNotFoundError(f"No good training images found in {train_dir}.")

    calibration_paths = []
    reference_image_count = len(train_paths)
    if calibration_good_quantile is not None:
        if len(train_paths) < 2:
            raise ValueError(
                "At least two good training images are required for calibration."
            )
        calibration_count = max(1, int(np.ceil(len(train_paths) * 0.2)))
        reference_image_count -= calibration_count
        calibration_paths = train_paths[reference_image_count:]

    reference = build_reference(
        train_dir, max_images=reference_image_count
    )
    plain_reference = _build_plain_reference(
        train_dir, max_images=reference_image_count
    )
    cable_reference = None
    if category_dir.name == "cable":
        cable_reference = build_cable_color_reference(
            train_dir, max_images=reference_image_count
        )

    selected_area_threshold = defect_area_threshold
    if calibration_good_quantile is not None:
        calibration_scores = [
            analyze_image(
                path,
                reference,
                difference_threshold,
                cable_color_reference=cable_reference,
                allowed_shift=allowed_shift,
                median_kernel=median_kernel,
                morphology_kernel=morphology_kernel,
                opening_iterations=opening_iterations,
                closing_iterations=closing_iterations,
                defect_area_threshold=100,
            )["flagged_percentage"]
            for path in calibration_paths
        ]
        selected_area_threshold = float(
            np.quantile(calibration_scores, calibration_good_quantile)
        )
        # The baseline gets its own cutoff from the same held-out images,
        # so it is not judged with a cutoff tuned for the full pipeline.
        baseline_calibration_scores = []
        for path in calibration_paths:
            calibration_image = _read_rgb(path)
            _, _, flagged = make_final_decision(
                create_defect_mask(
                    _calculate_plain_difference(
                        calibration_image, plain_reference
                    ),
                    difference_threshold,
                ),
                (calibration_image.shape[1], calibration_image.shape[0]),
                defect_area_threshold=100,
            )
            baseline_calibration_scores.append(flagged)
        baseline_area_threshold = float(
            np.quantile(baseline_calibration_scores, calibration_good_quantile)
        )
    else:
        baseline_area_threshold = defect_area_threshold

    final_counts = _new_counts()
    baseline_counts = _new_counts()
    image_results = []
    failure_candidates = {
        "missed_defect": [],
        "false_alarm": [],
        "low_mask_iou": [],
    }
    for is_defect, image_dir in (
        (False, test_dir / "good"),
        (True, None),
    ):
        if is_defect:
            image_paths = sorted(
                path for path in test_dir.glob("*/*.png")
                if path.parent.name != "good"
            )
        else:
            image_paths = sorted(image_dir.glob("*.png"))
        if max_test_images is not None:
            image_paths = image_paths[:max_test_images]
        if not image_paths:
            raise FileNotFoundError(
                f"No {'defective' if is_defect else 'good'} test images found "
                f"in {test_dir}."
            )

        for path in image_paths:
            image = _read_rgb(path)
            final = analyze_image(
                path,
                reference,
                difference_threshold,
                cable_color_reference=cable_reference,
                allowed_shift=allowed_shift,
                median_kernel=median_kernel,
                morphology_kernel=morphology_kernel,
                opening_iterations=opening_iterations,
                closing_iterations=closing_iterations,
                defect_area_threshold=selected_area_threshold,
            )

            baseline_difference = _calculate_plain_difference(
                image, plain_reference
            )
            baseline_mask = create_defect_mask(
                baseline_difference, difference_threshold
            )
            baseline_label, baseline_mask, _ = make_final_decision(
                baseline_mask,
                (image.shape[1], image.shape[0]),
                defect_area_threshold=baseline_area_threshold,
            )

            truth = None
            iou = None
            if is_defect:
                truth_path = (
                    ground_truth_dir
                    / path.parent.name
                    / f"{path.stem}_mask.png"
                )
                truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE)
                if truth is None:
                    raise FileNotFoundError(
                        f"Cannot read ground-truth mask: {truth_path}"
                    )
                if truth.shape != image.shape[:2]:
                    raise ValueError(
                        f"Ground-truth mask size {truth.shape} does not match "
                        f"image size {image.shape[:2]}: {truth_path}"
                    )
                iou = _mask_iou(final["mask"], truth)

            _record_result(
                final_counts,
                is_defect,
                final["label"],
                final["mask"] if is_defect else None,
                truth,
            )
            _record_result(
                baseline_counts,
                is_defect,
                baseline_label,
                baseline_mask if is_defect else None,
                truth,
            )
            reason = None
            if is_defect and final["label"] == "good":
                reason = "missed_defect"
            elif not is_defect and final["label"] == "defective":
                reason = "false_alarm"
            elif is_defect and iou < IOU_FAILURE_THRESHOLD:
                reason = "low_mask_iou"

            row = {
                "category": category_dir.name,
                "image": str(path.relative_to(category_dir)),
                "ground_truth_label": "defective" if is_defect else "good",
                "predicted_label": final["label"],
                "flagged_percentage": final["flagged_percentage"],
                "mask_iou": iou,
                "failure_reason": reason or "",
                "baseline_prediction": baseline_label,
            }
            image_results.append(row)
            if reason:
                candidates = failure_candidates[reason]
                candidates.append(
                    {
                        "row": row,
                        "image": image,
                        "prediction": final["mask"],
                        "truth": truth,
                        "is_defect": is_defect,
                    }
                )
                candidates.sort(
                    key=lambda example: (
                        example["row"]["mask_iou"]
                        if example["row"]["mask_iou"] is not None
                        else 0
                    )
                )
                del candidates[FAILURE_CASE_LIMIT:]
    failure_examples = []
    selected_ids = set()
    for reason in ("missed_defect", "false_alarm", "low_mask_iou"):
        matching = failure_candidates[reason]
        matching.sort(
            key=lambda example: (
                example["row"]["mask_iou"]
                if example["row"]["mask_iou"] is not None
                else 0
            )
        )
        for example in matching[:2]:
            failure_examples.append(example)
            selected_ids.add(id(example))
    if len(failure_examples) < FAILURE_CASE_LIMIT:
        remaining = [
            example
            for examples in failure_candidates.values()
            for example in examples
            if id(example) not in selected_ids
        ]
        remaining.sort(
            key=lambda example: (
                example["row"]["failure_reason"] == "low_mask_iou",
                example["row"]["mask_iou"]
                if example["row"]["mask_iou"] is not None
                else 0,
            )
        )
        failure_examples.extend(
            remaining[:FAILURE_CASE_LIMIT - len(failure_examples)]
        )

    return (
        _summary(final_counts),
        _summary(baseline_counts),
        image_results,
        failure_examples,
        selected_area_threshold,
        len(calibration_paths),
    )


def _save_failure_figure(category, examples, output_path):
    rows = max(1, len(examples))
    fig, axes = plt.subplots(rows, 4, figsize=(16, 4 * rows), squeeze=False)
    if not examples:
        axes[0, 0].text(0.5, 0.5, "No failures found", ha="center", va="center")
        for ax in axes.flat:
            ax.axis("off")
    else:
        for row_index, example in enumerate(examples):
            image = example["image"]
            prediction = example["prediction"]
            overlay = image.copy()
            overlay[prediction > 0] = (
                0.55 * overlay[prediction > 0]
                + 0.45 * np.array([255.0, 0.0, 0.0])
            )
            axes[row_index, 0].imshow(image)
            axes[row_index, 0].set_title(
                f"{example['row']['image']} ({example['row']['failure_reason']})"
            )
            if example["is_defect"]:
                axes[row_index, 1].imshow(example["truth"], cmap="gray")
                axes[row_index, 1].set_title("Ground-truth mask")
            else:
                axes[row_index, 1].imshow(np.zeros(image.shape[:2]), cmap="gray")
                axes[row_index, 1].set_title("Good image (no defect mask)")
            axes[row_index, 2].imshow(prediction, cmap="gray", vmin=0, vmax=255)
            iou = example["row"]["mask_iou"]
            iou_text = f", IoU={iou:.3f}" if iou is not None else ""
            axes[row_index, 2].set_title(
                f"Predicted mask: {example['row']['predicted_label']}{iou_text}"
            )
            axes[row_index, 3].imshow(overlay)
            axes[row_index, 3].set_title("Prediction overlay")
            for ax in axes[row_index]:
                ax.axis("off")
    fig.suptitle(f"{category.title()} pipeline failure cases", y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _write_evaluation_results(output_dir, categories, config, results):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    failure_rows = []
    for category, result in results.items():
        for method in ("pipeline", "baseline"):
            metrics_rows.append(
                {
                    "category": category,
                    "method": method,
                    **result[method],
                }
            )
        failure_rows.extend(result["image_results"])
        _save_failure_figure(
            category,
            result["failures"],
            output_dir / f"{category}_failure_cases.png",
        )

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        fieldnames = [
            "category",
            "method",
            "recall",
            "false_alarm_rate",
            "mean_iou",
            "good_count",
            "defect_count",
        ]
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_rows)

    predictions_path = output_dir / "predictions.csv"
    if failure_rows:
        with predictions_path.open(
            "w", newline="", encoding="utf-8"
        ) as predictions_file:
            writer = csv.DictWriter(
                predictions_file, fieldnames=list(failure_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(failure_rows)

    failures_path = output_dir / "failure_cases.csv"
    failures = [row for row in failure_rows if row["failure_reason"]]
    with failures_path.open("w", newline="", encoding="utf-8") as failures_file:
        fieldnames = list(failure_rows[0].keys()) if failure_rows else [
            "category",
            "image",
            "ground_truth_label",
            "predicted_label",
            "flagged_percentage",
            "mask_iou",
            "failure_reason",
            "baseline_prediction",
        ]
        writer = csv.DictWriter(failures_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failures)

    json_path = output_dir / "metrics.json"
    serializable_results = {
        category: {
            "pipeline": result["pipeline"],
            "baseline": result["baseline"],
            "selected_area_threshold": result["selected_area_threshold"],
            "calibration_good_count": result["calibration_good_count"],
            "calibration_good_quantile": result["calibration_good_quantile"],
            "failure_cases": [
                example["row"] for example in result["failures"]
            ],
        }
        for category, result in results.items()
    }
    with json_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(
            {"config": config, "results": serializable_results},
            metrics_file,
            indent=2,
        )
        metrics_file.write("\n")

    return metrics_path, predictions_path, failures_path, json_path


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the full pipeline against plain-subtraction baseline."
    )
    parser.add_argument(
        "--category",
        choices=(*CATEGORIES, "all"),
        default="all",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
    )
    parser.add_argument("--reference-images", type=int, default=None)
    parser.add_argument(
        "--max-test-images",
        type=int,
        default=None,
        help="Optional per-class cap for a quick smoke test.",
    )
    parser.add_argument("--difference-threshold", type=float, default=0.15)
    parser.add_argument("--defect-area-threshold", type=float, default=1.0)
    parser.add_argument(
        "--calibration-good-quantile",
        type=float,
        default=None,
        help=(
            "Set the decision cutoff to this quantile of held-out good-training "
            "mask areas; takes precedence over --defect-area-threshold."
        ),
    )
    parser.add_argument("--median-kernel", type=int, default=3)
    parser.add_argument("--morphology-kernel", type=int, default=3)
    parser.add_argument("--opening-iterations", type=int, default=1)
    parser.add_argument("--closing-iterations", type=int, default=1)
    parser.add_argument("--allowed-shift", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory for metrics, predictions, and failure-case figures.",
    )
    args = parser.parse_args()

    if args.max_test_images is not None and args.max_test_images <= 0:
        parser.error("--max-test-images must be positive.")
    if args.reference_images is not None and args.reference_images <= 0:
        parser.error("--reference-images must be positive.")
    if (args.calibration_good_quantile is not None
            and not 0 < args.calibration_good_quantile < 1):
        parser.error("--calibration-good-quantile must be between 0 and 1.")

    categories = CATEGORIES if args.category == "all" else (args.category,)
    config = {
        "categories": list(categories),
        "reference_images": args.reference_images,
        "max_test_images_per_class": args.max_test_images,
        "difference_threshold": args.difference_threshold,
        "defect_area_threshold": args.defect_area_threshold,
        "calibration_good_quantile": args.calibration_good_quantile,
        "median_kernel": args.median_kernel,
        "morphology_kernel": args.morphology_kernel,
        "opening_iterations": args.opening_iterations,
        "closing_iterations": args.closing_iterations,
        "allowed_shift": args.allowed_shift,
    }
    results = {}
    for category in categories:
        category_dir = args.data_dir / category
        (
            final,
            baseline,
            image_results,
            failures,
            selected_area_threshold,
            calibration_count,
        ) = _evaluate_category(
            category_dir,
            args.reference_images,
            args.max_test_images,
            args.difference_threshold,
            args.defect_area_threshold,
            args.calibration_good_quantile,
            args.median_kernel,
            args.morphology_kernel,
            args.opening_iterations,
            args.closing_iterations,
            args.allowed_shift,
        )
        results[category] = {
            "pipeline": final,
            "baseline": baseline,
            "image_results": image_results,
            "failures": failures,
            "selected_area_threshold": selected_area_threshold,
            "calibration_good_count": calibration_count,
            "calibration_good_quantile": args.calibration_good_quantile,
        }
        print(f"\n{category.title()} ({final['good_count']} good, "
              f"{final['defect_count']} defective)")
        print(
            f"Decision area cutoff: {selected_area_threshold:.3f}%"
            + (
                f" (calibrated on {calibration_count} held-out good training "
                f"images at q={args.calibration_good_quantile:.2f})"
                if calibration_count
                else ""
            )
        )
        print("Method       Recall   False alarms   Mean defect-mask IoU")
        print(
            f"Full pipeline {final['recall']:.3f}    "
            f"{final['false_alarm_rate']:.3f}          {final['mean_iou']:.3f}"
        )
        print(
            f"Baseline      {baseline['recall']:.3f}    "
            f"{baseline['false_alarm_rate']:.3f}          "
            f"{baseline['mean_iou']:.3f}"
        )
        print(f"Failure examples retained: {len(failures)}")

    paths = _write_evaluation_results(args.output_dir, categories, config, results)
    print("\nSaved evaluation artifacts:")
    for path in paths:
        print(f"  {path}")
    for category in categories:
        print(f"  {args.output_dir / f'{category}_failure_cases.png'}")


if __name__ == "__main__":
    main()
