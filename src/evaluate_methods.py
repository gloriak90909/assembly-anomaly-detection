"""Evaluate all methods side by side on the MVTec AD test split.

Methods:
  baseline      Plain subtraction (no preprocessing), threshold 0.15, with its
                own area cutoff calibrated on held-out good training images.
  pipeline      The original five-stage classical pipeline, unchanged
                (fixed 0.15 difference threshold, no alignment).
  pipeline_v2   Classical pipeline with alignment, per-pixel z-scores, and a
                z-threshold tuned on held-out good training images.
  patchcore     ResNet-18 patch-feature nearest-neighbour detector.

Every method uses the same split: the first 80% of train/good builds the
reference or memory bank and the last 20% is held out to calibrate
thresholds. No test image is used for any threshold.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from compare_good_defective import analyze_image
from decision import make_final_decision
from detection import (
    _color_masks,
    DEFAULT_CABLE_COLOR_RANGES,
    build_cable_color_reference,
    create_defect_mask,
)
from evaluate_pipeline import (
    _build_plain_reference,
    _calculate_plain_difference,
    _mask_iou,
    _read_rgb,
    _save_failure_figure,
)
from improved_pipeline import (
    AlignedReference,
    analyze_image_improved,
    build_aligned_color_reference,
    tune_z_threshold,
)
from reference import build_reference


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("transistor", "cable")
METHODS = ("baseline", "pipeline", "pipeline_v2", "patchcore")


def image_auroc(scores, labels):
    """Threshold-free image-level AUROC (rank formulation, ties averaged)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives = labels.sum()
    negatives = (~labels).sum()
    if positives == 0 or negatives == 0:
        return float("nan")
    order = scores.argsort()
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


class Method:
    """Common interface: score(path) -> (score, mask_at_original_size)."""

    name = ""

    def calibrate(self, calibration_paths, quantile):
        scores = [self.score(p)[0] for p in calibration_paths]
        self.cutoff = float(np.quantile(scores, quantile))
        return self.cutoff

    def predict(self, path):
        score, mask = self.score(path)
        return score, ("defective" if score > self.cutoff else "good"), mask


class Baseline(Method):
    name = "baseline"

    def __init__(self, train_dir, reference_count, threshold):
        self.reference = _build_plain_reference(train_dir, reference_count)
        self.threshold = threshold

    def score(self, path):
        image = _read_rgb(path)
        difference = _calculate_plain_difference(image, self.reference)
        mask = create_defect_mask(difference, self.threshold)
        _, mask, flagged = make_final_decision(
            mask, (image.shape[1], image.shape[0]), defect_area_threshold=100
        )
        return flagged, mask


class OriginalPipeline(Method):
    name = "pipeline"

    def __init__(self, train_dir, reference_count, threshold, is_cable, args):
        self.reference = build_reference(train_dir, max_images=reference_count)
        self.cable_reference = (
            build_cable_color_reference(train_dir, max_images=reference_count)
            if is_cable else None
        )
        self.threshold = threshold
        self.args = args

    def score(self, path):
        result = analyze_image(
            path, self.reference, self.threshold,
            cable_color_reference=self.cable_reference,
            allowed_shift=self.args.allowed_shift,
            defect_area_threshold=100,
        )
        return result["flagged_percentage"], result["mask"]


class ImprovedPipeline(Method):
    name = "pipeline_v2"

    def __init__(self, train_paths, calibration_paths, is_cable, args):
        self.reference = AlignedReference.build(
            train_paths, align=not args.no_align, std_floor=args.std_floor
        )
        self.cable_reference = None
        if is_cable and not args.no_cable_color:
            self.cable_reference = build_aligned_color_reference(
                self.reference, train_paths,
                lambda image: _color_masks(image, DEFAULT_CABLE_COLOR_RANGES),
            )
        self.z_threshold = tune_z_threshold(
            self.reference, calibration_paths, args.pixel_quantile
        )
        self.args = args

    def score(self, path):
        result = analyze_image_improved(
            path, self.reference, self.z_threshold,
            cable_color_reference=self.cable_reference,
            allowed_shift=self.args.allowed_shift,
            defect_area_threshold=100,
        )
        return result["flagged_percentage"], result["mask"]


class PatchCore(Method):
    name = "patchcore"

    def __init__(self, train_paths, args):
        from patch_features import PatchFeatureDetector

        self.detector = PatchFeatureDetector(
            image_size=args.patch_image_size,
            coreset_ratio=args.coreset_ratio,
        ).fit(train_paths)

    def calibrate(self, calibration_paths, quantile):
        maps = [self.detector.score_path(p)[1] for p in calibration_paths]
        self.cutoff = float(np.quantile([m.max() for m in maps], quantile))
        # Stricter pixel cutoff: the highest pixel score seen on any
        # held-out good image, so no good pixel would be flagged.
        self.pixel_cutoff = max(self.cutoff, float(max(m.max() for m in maps)))
        return self.cutoff

    def score(self, path):
        _, score_map, score = self.detector.score_path(path)
        cutoff = getattr(self, "cutoff", np.inf)
        self.extra_masks = {
            # Pixel cutoff from the max over held-out good pixels.
            "good_max": score_map > getattr(self, "pixel_cutoff", np.inf),
            # Keep pixels within half of this image's peak score.
            "relative_half": score_map > max(cutoff, 0.5 * score),
        }
        mask = (score_map > cutoff).astype(np.uint8) * 255
        return score, mask


def _test_items(category_dir, max_test_images):
    test_dir = category_dir / "test"
    items = []
    good = sorted((test_dir / "good").glob("*.png"))
    bad = sorted(p for p in test_dir.glob("*/*.png") if p.parent.name != "good")
    if max_test_images:
        good, bad = good[:max_test_images], bad[:max_test_images]
    for path in good:
        items.append((path, None))
    for path in bad:
        truth_path = (category_dir / "ground_truth" / path.parent.name
                      / f"{path.stem}_mask.png")
        items.append((path, truth_path))
    return items


def evaluate_category(category_dir, methods_to_run, args):
    train_dir = category_dir / "train" / "good"
    train_paths = sorted(train_dir.glob("*.png"))
    if args.reference_images:
        train_paths = train_paths[:args.reference_images]
    calibration_count = max(1, int(np.ceil(len(train_paths) * 0.2)))
    reference_paths = train_paths[:-calibration_count]
    calibration_paths = train_paths[-calibration_count:]
    is_cable = category_dir.name == "cable"

    builders = {
        "baseline": lambda: Baseline(
            train_dir, len(reference_paths), args.difference_threshold),
        "pipeline": lambda: OriginalPipeline(
            train_dir, len(reference_paths), args.difference_threshold,
            is_cable, args),
        "pipeline_v2": lambda: ImprovedPipeline(
            reference_paths, calibration_paths, is_cable, args),
        "patchcore": lambda: PatchCore(reference_paths, args),
    }

    items = _test_items(category_dir, args.max_test_images)
    results = {}
    rows = []
    for name in methods_to_run:
        start = time.time()
        method = builders[name]()
        cutoff = method.calibrate(calibration_paths, args.calibration_good_quantile)
        fit_seconds = time.time() - start

        scores, labels, ious = [], [], []
        extra_ious = {}
        tp = fp = n_good = n_bad = 0
        failures = []
        for path, truth_path in items:
            score, label, mask = method.predict(path)
            is_defect = truth_path is not None
            scores.append(score)
            labels.append(is_defect)
            iou = None
            truth = None
            if is_defect:
                truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE)
                if truth is None:
                    raise FileNotFoundError(truth_path)
                iou = _mask_iou(mask, truth)
                ious.append(iou)
                for variant, extra in getattr(method, "extra_masks", {}).items():
                    extra_ious.setdefault(variant, []).append(
                        _mask_iou(extra, truth))
                n_bad += 1
                tp += label == "defective"
            else:
                n_good += 1
                fp += label == "defective"
            reason = ""
            if is_defect and label == "good":
                reason = "missed_defect"
            elif not is_defect and label == "defective":
                reason = "false_alarm"
            elif is_defect and iou < 0.5:
                reason = "low_mask_iou"
            row = {
                "category": category_dir.name,
                "method": name,
                "image": str(path.relative_to(category_dir)),
                "ground_truth_label": "defective" if is_defect else "good",
                "predicted_label": label,
                "score": score,
                "mask_iou": iou,
                "failure_reason": reason,
            }
            rows.append(row)
            if reason and len(failures) < 6 and (
                    reason != "low_mask_iou"
                    or sum(f["row"]["failure_reason"] == "low_mask_iou"
                           for f in failures) < 2):
                failures.append({
                    "row": row, "image": _read_rgb(path), "prediction": mask,
                    "truth": truth, "is_defect": is_defect,
                })

        summary = {
            "recall": tp / n_bad,
            "false_alarm_rate": fp / n_good,
            "mean_iou": float(np.mean(ious)),
            "image_auroc": image_auroc(scores, labels),
            "cutoff": cutoff,
            "good_count": n_good,
            "defect_count": n_bad,
            "seconds": round(time.time() - start, 1),
            "fit_seconds": round(fit_seconds, 1),
        }
        for variant, values in extra_ious.items():
            summary[f"mean_iou_{variant}"] = float(np.mean(values))
        if name == "pipeline_v2":
            summary["z_threshold"] = method.z_threshold
        results[name] = summary
        print(f"  {name:12s} recall={summary['recall']:.3f} "
              f"FA={summary['false_alarm_rate']:.3f} "
              f"IoU={summary['mean_iou']:.3f} "
              f"AUROC={summary['image_auroc']:.3f} "
              + "".join(f"IoU[{k[9:]}]={v:.3f} " for k, v in summary.items()
                        if k.startswith("mean_iou_"))
              + 
              f"({summary['seconds']}s)", flush=True)
        if args.save_figures:
            _save_failure_figure(
                f"{category_dir.name} {name}", failures,
                args.output_dir / f"{category_dir.name}_{name}_failure_cases.png",
            )
    return results, rows, len(reference_paths), calibration_count


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "results" / "methods")
    parser.add_argument("--reference-images", type=int, default=None)
    parser.add_argument("--max-test-images", type=int, default=None)
    parser.add_argument("--calibration-good-quantile", type=float, default=0.9)
    parser.add_argument("--difference-threshold", type=float, default=0.15)
    parser.add_argument("--allowed-shift", type=int, default=3)
    parser.add_argument("--pixel-quantile", type=float, default=0.995,
                        help="pipeline_v2: quantile of held-out good z-scores "
                             "used as the pixel threshold.")
    parser.add_argument("--std-floor", type=float, default=0.02)
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--no-cable-color", action="store_true")
    parser.add_argument("--patch-image-size", type=int, default=256)
    parser.add_argument("--coreset-ratio", type=float, default=0.1)
    parser.add_argument("--no-figures", dest="save_figures",
                        action="store_false")
    args = parser.parse_args()
    if not 0 < args.calibration_good_quantile <= 1:
        parser.error("--calibration-good-quantile must be in (0, 1].")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    categories = CATEGORIES if args.category == "all" else (args.category,)
    all_results, all_rows = {}, []
    for category in categories:
        print(f"\n{category}", flush=True)
        results, rows, ref_count, cal_count = evaluate_category(
            args.data_dir / category, args.methods, args)
        all_results[category] = {
            "reference_images": ref_count,
            "calibration_images": cal_count,
            "methods": results,
        }
        all_rows.extend(rows)

    metrics_path = args.output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["category", "method", "recall", "false_alarm_rate",
                  "mean_iou", "image_auroc", "cutoff", "good_count",
                  "defect_count"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for category, result in all_results.items():
            for name, summary in result["methods"].items():
                writer.writerow({"category": category, "method": name, **summary})
    with (args.output_dir / "predictions.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    config = {k: (str(v) if isinstance(v, Path) else v)
              for k, v in vars(args).items()}
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": config, "results": all_results}, handle, indent=2)
        handle.write("\n")
    print(f"\nSaved {metrics_path}")


if __name__ == "__main__":
    main()
