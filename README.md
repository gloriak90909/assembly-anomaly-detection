# Visual Detection of Assembly Anomalies in Manufactured Products

**Team:** Gloria Kim and Lylan Bui

This project develops a visual inspection system that detects assembly mistakes in overhead photos and highlights where they occur. The system compares transistors and cables with correctly assembled examples to spot defects such as bent leads and swapped wires. The team uses the transistor and cable categories from MVTec AD to measure how often the system catches defects, how often it flags good parts, and how accurately it marks the affected area.

## Setup

From the repository root, use Python 3.12 to install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` in place of the `source` command.

## Quick evaluation

Download five good training images, two test images, and the matching defect mask:

```text
hf download foersben/mvtec-ad --repo-type dataset --revision c75b39616f84db43677bcc8228caaafaf5096d7f --include "transistor/train/good/00[0-4].png" --include "transistor/test/good/000.png" --include "transistor/test/bent_lead/000.png" --include "transistor/ground_truth/bent_lead/000_mask.png" --local-dir data/quick
```

```text
python src/evaluate_pipeline.py --category transistor --data-dir data/quick --reference-images 5 --max-test-images 1 --output-dir results/quick
```

Look for `results/quick/metrics.csv` for recall, false-alarm rate, and mean mask IoU. This two-image run checks that the workflow works. The results below use the full test set.

## Full evaluation and inference

Download both categories into `data/`:

```text
hf download foersben/mvtec-ad --repo-type dataset --revision c75b39616f84db43677bcc8228caaafaf5096d7f --include "transistor/**" --include "cable/**" --local-dir data
```

Compare one good and one defective test image:

```bash
python src/compare_good_defective.py --category transistor
python src/compare_good_defective.py --category cable
```

The comparison saves an image to `results/<category>_comparison.png`.
To reproduce the results table, evaluate the full test set with the decision cutoff calibrated on held-out good training images:

```bash
python src/evaluate_pipeline.py --category all --calibration-good-quantile 0.9 --output-dir results/calibrated
```

Evaluation saves metrics, predictions, and failure-case figures. Run tests
with `python src/test_stage_pipeline.py`.

## Results

Full test-set results with the 90th-percentile, train-only calibration:

| Category | Method | Recall | False-alarm rate | Mean mask IoU |
|---|---|---:|---:|---:|
| Transistor | Calibrated pipeline | 0.200 | 0.033 | 0.144 |
| Transistor | Plain-subtraction baseline* | 0.025 | 0.000 | 0.135 |
| Cable | Calibrated pipeline | 0.076 | 0.017 | 0.100 |
| Cable | Plain-subtraction baseline* | 0.011 | 0.000 | 0.116 |

Targets are at least 90% recall, at most 10% false alarms, and mean mask IoU
of at least 0.50. Calibration meets the false-alarm target, but recall and
localization remain below target. The baseline reuses the pipeline's
calibrated cutoff and it is not independently calibrated. Failure examples and
metrics are in `results/` and `results/calibrated/`.

### All methods (`python src/evaluate_methods.py --coreset-ratio 0.01`)

Same split for every method: first 80% of train/good builds the reference or
memory bank, last 20% sets every threshold (90th percentile). The baseline is
now calibrated on its own.

| Category | Method | Recall | False-alarm rate | Mean mask IoU | Image AUROC |
|---|---|---:|---:|---:|---:|
| Transistor | Plain-subtraction baseline | 0.225 | 0.067 | 0.135 | 0.662 |
| Transistor | Original pipeline | 0.200 | 0.033 | 0.144 | 0.662 |
| Transistor | Aligned z-score pipeline | 0.475 | 0.033 | 0.137 | 0.866 |
| Transistor | ResNet-18 patch features | **0.950** | **0.067** | 0.324 | **0.993** |
| Cable | Plain-subtraction baseline | 0.130 | 0.052 | 0.116 | 0.646 |
| Cable | Original pipeline | 0.076 | 0.017 | 0.100 | 0.643 |
| Cable | Aligned z-score pipeline | 0.283 | 0.121 | 0.125 | 0.633 |
| Cable | ResNet-18 patch features | **0.946** | **0.069** | 0.439 | **0.990** |

The aligned z-score pipeline (`src/improved_pipeline.py`) registers each image
to the reference, scores pixels against the per-pixel spread of good images,
and picks the pixel threshold from held-out good images. The patch-feature
detector (`src/patch_features.py`) is a PatchCore-style nearest-neighbour
search over ImageNet ResNet-18 layer2/layer3 features; it needs `torch` and
`torchvision` (CPU builds are enough).

The five stages are implemented in `src/preprocessing.py`, `src/reference.py`,
`src/detection.py`, `src/mask_cleanup.py`, and `src/decision.py`.

## Video

Youtube Link: https://youtu.be/LAVdsMp2K_E 

## AI use

We used Codex to draft the script for testing brightness, blur, and small shifts.
We checked the transformed masks against the images and used the script to compare
the baseline and full pipeline under the same conditions.
