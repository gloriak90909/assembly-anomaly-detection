# Visual Detection of Assembly Anomalies in Manufactured Products

**Team:** Gloria Kim and Lylan Bui

This project develops a visual inspection system that detects assembly mistakes in overhead photos and highlights where they occur. The system compares transistors and cables with correctly assembled examples to spot defects such as bent leads and swapped wires. The team uses the transistor and cable categories from MVTec AD to measure how often the system catches defects, how often it flags good parts, and how accurately it marks the affected area.

## Setup

Run these commands in PowerShell:

```powershell
git clone https://github.com/gloriak90909/assembly-anomaly-detection.git
cd assembly-anomaly-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install numpy opencv-python matplotlib huggingface_hub
```

Download the transistor and cable categories into `data/`. Each category should contain `train/`, `test/`, and `ground_truth/`. You can also use the Hugging Face mirror:

```powershell
hf download foersben/mvtec-ad --repo-type dataset --include "transistor/**" --include "cable/**" --local-dir data
```

## Inference and evaluation

From the repo root, run either command to compare one good and one defective test image:

```powershell
python src/compare_good_defective.py --category transistor
python src/compare_good_defective.py --category cable
```

The demo prints the percentage of flagged pixels for each image and saves a figure with the difference maps, binary masks, and overlays to `results/<category>_comparison.png`. Use `--help` to see options for choosing images and adjusting the threshold.

**Single-image inference command:** []

**Full test-set evaluation command:** []

## Results

| Method | Defect recall | False-alarm rate | Mean mask IoU on defective images | Time per image |
| --- | ---: | ---: | ---: | ---: |
| Plain subtraction and thresholding | [] | [] | [] | [] |
| Full classical pipeline | [] | [] | [] | [] |
| ResNet-18 patch matching | [] | [] | [] | [] |

Our targets are at least 90% recall, at most 10% false alarms, and mean mask IoU of at least 0.50. In an early transistor comparison with one image of each type, the mask flagged 17.30% of pixels in the good image and 24.34% in the defective image. [Midpoint experiment notes](results/progress_metrics.txt)

## Video

[]

## AI use

We used Codex to draft the script for testing brightness, blur, and small shifts. We checked the transformed masks against the images and used the script to compare the baseline and full pipeline under the same conditions.
