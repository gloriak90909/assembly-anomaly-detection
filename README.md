# Assembly Anomaly Detection

This project aims to detect assembly defects in manufactured products, such as missing, misplaced, or bent components, using image processing techniques.
We use the MVTec Anomaly Detection dataset, focusing on the transistor and cable categories. 

## Setup

### 1. Clone the repository

```powershell
git clone <REPOSITORY_URL>
cd assembly-anomaly-detection
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install numpy opencv-python matplotlib huggingface_hub
```

### 4. Download the dataset

Dataset: [MVTec Anomaly Detection](https://www.mvtec.com/company/research/datasets/mvtec-ad)
(download from hugging face if link is not working)

We use the **transistor** and **cable** categories.

```powershell
hf download foersben/mvtec-ad --repo-type dataset --include "transistor/**" --include "cable/**" --local-dir data
```

## Project Structure

```text
assembly-anomaly-detection/
├── data/
│   ├── transistor/
│   │   ├── train/
│   │   ├── test/
│   │   └── ground_truth/
│   └── cable/
│       ├── train/
│       ├── test/
│       └── ground_truth/
├── src/
│   ├── explore_data.py
│   ├── preprocessing.py
│   ├── reference.py
│   ├── detection.py
│   ├── compare_good_defective.py
│   └── test_stage_pipeline.py
├── results/
├── .gitignore
└── README.md
```

## Run the Three-Stage Pipeline

From the project root, compare one good and one defective test image. The
default category is transistor:

```bash
python src/compare_good_defective.py --category transistor
```

For cables, the pipeline also compares detected red, yellow, and blue wire
colors with their positions in the good-training reference:

```bash
python src/compare_good_defective.py --category cable
```

Both commands show the preprocessed image, difference map, binary defect mask,
and mask overlay, and save a figure under `results/`. Useful options:

```bash
python src/compare_good_defective.py --help
python src/compare_good_defective.py --category cable --threshold 0.18 --allowed-shift 4
```

The reference is the mean of all good training images unless
`--reference-images` limits the count. `--good-index` and `--defect-index`
select test examples. The cable color ranges and tolerances are initial
heuristics and should be tuned against held-out good and defective images.

Run the automated checks for preprocessing, reference subtraction, threshold
masks, and cable color swaps with:

```bash
python src/test_stage_pipeline.py
```

The pipeline currently has no image alignment. Evaluate small shifts before
adding alignment, as planned.
