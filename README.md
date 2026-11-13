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

We use the **transistor** and **cable** categories.

```powershell
hf download foersben/mvtec-ad --repo-type dataset --include "transistor/**" --include "cable/**" --local-dir data
```

The dataset is stored locally in `data/` and is not pushed to GitHub.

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
│   ├── test_preprocessing.py
│   ├── reference.py
│   ├── test_reference.py
│   ├── detection.py
│   ├── test_detection.py
│   └── compare_good_defective.py
├── results/
├── .gitignore
└── README.md
```

## How to Test

Run the following commands from the project root:

```powershell
# Explore the dataset
python src/explore_data.py

# Test preprocessing
python src/test_preprocessing.py

# Compare mean and median references
python src/test_reference.py

# Test binary defect masks and thresholds
python src/test_detection.py

# Compare good and defective images
python src/compare_good_defective.py
```

The scripts display visualizations, and the reference, detection, and comparison scripts save figures in `results/`.
