# assembly-anomaly-detection

CSC 491 — Visual Detection of Assembly Anomalies in Manufactured Products

Detect assembly defects in manufactured products using classical image processing and compare results with a CNN-based approach.

## Setup

**1. Clone the repository**

```bash
git clone <REPO_URL>
cd assembly-anomaly-detection
```

**2. Create a virtual environment**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Install dependencies**

```bash
pip install numpy opencv-python matplotlib huggingface_hub
```

**4. Download the dataset**

Download the transistor and cable categories of MVTec AD:

```powershell
hf download foersben/mvtec-ad --repo-type dataset --include "transistor/**" --include "cable/**" --local-dir data
```

The dataset should be organized as:

```text
data/
├── transistor/
│   ├── train/
│   ├── test/
│   └── ground_truth/
└── cable/
    ├── train/
    ├── test/
    └── ground_truth/
```

## Run

From the project root directory:

```bash
python src/explore_data.py
```

## Notes

- Dataset source: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad).
