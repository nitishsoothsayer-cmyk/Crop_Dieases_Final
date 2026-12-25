# Crop Disease Detection PoC (HTML/CSS/JS + Flask + PyTorch)

## Setup (Windows)
1. Install Python 3.10/3.11.
2. Download PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
3. Extract class folders directly into `dataset/raw/` (each disease class must be a folder).
4. In PowerShell, from this project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/prepare_data.py
python src/train.py --epochs 10 --batch-size 32
python src/evaluate.py
python backend/app.py
```

5. Open http://127.0.0.1:5000

CPU works; NVIDIA GPU is optional. First training run may download ImageNet pretrained ResNet18 weights.
Dataset and trained weights are not included in this ZIP.

## Structure
- `src/prepare_data.py`: validates images and creates 70/15/15 train/val/test split.
- `src/train.py`: trains ResNet18 transfer-learning classifier.
- `src/evaluate.py`: classification report and confusion matrix.
- `backend/app.py`: Flask prediction API and webpage server.
- `frontend/`: HTML, CSS and JavaScript.

The model predicts only classes present in the training dataset. PlantVillage is largely controlled-condition imagery; test on independent field images before making real-world claims. Softmax score is not calibrated confidence. This is a PoC, not an agricultural diagnostic product. Check dataset licence for client/commercial use.
