from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset"
IMAGE_DIR = DATASET_DIR / "images"
CSV_PATH = DATASET_DIR / "train_data.csv"
IMAGE_FOLDER = DATASET_DIR / "samples"

MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "model_ayam_v1.pth"
MODEL_PATH_RUN = MODEL_DIR / "model.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LR = 0.001

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Healthy",
    "Salmonella",
    "Coccidiosis",
    "New Castle Disease"
]

MODEL_DIR.mkdir(exist_ok=True)