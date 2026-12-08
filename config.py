from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ['Normal', 'Benign', 'Malignant']
RANDOM_STATE = 42
DATA_DIR = ROOT/'data'
RESULTS_DIR = ROOT/'results'
MODEL_PATH = ROOT/'models'/'best_model.joblib'
