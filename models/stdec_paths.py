"""Fixed repository paths shared by downloads and evaluation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
LLADA_MODEL_PATH = str(CHECKPOINTS / "LLaDA-8B-Instruct")
DREAM_MODEL_PATH = str(CHECKPOINTS / "Dream-v0-Instruct-7B")
LAVIDA_MODEL_PATH = str(CHECKPOINTS / "lavida-llada-reason")
VISION_ENCODER_PATH = str(CHECKPOINTS / "siglip-so400m-patch14-384")
DATA_CACHE_ROOT = str(ROOT)  # OpenCompass appends data/<dataset>.

CHECKPOINT_REPOS = {
    "llada": [("GSAI-ML/LLaDA-8B-Instruct", LLADA_MODEL_PATH)],
    "dream": [("Dream-org/Dream-v0-Instruct-7B", DREAM_MODEL_PATH)],
    "lavida": [
        ("hbXNov/lavida-llada-reason", LAVIDA_MODEL_PATH),
        ("google/siglip-so400m-patch14-384", VISION_ENCODER_PATH),
    ],
}
