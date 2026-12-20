import sys
from pathlib import Path


def app_root() -> Path:
    """Folder that holds models/ and settings.json (next to the .exe when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


ROOT = app_root()
MODELS_DIR = ROOT / "models"
SETTINGS_FILE = ROOT / "settings.json"
FACES_DIR = ROOT / "faces"
