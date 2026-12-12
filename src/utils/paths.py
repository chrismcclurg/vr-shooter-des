import os
from pathlib import Path

import pandas as pd

# --------------------------------------------------
# Project root (assumes this file is in src/utils/)
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------
# Top-level directories
# --------------------------------------------------
SRC_DIR   = PROJECT_ROOT / "src"
DATA_DIR  = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# --------------------------------------------------
# Input data: the vr-shooter-data repository, cloned next to this one.
# Set VR_SHOOTER_DATA to its data/ folder if it is somewhere else.
# --------------------------------------------------
INPUT_DIR = Path(os.environ.get("VR_SHOOTER_DATA",
                                PROJECT_ROOT.parent / "vr-shooter-data" / "data"))
if not INPUT_DIR.is_dir():
    raise FileNotFoundError(f"data not found at {INPUT_DIR}: clone "
                            "https://github.com/chrismcclurg/vr-shooter-data or set VR_SHOOTER_DATA")
MAPS_DIR       = INPUT_DIR / "maps"
TRAJECTORY_DIR = INPUT_DIR / "trajectories"
INCIDENT_DIR   = INPUT_DIR / "incidents"

# --------------------------------------------------
# Generated files, kept in this repository
# --------------------------------------------------
CACHE_DIR      = DATA_DIR / "cache"
RESULTS_DIR    = DATA_DIR / "results"

# --------------------------------------------------
# Model subdirectories
# --------------------------------------------------
RL_MODEL_DIR = MODEL_DIR / "rl"
GNN_MODEL_DIR = MODEL_DIR / "gnn"

# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def get_def_file(location: str) -> Path:
    """Room table of a building."""
    return MAPS_DIR / location / "def.csv"

# dataset label -> how the shared data's runs.csv names the original file
_ORIGINAL = {"E2": "dat/E2", "E3": "dat/E3",
             "E4": "dat/E4/aggressive-high", "E5": "dat/E4/passive-high"}
_runs = {}

def trajectory_dir(dataset: str, pid) -> Path:
    """Folder of participant `pid` of dataset E2-E5. Participant numbers are this project's own,
    which differ from the folder names for E5, so they are looked up in runs.csv."""
    if not _runs:
        table = pd.read_csv(TRAJECTORY_DIR / "runs.csv")
        for folder, originals in zip(table.folder, table.old_excel):
            for name in originals.split(";"):
                _runs[name] = TRAJECTORY_DIR / folder
    return _runs[f"{_ORIGINAL[dataset]}/P{str(pid).zfill(2)}.xlsx"]

def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path
