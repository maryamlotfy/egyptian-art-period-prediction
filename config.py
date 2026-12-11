"""Central file-path settings for the Egyptian Art period-prediction project.

Every script imports its paths from here instead of building them itself,
so a path only ever has to change in one place.

The raw Met file (MetObjects.csv, ~341 MB) is never stored in or committed
to the repository. By default it is expected at ``data/raw/MetObjects.csv``
(on this machine that is a symbolic link to the downloaded file). To use a
copy somewhere else, set the ``MET_RAW_CSV`` environment variable, e.g.::

    export MET_RAW_CSV="/path/to/MetObjects.csv"
"""

import os
from pathlib import Path

# Folder that contains this file, i.e. the project root (metFinalproject).
PROJECT_ROOT: Path = Path(__file__).resolve().parent

# Data folders. Raw input is read-only; processed and outputs are generated.
RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR: Path = PROJECT_ROOT / "processed"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"

# Name of the environment variable that can override the raw-file location.
RAW_CSV_ENV_VAR: str = "MET_RAW_CSV"

# The original, unmodified Met Open Access file.
RAW_CSV_PATH: Path = Path(
    os.environ.get(RAW_CSV_ENV_VAR, str(RAW_DIR / "MetObjects.csv"))
).expanduser()


def require_raw_csv() -> Path:
    """Return the raw CSV path, or fail with instructions if it is missing.

    Returns:
        The path to MetObjects.csv.

    Raises:
        FileNotFoundError: If no file exists at ``RAW_CSV_PATH``.
    """
    if not RAW_CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Raw Met dataset not found at {RAW_CSV_PATH}.\n"
            f"Download MetObjects.csv from "
            f"https://github.com/metmuseum/openaccess and either place it "
            f"(or a symbolic link to it) at {RAW_DIR / 'MetObjects.csv'}, "
            f"or set the {RAW_CSV_ENV_VAR} environment variable to its path."
        )
    return RAW_CSV_PATH

# --- Reproducibility and validation settings (from Phase 4) ---
# One seed for everything random (fold shuffling, models), so every run gives
# the same folds and the same results.
RANDOM_SEED: int = 42
# Number of StratifiedGroupKFold folds (groups = the ``cv_group`` column).
N_FOLDS: int = 5
