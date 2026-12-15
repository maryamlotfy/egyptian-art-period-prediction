"""Pipeline stage 1: keep the Egyptian Art records of the raw Met file.

Input:  data/raw/MetObjects.csv (never modified; see config.py).
Output: processed/met_egyptian_raw_subset.csv, outputs/met_egyptian_profile.csv.

The work is done by the original ``main.py`` (part of the project's research
history, kept unchanged). It is a top-level script without a ``main()``
function, so it is executed as a file with ``runpy`` instead of imported.
"""

import runpy

from config import PROJECT_ROOT
from pipeline import Step, run_steps

SUBSET_SCRIPT = PROJECT_ROOT / "main.py"


def run_subset_script() -> None:
    """Execute main.py exactly as ``python main.py`` would."""
    runpy.run_path(str(SUBSET_SCRIPT), run_name="__main__")


STEPS: list[Step] = [
    ("Egyptian Art subset and column profile (main.py)", run_subset_script),
]


if __name__ == "__main__":
    run_steps("Stage 1 subset", STEPS)
