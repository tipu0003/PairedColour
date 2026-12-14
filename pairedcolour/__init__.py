"""PairedColour for grouped cross-validation on US3M."""
from pathlib import Path
import os

# Separate processes train independently. Avoid nested CPU thread pools.
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

MODES = ("B", "D", "E", "BD", "BE", "DE", "BDE")
SEEDS = (11, 23, 37, 53, 71)
WORK = Path("work")
CACHE = WORK / "cache"
OUTPUT = WORK / "results"
WEIGHTS = WORK / "weights"
REFERENCE = Path("results")
