"""Where the pipeline reads and writes its generated files."""

from pathlib import Path

PREPARED_DIR = Path("data/prepared")
INDEX_DIR = Path("data/index")
RESULTS_DIR = Path("evals/results")
SELECTION_PATH = Path("data/selection.json")
"""What the eval picked for the service (written by evals.run_eval)."""
