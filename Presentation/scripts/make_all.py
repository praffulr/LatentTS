"""Regenerate every chart: runs each figure script in this folder (scripts/<name>.py -> figures/generated/<name>.pdf).

    conda activate latentts_env     # numpy, scipy, matplotlib, pandas
    python scripts/make_all.py      # or: make figures
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIXES = ("motivation_", "results_", "review_", "addon_")

for script in sorted(p for p in HERE.glob("*.py") if p.name.startswith(PREFIXES)):
    print(script.name)
    subprocess.run([sys.executable, str(script)], check=True)
