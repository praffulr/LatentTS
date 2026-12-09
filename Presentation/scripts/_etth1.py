"""ETTh1 loader for the two motivation figures (data/ETTh1.csv, see data/README.md).

Z-scored with training-split statistics, as in the authors' loader: train = first 12 x 30 x 24 hours.
Columns of z: 0-5 = the six load channels (HUFL, HULL, MUFL, MULL, LUFL, LULL), 6 = oil temperature (OT).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ETTH1 = Path(__file__).resolve().parents[1] / "data" / "ETTh1.csv"
N_TRAIN = 12 * 30 * 24
OT = 6

# Shared layout of the two motivation figures: same size, two equal panels, legend below.
FIGSIZE = (14.3 / 2.54, 5.0 / 2.54)
GRID = {"width_ratios": [1, 1], "wspace": 0.28}
MARGINS = dict(left=0.08, right=0.99, bottom=0.38, top=0.88)


def load():
    """Returns (dates, z): dates as a pandas Series, z = z-scored values, shape (time, 7)."""
    df = pd.read_csv(ETTH1, parse_dates=["date"])
    x = df.iloc[:, 1:].to_numpy(float)
    z = (x - x[:N_TRAIN].mean(0)) / x[:N_TRAIN].std(0)
    return df["date"], z
