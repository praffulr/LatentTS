"""Datasets and backbone line styles shared by the two loss-weight figures (paper Fig. 3 and Fig. 4)."""
from _style import FOURTH, INK, THIRD

DATASETS = ["ETTh1", "ETTm1", "Electricity"]
BACKBONE_STYLE = {  # backbone: (colour, marker, line style); dict order = column / legend order
    "iTransformer": (FOURTH, "o", "-"),
    "CMoS": (INK, "s", "--"),
    "DLinear": (THIRD, "^", ":"),
}
