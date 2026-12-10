"""Where the analysis scripts write, and the look their figures share."""

import csv
import os
from pathlib import Path

# Write files, open no window. This has to come before the import, which fails if the variable names
# a backend that is not installed, as it does on Colab.
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # distinguishable with color blindness
GRAY = "#6b6b6b"

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "grid.color": "#e6e6e6",
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    }
)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path}")


def save_figure(figure, name):
    figure.savefig(FIGURES / name)
    print(f"wrote figures/{name}")
