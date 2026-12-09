"""The junction-turn runs and their shared route."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CATEGORY = "intersection_yield"         # the runs through junction 1099
FREE = "wo_any_object"                  # runs without another road user at the junction
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "pdf.fonttype": 42})
