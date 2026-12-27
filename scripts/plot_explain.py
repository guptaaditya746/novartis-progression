"""Draw the explainability figures from reports/. Usage: python scripts/plot_explain.py"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

REPORTS = Path(__file__).resolve().parents[1] / "reports"
INK, MUTED, BLUE, GRAY = "#191919", "#666666", "#257de0", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": "#d0d0d0", "xtick.color": MUTED,
                     "ytick.color": INK, "axes.labelcolor": MUTED, "savefig.dpi": 160, "savefig.bbox": "tight"})


def heatmap():
    share = 100 * pd.read_csv(REPORTS / "explain_importance.csv", index_col=0).head(12)
    colours = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", BLUE, "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.imshow(share, cmap=colours, vmin=0, vmax=33, aspect="auto")
    for i, row in enumerate(share.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="white" if value > 20 else INK)
    ax.set_xticks(range(share.shape[1]), [c.replace(" (", "\n(") for c in share.columns], color=INK, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(share)), share.index)
    ax.set_xticks([x - 0.5 for x in range(1, share.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(share))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle("Share of total importance by method (%), mean of 5 folds", x=0.01, y=1.04, ha="left", fontsize=12)
    fig.savefig(REPORTS / "figures/importance_by_method.png")


def top_k():
    scores = pd.read_csv(REPORTS / "explain_top_k.csv", index_col=0)
    everything = scores["all"].dropna().iloc[0]
    scores = scores.drop(index=0)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(everything, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(20, everything + 0.003, f"all features {everything:.3f}", color=MUTED, ha="right", va="bottom")
    for column, colour, label in [("SHAP", BLUE, "picked by SHAP"), ("random", GRAY, "picked at random")]:
        ax.plot(scores.index, scores[column], color=colour, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2)
        for k, value in scores[column].items():
            ax.text(k + 0.3, value - 0.005, f"{value:.3f}", ha="left" if k < 20 else "right", va="top", fontsize=9)
        ax.text(12.5, scores[column].loc[10] - 0.012 if column == "SHAP" else 0.587, label, color=INK)
    ax.set(xlabel="Number of features the model may use", ylabel="C-index (0.5 = random)", ylim=(0.5, 0.655),
           xticks=list(scores.index))
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Five features carry most of the signal", loc="left", fontsize=12)
    fig.savefig(REPORTS / "figures/top_k_features.png")


if __name__ == "__main__":
    (REPORTS / "figures").mkdir(exist_ok=True)
    heatmap()
    top_k()
