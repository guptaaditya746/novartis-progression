"""Draw the result figures in NOTES.md from reports/. Usage: python scripts/plot_results.py"""
import pandas as pd
from plot_explain import BLUE, GRAY, INK, MUTED, REPORTS, plt

TESTS = [("cv", "Random patients"), ("shift", "Unseen patient types")]
MODEL_NAMES = {"kaggle_blend": "Five-family blend", "cox+xgb": "Cox + XGBoost", "horizon_classifiers": "Horizon classifiers",
               "survival_forest": "Survival forest", "xgb_aft": "XGBoost AFT", "martingale_trees": "Martingale trees",
               "pairwise": "Pairwise ranking", "xgb": "XGBoost", "discrete_hazard": "Discrete hazard", "deepsurv": "DeepSurv",
               "deephit": "DeepHit", "catboost_cox": "CatBoost"}


def intervals(table, title, note, path):
    """One dot per row with its 95% interval. Blue = the interval stays clear of zero."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.36 * len(table) + 1.5), sharey=True, sharex=True)
    rows = range(len(table))[::-1]
    for ax, (test, label) in zip(axes, TESTS, strict=True):
        for y, (_, row) in zip(rows, table.iterrows(), strict=True):
            low, high = row[f"{test}_all_low"], row[f"{test}_all_high"]
            colour = BLUE if low > 0 or high < 0 else GRAY
            ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            ax.plot(row[f"{test}_gain"], y, "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.set_yticks(list(rows), table.index)
        ax.set_xlabel("← worse     change in C-index     better →")
        ax.grid(axis="x", color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.01, note, color=MUTED, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / path)


if __name__ == "__main__":
    models = pd.read_csv(REPORTS / "significance.csv", index_col=0).drop(index="cox").rename(index=MODEL_NAMES)
    intervals(models, "Only the blend beats Cox beyond luck, and only on random patients",
              "Zero line = Cox. Bars: 95% intervals that hold for all rows at once. Blue: clear of zero.", "gains_over_cox.png")
    groups = pd.read_csv(REPORTS / "feature_groups.csv", index_col=0).drop(index="current features")
    groups = groups.sort_values("cv_gain", ascending=False)
    intervals(groups, "No new feature group is proven; metastasis sites matter most",
              "Zero line = current 38 features. Bars: 95% intervals that hold for all rows at once. Blue: clear of zero.",
              "feature_groups.png")
