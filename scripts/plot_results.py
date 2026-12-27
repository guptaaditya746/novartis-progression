"""Draw the result figures in NOTES.md from reports/. Usage: python scripts/plot_results.py"""
import pandas as pd
from plot_explain import BLUE, GRAY, INK, MUTED, REPORTS, plt

RED = "#c2611f"
TESTS = [("cv", "Random patients"), ("shift", "Unseen patient types")]
MODEL_NAMES = {"kaggle_blend": "Five-family blend", "cox+xgb": "Cox + XGBoost", "horizon_classifiers": "Horizon classifiers",
               "survival_forest": "Survival forest", "xgb_aft": "XGBoost AFT", "martingale_trees": "Martingale trees",
               "pairwise": "Pairwise ranking", "xgb": "XGBoost", "discrete_hazard": "Discrete hazard", "deepsurv": "DeepSurv",
               "deephit": "DeepHit", "catboost_cox": "CatBoost"}


def intervals(table, title, note, path, low="all_low", high="all_high"):
    """One dot per row with its 95% interval. Blue = the interval stays clear of zero."""
    ends = low, high
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.36 * len(table) + 1.5), sharey=True, sharex=True)
    rows = range(len(table))[::-1]
    for ax, (test, label) in zip(axes, TESTS, strict=True):
        for y, (_, row) in zip(rows, table.iterrows(), strict=True):
            low, high = (row[f"{test}_{end}"] for end in ends)
            colour = BLUE if low > 0 or high < 0 else GRAY
            ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            ax.plot(row[f"{test}_gain"], y, "o", color=colour, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.set_yticks(list(rows), table.index)
        ax.locator_params(axis="x", nbins=5)
        ax.set_xlabel("← worse     change in C-index     better →")
        ax.grid(axis="x", color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.01, note, color=MUTED, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / path)


def wide(path):
    """Turn a (test, model) table into one row per model with cv_ and shift_ columns."""
    table = pd.read_csv(REPORTS / path, index_col=[0, 1]).unstack(0)
    table.columns = [f"{test}_{column}" for column, test in table.columns]
    return table


def blend_weights():
    """One dot per split: how much weight each model was given."""
    weights = pd.read_csv(REPORTS / "blending_weights.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, model in enumerate(reversed(weights.columns)):
        ax.plot(weights[model], [y] * len(weights), "o", color=BLUE, alpha=0.35, markersize=8, markeredgewidth=0)
    ax.axvline(1 / weights.shape[1], color=INK, linewidth=1)
    names = {"cox": "Cox", "tabpfn_martingale": "TabPFN", **MODEL_NAMES}
    ax.set_yticks(range(weights.shape[1]), [names[m] for m in reversed(weights.columns)])
    ax.set_xlabel("Learned weight")
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle("Learned blend weights change a lot from split to split", x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.03, "One dot per split (21). Black line: equal weights.", color=MUTED, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures/blend_weights.png")


def calibration():
    """Predicted against observed share still progression-free. On the diagonal = the percentages are right."""
    groups = pd.read_csv(REPORTS / "calibration_groups.csv").query("model == 'blend calibrated'")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.9), sharex=True, sharey=True)
    for ax in axes:
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set(xlim=(0.15, 1), ylim=(0.15, 1), aspect="equal", xlabel="Predicted share still progression-free")
        ax.grid(color="#ececec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
    for horizon, colour in (("1y", "#84b9f3"), ("2y", BLUE), ("3y", "#0e3d7e")):
        part = groups.query("test == 'cv' and horizon == @horizon")
        axes[0].plot(part["predicted"], part["observed"], "o-", color=colour, linewidth=2, markersize=7, label=horizon)
    for test, colour, marker in (("age 70+", BLUE, "o"), ("age under 70", BLUE, "s"), ("de novo", "#c2611f", "o"),
                                 ("recurrent", "#c2611f", "s"), ("ECOG 0", GRAY, "o"), ("ECOG 1+", GRAY, "s")):
        part = groups.query("test == @name and horizon == '2y'", local_dict={"name": f"test on {test}"})
        axes[1].plot(part["predicted"], part["observed"], marker=marker, linestyle="none", color=colour, markersize=7, label=test)
    axes[0].set_ylabel("Observed share still progression-free")
    axes[0].set_title("Random patients", loc="left", fontsize=10.5)
    axes[1].set_title("Unseen patient types, at 2 years", loc="left", fontsize=10.5)
    for ax in axes:
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("The percentages are about right for familiar patients and off for new kinds", x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.03, "Each dot: one fifth of the patients, sorted by predicted risk. Dashed line: perfect. "
             "Above it, patients did better than predicted.", color=MUTED, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures/calibration.png")


def tidy(ax, axis):
    ax.grid(axis=axis, color="#ececec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def captum():
    """Left: what the network uses, and in which direction. Right: does removing those features hurt?"""
    top = pd.read_csv(REPORTS / "captum_direction.csv", index_col=0).head(10)[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    colours = [RED if v > 0 else BLUE for v in top["per_sd_mean"]]
    left.barh(range(len(top)), 100 * top["importance_mean"], color=colours, height=0.62)
    left.set_yticks(range(len(top)), top.index)
    left.set_xlabel("Share of total importance (%)")
    left.set_title("Orange: higher value, higher risk. Blue: lower risk", loc="left", fontsize=10.5)
    tidy(left, "x")
    removal = pd.read_csv(REPORTS / "captum_removal.csv", index_col=0)
    for order, colour, label in (("Integrated gradients", BLUE, "most important first"), ("random", GRAY, "random order")):
        right.plot(removal.columns.astype(int), removal.loc[order], "o-", color=colour, linewidth=2, markersize=7, label=label)
    right.set(xlabel="Number of features hidden", ylabel="C-index (0.5 = random)", ylim=(0.5, 0.65),
              xticks=removal.columns.astype(int))
    right.set_title("Hiding the top features hurts most", loc="left", fontsize=10.5)
    right.legend(frameon=False, loc="lower left")
    tidy(right, "y")
    fig.suptitle("What the neural network looks at (Integrated Gradients, held-out patients)", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures/captum.png")


def additive_curves():
    curves = pd.read_csv(REPORTS / "additive_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharey=True)
    for ax, (feature, part) in zip(axes.flat, curves.groupby("feature", sort=False), strict=True):
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.fill_between(part["value"], part["low"], part["high"], color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(part["value"], part["risk"], color=BLUE, linewidth=2)
        ax.set_title(feature, loc="left", fontsize=10)
        tidy(ax, "y")
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in log-risk")
    fig.suptitle("The additive model is its own explanation: one curve per feature", x=0.01, ha="left", fontsize=12.5)
    fig.text(0.01, -0.01, "Zero: an average patient. Band: 80% of the 64 networks. It shows disagreement between networks, "
             "not uncertainty about patients.", color=MUTED, fontsize=9, va="top")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures/additive_curves.png")


def recurrent_puzzle():
    table = pd.read_csv(REPORTS / "recurrent_puzzle.csv", index_col=[0, 1])["score"].unstack(0)
    names = {"cox": "Cox", "pairwise": "Pairwise ranking", "xgb": "XGBoost", "xgb_aft": "XGBoost AFT",
             "martingale_trees": "Martingale trees"}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for y, model in enumerate(reversed(names)):
        full, frozen = table.loc["as is|", model], table.loc["freeze|prior drugs", model]
        ax.plot([frozen, full], [y, y], color="#d0d0d0", linewidth=3, zorder=1)
        ax.plot(full, y, "o", color=BLUE, markersize=10, label="as trained" if y == 0 else None)
        ax.plot(frozen, y, "o", color="white", markeredgecolor=RED, markeredgewidth=2, markersize=6,
                label="prior-drug features hidden" if y == 0 else None)
    ax.set_yticks(range(len(names)), list(names.values())[::-1])
    ax.set_xlabel("C-index on recurrent patients (trained on de novo only)")
    ax.set_xlim(0.54, 0.63)
    ax.legend(frameon=False, loc="lower right")
    tidy(ax, "x")
    fig.suptitle("The linear models' lead comes from the prior-drug features", x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(REPORTS / "figures/recurrent_puzzle.png")


if __name__ == "__main__":
    models = pd.read_csv(REPORTS / "significance.csv", index_col=0).drop(index="cox").rename(index=MODEL_NAMES)
    intervals(models, "Only the blend beats Cox beyond luck, and only on random patients",
              "Zero line = Cox. Bars: 95% intervals that hold for all rows at once. Blue: clear of zero.", "gains_over_cox.png")
    groups = pd.read_csv(REPORTS / "feature_groups.csv", index_col=0).drop(index="current features")
    groups = groups.sort_values("cv_gain", ascending=False)
    intervals(groups, "No new feature group is proven; metastasis sites matter most",
              "Zero line = current 38 features. Bars: 95% intervals that hold for all rows at once. Blue: clear of zero.",
              "feature_groups.png")
    tuning = wide("tuning.csv").rename(index={"cox": "Cox", **MODEL_NAMES}).loc[["Cox", "XGBoost", "Cox + XGBoost"]]
    intervals(tuning, "Tuning did not help, and it made XGBoost worse",
              "Zero line = our current settings. Bars: 95% intervals. Blue: clear of zero.", "tuning.png", "low", "high")
    calibration()
    blending = pd.read_csv(REPORTS / "blending.csv", index_col=0).drop(index="equal weights")
    intervals(blending.rename(index=lambda name: name[0].upper() + name[1:]), "Learned weights do not beat equal weights",
              "Zero line = equal weights, six models. Bars: 95% intervals that hold for all rows at once.", "blending.png")
    blend_weights()
    weighting = wide("weighting.csv")
    order = [f"{family} {power}" for family in ("cox", "xgb", "cox+xgb") for power in ("gentle", "full")]
    names = {"cox": "Cox", **MODEL_NAMES}
    weighting = weighting.loc[order].rename(index=lambda n: f"{names[n.split()[0]]}, {n.split()[1]}")
    intervals(weighting, "Weighting patients by similarity gives no proven gain",
              "Zero line = the same model, unweighted. Bars: 95% intervals that hold for both versions at once. "
              "Blue: clear of zero.",
              "weighting.png")
    ideas = wide("neural_ideas.csv")
    order = ["deepsurv, 3 networks", "deepsurv, 64 networks", "additive, 64 networks"]
    intervals(ideas.loc[order].rename(index=lambda n: n[0].upper() + n[1:]), "Bigger neural ensembles do not beat Cox",
              "Zero line = Cox. Bars: 95% intervals that hold for all rows at once. Blue: clear of zero.", "neural_ideas.png")
    captum()
    additive_curves()
    recurrent_puzzle()
