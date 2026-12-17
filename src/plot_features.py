"""Bar charts that show all 34 model features, grouped by type.

Used by notebooks 01 (missing share) and 04 (importance). The combined
overview figure is drawn with:  py -m src.plot_features
"""

import matplotlib.pyplot as plt
import pandas as pd

from src import config as cfg

GROUPS = [
    ("Ordered categories", list(cfg.ORDINAL_FEATURES), "#257de0"),
    ("Unordered categories", cfg.NOMINAL_FEATURES, "#f47230"),
    ("Numeric", cfg.NUMERIC_FEATURES, "#00b894"),
    ("Language flags (0/1)", cfg.BINARY_FEATURES, "#f2a600"),
]
INK, MUTED = "#191919", "#666666"


def plot_all_features(panels, suptitle):
    """One bar panel per (title, values in %) pair, features grouped by type.

    Inside each group the features are sorted by the first panel.
    """
    order = panels[0][1]
    for _, values in panels:
        assert set(values.index) == set(cfg.FEATURES)

    width = 10 if len(panels) == 1 else 14
    fig, axes = plt.subplots(
        1, len(panels), figsize=(width, 13), sharey=True, squeeze=False
    )
    axes = axes[0]
    y, ticks, names = 0, [], []
    for group, cols, color in GROUPS:
        axes[0].text(
            0,
            y,
            f"{group}: {len(cols)}",
            fontsize=12,
            fontweight="bold",
            color=INK,
            va="center",
        )
        y += 1
        for col in sorted(cols, key=lambda c: -order[c]):
            for ax, (_, values) in zip(axes, panels):
                v = values[col]
                ax.barh(y, v, height=0.62, color=color, linewidth=0)
                ax.text(
                    v + values.max() * 0.01,
                    y,
                    f"{v:.1f}",
                    va="center",
                    fontsize=9.5,
                    color=MUTED,
                )
            ticks.append(y)
            names.append(col)
            y += 1
        y += 0.5

    for ax, (title, values) in zip(axes, panels):
        ax.set_title(title, fontsize=12.5, color=INK, loc="left", pad=10)
        ax.set_xlim(0, values.max() * 1.12)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
    axes[0].set_yticks(ticks, names, fontsize=11, color=INK)
    axes[0].set_ylim(y - 0.5, -0.8)
    fig.suptitle(suptitle, fontsize=16, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    return fig


def main():
    clean = pd.read_parquet(cfg.DATA_PROCESSED / "clean.parquet")
    missing = clean[cfg.FEATURES].isna().mean() * 100
    path = cfg.RESULTS / "lgbm_feature_importance.csv"
    importance = pd.read_csv(path, index_col=0)["importance"] * 100
    fig = plot_all_features(
        [
            ("Importance in LightGBM (% of total gain)", importance),
            ("Missing answers before imputation (% of rows)", missing),
        ],
        f"All {len(cfg.FEATURES)} features used to predict salary level",
    )
    fig.savefig(cfg.FIGURES / "all_features_overview.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
