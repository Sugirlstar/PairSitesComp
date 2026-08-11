"""Event-level relationships among TA, EF, and antecedent root-zone SM anomalies."""

from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import linregress

import S1_DD_heatwaveComposite as base


DD_EVENT_DAY_FILE = (
    base.ROOT / "Composite/results/DD/group_events/"
    "DD_group_heatwave_event_day_anomaly_samples.csv"
)
SM_SAMPLE_FILE = (
    base.ROOT / "Composite/results/GLEAM_SMrz/group_events/"
    "GLEAM_SMrz_group_composite_event_samples.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "results/event_mean_scatter"
MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)),
              (0, (1, 1)), (0, (5, 2, 1, 2)), (0, (2, 2)), (0, (4, 1, 1, 1))]


def calculate_event_means(dd_samples, sm_samples):
    """Return one row per group event and site using the requested periods."""
    dd_means = dd_samples.groupby(
        ["GROUP_ID", "EVENT_ID", "SITE_ID", "IGBP"], as_index=False
    ).agg(
        TA_ANOM_MEAN=("TA_ANOM", "mean"),
        EF_ANOM_MEAN=("EF_ANOM", "mean"),
        N_TA_DAYS=("TA_ANOM", "count"),
        N_EF_DAYS=("EF_ANOM", "count"),
    )

    # Antecedent conditions exclude the event-onset day: Day -15 through Day -1.
    antecedent = sm_samples[sm_samples["RELATIVE_DAY"].between(-15, -1)].copy()
    sm_means = antecedent.groupby(
        ["GROUP_ID", "EVENT_ID", "SITE_ID", "IGBP"], as_index=False
    ).agg(
        SMRZ_ANOM_PRE15_MEAN=("SMrz_ANOM", "mean"),
        N_SMRZ_DAYS=("SMrz_ANOM", "count"),
    )
    result = dd_means.merge(
        sm_means,
        on=["GROUP_ID", "EVENT_ID", "SITE_ID", "IGBP"],
        how="inner", validate="one_to_one",
    )
    return result


def plot_relationship(data, x, y, xlabel, ylabel, filename):
    """Plot one event-level relationship with group panels and dual encoding."""
    group_ids = sorted(data["GROUP_ID"].unique())
    ncols = 3
    nrows = ceil(len(group_ids) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(15, 3.9 * nrows), squeeze=False
    )
    for ax, group_id in zip(axes.flat, group_ids):
        group = data[data["GROUP_ID"].eq(group_id)]
        group_sites = sorted(group["SITE_ID"].unique())
        if len(group_sites) > len(MARKERS):
            raise ValueError(
                f"Need {len(group_sites)} distinct site markers for group {group_id}"
            )
        site_markers = dict(zip(group_sites, MARKERS))
        site_linestyles = dict(zip(group_sites, LINESTYLES))
        for site_id, site in group.groupby("SITE_ID", sort=True):
            igbp = site["IGBP"].iloc[0]
            ax.scatter(
                site[x], site[y], s=34, marker=site_markers[site_id],
                facecolor=base.IGBP_COLORS.get(igbp, "#555555"),
                edgecolor="black", linewidth=0.35, alpha=0.72,
            )
            # Fit each site separately and retain only significant slopes.
            valid = site[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(valid) >= 3 and valid[x].nunique() >= 2:
                fit = linregress(valid[x], valid[y])
                if fit.pvalue < 0.05:
                    x_line = np.linspace(valid[x].min(), valid[x].max(), 100)
                    ax.plot(
                        x_line, fit.intercept + fit.slope * x_line,
                        color=base.IGBP_COLORS.get(igbp, "#555555"),
                        linestyle=site_linestyles[site_id],
                        linewidth=1.7, zorder=5,
                    )
        ax.axhline(0, color="gray", linewidth=0.7, alpha=0.45)
        ax.axvline(0, color="gray", linewidth=0.7, alpha=0.45)
        ax.set_title(f"Group {group_id}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.18)

        group_types = sorted(group["IGBP"].unique())
        color_legend = ax.legend(
            handles=[
                Line2D(
                    [0], [0], marker="o", linestyle="none", markersize=6,
                    markerfacecolor=base.IGBP_COLORS.get(igbp, "#555555"),
                    markeredgecolor="none", label=igbp,
                )
                for igbp in group_types
            ],
            title="IGBP", fontsize=6.5, title_fontsize=7.5,
            frameon=False, loc="upper left",
        )
        ax.add_artist(color_legend)
        ax.legend(
            handles=[
                Line2D(
                    [0], [0], marker=site_markers[site_id],
                    linestyle=site_linestyles[site_id], linewidth=1.3,
                    markersize=5.5, markerfacecolor="white",
                    markeredgecolor="black", color="black", label=site_id,
                )
                for site_id in group_sites
            ],
            title="Site", fontsize=5.8, title_fontsize=7.5,
            frameon=False, loc="upper right",
        )

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    fig.tight_layout()
    stem = OUT_DIR / filename
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dd_samples = pd.read_csv(DD_EVENT_DAY_FILE)
    sm_samples = pd.read_csv(SM_SAMPLE_FILE)
    event_means = calculate_event_means(dd_samples, sm_samples)
    event_means.to_csv(OUT_DIR / "group_event_site_anomaly_means.csv", index=False)

    relationships = [
        (
            "TA_ANOM_MEAN", "EF_ANOM_MEAN",
            "Event-mean TA anomaly (°C)", "Event-mean EF anomaly",
            "group_event_TAanom_vs_EFanom",
        ),
        (
            "SMRZ_ANOM_PRE15_MEAN", "TA_ANOM_MEAN",
            "Pre-event 15-day mean SMrz anomaly (m³ m⁻³)",
            "Event-mean TA anomaly (°C)",
            "group_event_SManom_vs_TAanom",
        ),
        (
            "SMRZ_ANOM_PRE15_MEAN", "EF_ANOM_MEAN",
            "Pre-event 15-day mean SMrz anomaly (m³ m⁻³)",
            "Event-mean EF anomaly",
            "group_event_SManom_vs_EFanom",
        ),
    ]
    for x, y, xlabel, ylabel, filename in relationships:
        plot_relationship(event_means, x, y, xlabel, ylabel, filename)
        print(f"Saved {filename}.png", flush=True)
    print(
        f"Saved {len(event_means)} group-event-site rows to {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
