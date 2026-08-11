"""Pair scatter of adjusted delta-T vs delta-LE, colored by climatological delta-LE."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_all_groups_pairwise_landcover_delta_T_EF as base


ROOT = Path("/home/hu1029/FluxNet_LAHW")
INPUT_DIR = ROOT / (
    "Result_comparison_figures/results/"
    "all_groups_pairwise_landcover_delta_T_EF"
)
INPUT_FILE = INPUT_DIR / "all_groups_pairwise_landcover_delta_T_EF_summary.csv"
OUT_DIR = INPUT_DIR / "all_pair_scatter_deltaT_deltaLE_day0_to_day3"


def calculate_pair_le_samples(sites, daily, events, climatology, pairs):
    rows = []
    sites_by_group_type = {
        (group_id, igbp): group["SITE_ID"].tolist()
        for (group_id, igbp), group in sites.groupby(["GROUP_ID", "IGBP"])
    }
    for pair in pairs.itertuples(index=False):
        positive_sites = sites_by_group_type[(pair.GROUP_ID, pair.POSITIVE_IGBP)]
        negative_sites = sites_by_group_type[(pair.GROUP_ID, pair.NEGATIVE_IGBP)]
        group_daily = daily[daily["GROUP_ID"].eq(pair.GROUP_ID)]
        group_events = events[events["GROUP_ID"].eq(pair.GROUP_ID)]
        pair_clim = climatology[
            climatology["SITE_ID"].isin(positive_sites + negative_sites)
        ]
        for event in group_events.itertuples(index=False):
            for relative_day in range(0, 4):
                date = event.START_DATE + pd.Timedelta(days=relative_day)
                date_data = group_daily[group_daily["DATE"].eq(date)]
                doy = date.dayofyear - int(date.is_leap_year and date.month > 2)
                date_clim = pair_clim[pair_clim["DOY"].eq(doy)]
                positive = date_data[date_data["SITE_ID"].isin(positive_sites)]["LE"].dropna()
                negative = date_data[date_data["SITE_ID"].isin(negative_sites)]["LE"].dropna()
                positive_clim = date_clim[
                    date_clim["SITE_ID"].isin(positive_sites)
                ]["LE_CLIM"].dropna()
                negative_clim = date_clim[
                    date_clim["SITE_ID"].isin(negative_sites)
                ]["LE_CLIM"].dropna()
                rows.append({
                    "GROUP_ID": pair.GROUP_ID,
                    "POSITIVE_IGBP": pair.POSITIVE_IGBP,
                    "NEGATIVE_IGBP": pair.NEGATIVE_IGBP,
                    "PAIR": pair.PAIR,
                    "GROUP_EVENT_ID": event.GROUP_EVENT_ID,
                    "RELATIVE_DAY": relative_day,
                    "DELTA_LE": positive.mean() - negative.mean(),
                    "DELTA_LE_CLIMATOLOGY": positive_clim.mean() - negative_clim.mean(),
                    "N_POSITIVE_LE_SITES": positive.count(),
                    "N_NEGATIVE_LE_SITES": negative.count(),
                })
    return pd.DataFrame(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(INPUT_FILE)
    summary["DELTA_T_ADJUSTED"] = (
        summary["DELTA_TA_MEAN"] - summary["DELTA_TA_CLIMATOLOGY"]
    )
    hw_t = summary[summary["RELATIVE_DAY"].between(0, 3)]
    pair_t = hw_t.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"], as_index=False
    ).agg(
        MEAN_DELTA_T_ADJUSTED_DAY0_3=("DELTA_T_ADJUSTED", "mean"),
        N_DAYS_T=("DELTA_TA_MEAN", "count"),
    )

    sites, daily, events, climatology = base.load_inputs()
    le_samples = calculate_pair_le_samples(
        sites, daily, events, climatology,
        pair_t[["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"]],
    )
    le_samples["DELTA_LE_ADJUSTED"] = (
        le_samples["DELTA_LE"] - le_samples["DELTA_LE_CLIMATOLOGY"]
    )
    daily_composite = le_samples.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR", "RELATIVE_DAY"],
        as_index=False,
    ).agg(
        DELTA_LE_MEAN=("DELTA_LE", "mean"),
        DELTA_LE_ADJUSTED_MEAN=("DELTA_LE_ADJUSTED", "mean"),
        DELTA_LE_CLIMATOLOGY=("DELTA_LE_CLIMATOLOGY", "mean"),
        N_EVENTS_LE=("DELTA_LE", "count"),
    )
    pair_le = daily_composite.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"], as_index=False
    ).agg(
        MEAN_DELTA_LE_ADJUSTED_DAY0_3=("DELTA_LE_ADJUSTED_MEAN", "mean"),
        MEAN_CLIMATOLOGICAL_DELTA_LE_DAY0_3=("DELTA_LE_CLIMATOLOGY", "mean"),
        N_DAYS_LE=("DELTA_LE_MEAN", "count"),
        MIN_EVENTS_PER_DAY_LE=("N_EVENTS_LE", "min"),
    )
    pair_means = pair_t.merge(
        pair_le,
        on=["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"],
        validate="one_to_one",
    )
    valid = pair_means.dropna(subset=[
        "MEAN_DELTA_T_ADJUSTED_DAY0_3",
        "MEAN_DELTA_LE_ADJUSTED_DAY0_3",
        "MEAN_CLIMATOLOGICAL_DELTA_LE_DAY0_3",
    ]).copy()

    le_samples.to_csv(OUT_DIR / "all_pairs_event_day_deltaLE_samples_day0_to_day3.csv", index=False)
    daily_composite.to_csv(OUT_DIR / "all_pairs_daily_deltaLE_composites_day0_to_day3.csv", index=False)
    pair_means.to_csv(
        OUT_DIR / "all_pair_adjusted_deltaT_deltaLE_with_climatological_deltaLE_day0_to_day3.csv",
        index=False,
    )

    color_values = valid["MEAN_CLIMATOLOGICAL_DELTA_LE_DAY0_3"].to_numpy()
    max_abs = np.nanmax(np.abs(color_values))
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)
    cmap = plt.get_cmap("PuOr_r")
    fig, ax = plt.subplots(figsize=(11.2, 8.6))
    for row in valid.itertuples(index=False):
        ax.scatter(
            row.MEAN_DELTA_T_ADJUSTED_DAY0_3,
            row.MEAN_DELTA_LE_ADJUSTED_DAY0_3,
            s=120, marker="o",
            color=cmap(norm(row.MEAN_CLIMATOLOGICAL_DELTA_LE_DAY0_3)),
            edgecolors="black", linewidths=0.7, zorder=3,
        )
        ax.annotate(
            f"G{row.GROUP_ID} {row.PAIR.replace('-', '−')}",
            (row.MEAN_DELTA_T_ADJUSTED_DAY0_3,
             row.MEAN_DELTA_LE_ADJUSTED_DAY0_3),
            xytext=(6, 5), textcoords="offset points", fontsize=9,
        )

    x = valid["MEAN_DELTA_T_ADJUSTED_DAY0_3"].to_numpy()
    y = valid["MEAN_DELTA_LE_ADJUSTED_DAY0_3"].to_numpy()
    fit = linregress(x, y)
    overall_r, overall_p = pearsonr(x, y)
    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(
        x_line, fit.intercept + fit.slope * x_line,
        color="#222222", linewidth=2.8, zorder=2,
    )
    ax.text(
        0.035, 0.955,
        f"y = {fit.slope:.2f}x {fit.intercept:+.2f}\n"
        f"Pearson r = {overall_r:.2f}\n"
        f"p = {overall_p:.3g}\n"
        f"n = {len(valid)} pairs",
        transform=ax.transAxes, ha="left", va="top", fontsize=12.5,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="white",
                  edgecolor="#555555", alpha=0.92),
    )

    ax.axhline(0, color="#777777", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1.3, alpha=0.8)
    ax.set_xlabel("Mean [ΔT − climatological ΔT] during Day 0–3 (°C)",
                  fontsize=16, fontweight="bold")
    ax.set_ylabel("Mean [ΔLE − climatological ΔLE] during Day 0–3 (W m⁻²)",
                  fontsize=16, fontweight="bold")
    ax.set_title(
        "Land-cover ΔT departure versus ΔLE departure from climatology\n"
        "during group heatwaves (color: climatological ΔLE)",
        fontsize=18, fontweight="bold", pad=15,
    )
    x_span = x.max() - x.min()
    ax.set_xlim(x.min() - 0.08 * x_span, x.max() + 0.22 * x_span)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(alpha=0.18)
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
        orientation="horizontal", pad=0.13, fraction=0.065, aspect=38,
    )
    colorbar.set_label(
        "Mean climatological ΔLE during Day 0–3 (W m⁻²)",
        fontsize=13, fontweight="bold", labelpad=8,
    )
    colorbar.ax.tick_params(labelsize=11, pad=5)
    fig.tight_layout()
    stem = OUT_DIR / "all_pair_delta_T_delta_LE_adjusted_colored_by_climatological_delta_LE"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved adjusted ΔT–ΔLE scatter for {len(valid)} pairs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
