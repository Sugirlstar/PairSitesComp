"""Plot adjusted delta-T and delta-EF trajectories for every event of 3 pairs."""

from math import ceil
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_all_groups_pairwise_landcover_delta_T_EF as base


ROOT = Path("/home/hu1029/FluxNet_LAHW")
SOURCE_SUMMARY = ROOT / (
    "Result_comparison_figures/results/"
    "all_groups_pairwise_landcover_delta_T_EF/"
    "all_groups_pairwise_landcover_delta_T_EF_summary.csv"
)
OUT_DIR = ROOT / (
    "Result_comparison_figures/results/"
    "all_groups_pairwise_landcover_delta_T_EF/"
    "first_three_pairs_all_event_processes"
)
DAY_MIN, DAY_MAX = -5, 8
T_COLOR = "#D73027"
EF_COLOR = "#2166AC"


def enforce_existing_pair_directions(samples):
    """Match subtraction directions used by the retained pair figures."""
    existing = pd.read_csv(SOURCE_SUMMARY)
    desired = existing[[
        "GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"
    ]].drop_duplicates()
    desired_lookup = {
        (row.GROUP_ID, frozenset([row.POSITIVE_IGBP, row.NEGATIVE_IGBP])):
        (row.POSITIVE_IGBP, row.NEGATIVE_IGBP, row.PAIR)
        for row in desired.itertuples(index=False)
    }
    samples = samples.copy()
    for (group_id, positive, negative), index in samples.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP"]
    ).groups.items():
        want_positive, want_negative, want_pair = desired_lookup[
            (group_id, frozenset([positive, negative]))
        ]
        if positive != want_positive:
            for column in [
                "DELTA_TA", "DELTA_EF",
                "DELTA_TA_CLIMATOLOGY", "DELTA_EF_CLIMATOLOGY",
            ]:
                samples.loc[index, column] *= -1
            samples.loc[index, "POSITIVE_IGBP"] = want_positive
            samples.loc[index, "NEGATIVE_IGBP"] = want_negative
        samples.loc[index, "PAIR"] = want_pair
    return samples


def padded_limits(values, fraction=0.08):
    values = pd.Series(values).replace([np.inf, -np.inf], np.nan).dropna()
    low, high = values.min(), values.max()
    low, high = min(low, 0), max(high, 0)
    span = high - low
    pad = fraction * span if span > 0 else 0.1
    return low - pad, high + pad


def plot_pair(pair_data, group_id, pair):
    event_ids = pair_data["GROUP_EVENT_ID"].drop_duplicates().tolist()
    ncols = 5
    nrows = ceil(len(event_ids) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(18, 2.75 * nrows), sharex=True, squeeze=False
    )
    t_limits = padded_limits(pair_data["DELTA_T_ADJUSTED"])
    ef_limits = padded_limits(pair_data["DELTA_EF_ADJUSTED"])
    for ax, event_id in zip(axes.flat, event_ids):
        event = pair_data[pair_data["GROUP_EVENT_ID"].eq(event_id)].sort_values(
            "RELATIVE_DAY"
        )
        ef_ax = ax.twinx()
        ax.plot(
            event["RELATIVE_DAY"], event["DELTA_T_ADJUSTED"],
            color=T_COLOR, linewidth=2.0, marker="o", markersize=3.5,
            markeredgewidth=0,
        )
        ef_ax.plot(
            event["RELATIVE_DAY"], event["DELTA_EF_ADJUSTED"],
            color=EF_COLOR, linewidth=2.0, marker="s", markersize=3.2,
            markeredgewidth=0,
        )
        ax.axhline(0, color=T_COLOR, linestyle="--", linewidth=0.9, alpha=0.45)
        ef_ax.axhline(0, color=EF_COLOR, linestyle=":", linewidth=0.9, alpha=0.45)
        ax.axvline(0, color="#777777", linestyle="--", linewidth=1.0)
        ax.set_xlim(DAY_MIN - 0.25, DAY_MAX + 0.25)
        ax.set_ylim(*t_limits)
        ef_ax.set_ylim(*ef_limits)
        ax.set_xticks([-5, 0, 5, 8])
        ax.tick_params(axis="y", colors=T_COLOR, labelsize=8)
        ef_ax.tick_params(axis="y", colors=EF_COLOR, labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=0.14)
        start = pd.to_datetime(event["EVENT_START"].iloc[0]).strftime("%Y-%m-%d")
        ax.set_title(f"{event_id}\n{start}", fontsize=9.2, fontweight="bold")
    for ax in axes.flat[len(event_ids):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Relative day", fontsize=9)
    fig.suptitle(
        f"Group {group_id} {pair.replace('-', '−')}: all group-HW event trajectories\n"
        f"Day −5 to +8; shared scales: ΔT′ {t_limits[0]:.2f} to {t_limits[1]:.2f} °C, "
        f"ΔEF′ {ef_limits[0]:.3f} to {ef_limits[1]:.3f}",
        fontsize=16, fontweight="bold", y=0.998,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=T_COLOR, linewidth=2.5, marker="o",
                   markeredgewidth=0, label="ΔT − climatological ΔT (left axis)"),
            Line2D([0], [0], color=EF_COLOR, linewidth=2.5, marker="s",
                   markeredgewidth=0, label="ΔEF − climatological ΔEF (right axis)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=2,
        frameon=False, fontsize=11.5,
    )
    fig.tight_layout(rect=[0.025, 0.02, 0.975, 0.945])
    safe_pair = pair.replace(" ", "").replace("-", "_minus_")
    stem = OUT_DIR / f"group_{group_id}_{safe_pair}_all_event_deltaT_deltaEF_processes"
    fig.savefig(stem.with_suffix(".png"), dpi=250, facecolor="white")
    plt.close(fig)
    print(f"Saved G{group_id} {pair}: {len(event_ids)} events", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ordered_pairs = (
        pd.read_csv(SOURCE_SUMMARY)[["GROUP_ID", "PAIR"]]
        .drop_duplicates().sort_values(["GROUP_ID", "PAIR"]).head(3)
    )
    sites, daily, events, climatology = base.load_inputs()
    base.DAY_MIN, base.DAY_MAX = DAY_MIN, DAY_MAX
    samples = base.calculate_samples(sites, daily, events, climatology)
    samples = enforce_existing_pair_directions(samples)
    samples["DELTA_T_ADJUSTED"] = (
        samples["DELTA_TA"] - samples["DELTA_TA_CLIMATOLOGY"]
    )
    samples["DELTA_EF_ADJUSTED"] = (
        samples["DELTA_EF"] - samples["DELTA_EF_CLIMATOLOGY"]
    )
    selected_rows = []
    for row in ordered_pairs.itertuples(index=False):
        pair_data = samples[
            samples["GROUP_ID"].eq(row.GROUP_ID) & samples["PAIR"].eq(row.PAIR)
        ].copy()
        selected_rows.append(pair_data)
        plot_pair(pair_data, row.GROUP_ID, row.PAIR)
    pd.concat(selected_rows, ignore_index=True).to_csv(
        OUT_DIR / "first_three_pairs_all_event_adjusted_deltaT_deltaEF_samples.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
