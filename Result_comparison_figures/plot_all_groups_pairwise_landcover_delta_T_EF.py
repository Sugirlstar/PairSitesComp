"""Pairwise land-cover ΔT and ΔEF composites for every retained group."""

from itertools import combinations
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
EVENT_FILE = ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
CLIM_FILE = ROOT / "Composite/results/DD/group_events/DD_site_daily_climatology.csv"
OUT_DIR = ROOT / "Result_comparison_figures/results/all_groups_pairwise_landcover_delta_T_EF"
GROUPS = list(range(1, 14))
DAY_MIN, DAY_MAX = -5, 8

# Direction priority. This preserves the requested WSA-WET and WSA-DBF signs.
DELTA_ORDER = ["WSA", "DBF", "MF", "WET", "CRO", "GRA", "ENF", "CSH", "OSH", "SAV"]
TA_COLOR = "#D73027"
EF_COLOR = "#2166AC"


def load_inputs():
    sites = pd.read_csv(SITE_FILE)
    sites = sites[
        sites["GROUP_ID"].isin(GROUPS) & sites["SELECTED"].eq(True)
    ][["GROUP_ID", "SITE_ID", "IGBP"]].copy()
    daily = pd.read_parquet(
        DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA", "LE", "H"],
        filters=[("GROUP_ID", "in", GROUPS)],
    )
    daily = daily.merge(sites, on=["GROUP_ID", "SITE_ID"], validate="many_to_one")
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE"])
    daily["TA"] = daily["TA"].where(daily["TA"].between(-60, 60))
    daily["LE"] = daily["LE"].where(daily["LE"].between(-1000, 1500))
    daily["H"] = daily["H"].where(daily["H"].between(-1000, 1500))
    turbulent_sum = daily["LE"] + daily["H"]
    valid_ef = daily["LE"].ge(0) & daily["H"].ge(0) & turbulent_sum.gt(20.0)
    daily["EF"] = (daily["LE"] / turbulent_sum).where(valid_ef)
    daily["EF"] = daily["EF"].where(daily["EF"].between(0, 1))
    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    events = events[events["GROUP_ID"].isin(GROUPS)].copy()
    climatology = pd.read_csv(CLIM_FILE)
    climatology = climatology[climatology["SITE_ID"].isin(sites["SITE_ID"])].copy()
    return sites, daily, events, climatology


def ordered_types(group_sites):
    present = set(group_sites["IGBP"].unique())
    return [igbp for igbp in DELTA_ORDER if igbp in present]


def calculate_samples(sites, daily, events, climatology):
    rows = []
    for group_id in GROUPS:
        group_sites = sites[sites["GROUP_ID"].eq(group_id)]
        types = ordered_types(group_sites)
        pairs = list(combinations(types, 2))
        group_daily = daily[daily["GROUP_ID"].eq(group_id)]
        group_climatology = climatology[
            climatology["SITE_ID"].isin(group_sites["SITE_ID"])
        ]
        sites_by_type = {
            igbp: group_sites.loc[group_sites["IGBP"].eq(igbp), "SITE_ID"].tolist()
            for igbp in types
        }
        for event in events[events["GROUP_ID"].eq(group_id)].itertuples(index=False):
            for day in range(DAY_MIN, DAY_MAX + 1):
                date = event.START_DATE + pd.Timedelta(days=day)
                date_data = group_daily[group_daily["DATE"].eq(date)]
                doy = date.dayofyear - int(date.is_leap_year and date.month > 2)
                date_climatology = group_climatology[group_climatology["DOY"].eq(doy)]
                means = {}
                counts = {}
                clim_means = {}
                for igbp in types:
                    values = date_data[date_data["SITE_ID"].isin(sites_by_type[igbp])]
                    clim_values = date_climatology[
                        date_climatology["SITE_ID"].isin(sites_by_type[igbp])
                    ]
                    means[igbp] = {variable: values[variable].mean() for variable in ["TA", "EF"]}
                    clim_means[igbp] = {
                        variable: clim_values[f"{variable}_CLIM"].mean()
                        for variable in ["TA", "EF"]
                    }
                    counts[igbp] = {variable: values[variable].count() for variable in ["TA", "EF"]}
                for positive, negative in pairs:
                    rows.append({
                        "GROUP_ID": group_id,
                        "GROUP_EVENT_ID": event.GROUP_EVENT_ID,
                        "EVENT_START": event.START_DATE,
                        "RELATIVE_DAY": day,
                        "DATE": date,
                        "POSITIVE_IGBP": positive,
                        "NEGATIVE_IGBP": negative,
                        "PAIR": f"{positive} - {negative}",
                        "POSITIVE_SITE_IDS": ";".join(sites_by_type[positive]),
                        "NEGATIVE_SITE_IDS": ";".join(sites_by_type[negative]),
                        "DELTA_TA": means[positive]["TA"] - means[negative]["TA"],
                        "DELTA_EF": means[positive]["EF"] - means[negative]["EF"],
                        "DELTA_TA_CLIMATOLOGY": (
                            clim_means[positive]["TA"] - clim_means[negative]["TA"]
                        ),
                        "DELTA_EF_CLIMATOLOGY": (
                            clim_means[positive]["EF"] - clim_means[negative]["EF"]
                        ),
                        "TA_N_POSITIVE_SITES": counts[positive]["TA"],
                        "TA_N_NEGATIVE_SITES": counts[negative]["TA"],
                        "EF_N_POSITIVE_SITES": counts[positive]["EF"],
                        "EF_N_NEGATIVE_SITES": counts[negative]["EF"],
                    })
    return pd.DataFrame(rows)


def orient_pairs_to_positive_hw_peak(samples):
    """Reverse a pair when its Day 0..+5 composite ΔT peak is negative."""
    samples = samples.copy()
    hw = samples[samples["RELATIVE_DAY"].between(0, 5)]
    daily_means = hw.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "RELATIVE_DAY"],
        as_index=False,
    )["DELTA_TA"].mean()
    peaks = daily_means.groupby(
        ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP"], as_index=False
    )["DELTA_TA"].max()
    flips = peaks[peaks["DELTA_TA"].lt(0)]
    for flip in flips.itertuples(index=False):
        mask = (
            samples["GROUP_ID"].eq(flip.GROUP_ID)
            & samples["POSITIVE_IGBP"].eq(flip.POSITIVE_IGBP)
            & samples["NEGATIVE_IGBP"].eq(flip.NEGATIVE_IGBP)
        )
        for column in [
            "DELTA_TA", "DELTA_EF",
            "DELTA_TA_CLIMATOLOGY", "DELTA_EF_CLIMATOLOGY",
        ]:
            samples.loc[mask, column] *= -1
        swap_pairs = [
            ("POSITIVE_IGBP", "NEGATIVE_IGBP"),
            ("POSITIVE_SITE_IDS", "NEGATIVE_SITE_IDS"),
            ("TA_N_POSITIVE_SITES", "TA_N_NEGATIVE_SITES"),
            ("EF_N_POSITIVE_SITES", "EF_N_NEGATIVE_SITES"),
        ]
        for positive_column, negative_column in swap_pairs:
            positive_values = samples.loc[mask, positive_column].copy()
            samples.loc[mask, positive_column] = samples.loc[mask, negative_column].to_numpy()
            samples.loc[mask, negative_column] = positive_values.to_numpy()
        samples.loc[mask, "PAIR"] = (
            f"{flip.NEGATIVE_IGBP} - {flip.POSITIVE_IGBP}"
        )
    return samples, flips


def summarize(samples):
    rows = []
    keys = ["GROUP_ID", "POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR", "RELATIVE_DAY"]
    for key, data in samples.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        for variable in ["TA", "EF"]:
            values = data[f"DELTA_{variable}"].dropna()
            row[f"DELTA_{variable}_MEAN"] = values.mean()
            row[f"DELTA_{variable}_SE"] = (
                values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
            )
            row[f"DELTA_{variable}_N_EVENTS"] = len(values)
            row[f"DELTA_{variable}_CLIMATOLOGY"] = data[
                f"DELTA_{variable}_CLIMATOLOGY"
            ].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def padded_limits(mean, se):
    values = np.concatenate([mean - se, mean + se])
    values = values[np.isfinite(values)]
    if not values.size:
        return -1, 1
    lower, upper = values.min(), values.max()
    span = upper - lower
    pad = span * 0.14 if span else max(abs(lower) * 0.08, 0.05)
    return lower - pad, upper + pad


def plot_group(group_id, sites, events, summary):
    group = summary[summary["GROUP_ID"].eq(group_id)].copy()
    pair_table = group[["POSITIVE_IGBP", "NEGATIVE_IGBP", "PAIR"]].drop_duplicates()
    pair_table["POSITIVE_IGBP"] = pd.Categorical(
        pair_table["POSITIVE_IGBP"], DELTA_ORDER, ordered=True
    )
    pair_table["NEGATIVE_IGBP"] = pd.Categorical(
        pair_table["NEGATIVE_IGBP"], DELTA_ORDER, ordered=True
    )
    pair_table = pair_table.sort_values(["POSITIVE_IGBP", "NEGATIVE_IGBP"])
    pairs = pair_table["PAIR"].tolist()
    ncols = min(3, len(pairs))
    nrows = ceil(len(pairs) / ncols)
    figure_size = (12.0, 8.5) if len(pairs) == 1 else (5.4 * ncols, 7.0 * nrows)
    fig = plt.figure(figsize=figure_size)
    outer = fig.add_gridspec(
        nrows, ncols, left=0.075, right=0.955, top=0.82, bottom=0.075,
        hspace=0.42, wspace=0.38,
    )
    for pair_index, pair in enumerate(pairs):
        row, col = divmod(pair_index, ncols)
        inner = outer[row, col].subgridspec(2, 1, hspace=0.045)
        ta_ax = fig.add_subplot(inner[0])
        ef_ax = fig.add_subplot(inner[1], sharex=ta_ax)
        data = group[group["PAIR"].eq(pair)].sort_values("RELATIVE_DAY")
        x = data["RELATIVE_DAY"].to_numpy()
        ta_mean = data["DELTA_TA_MEAN"].to_numpy(dtype=float)
        ta_se = data["DELTA_TA_SE"].to_numpy(dtype=float)
        ef_mean = data["DELTA_EF_MEAN"].to_numpy(dtype=float)
        ef_se = data["DELTA_EF_SE"].to_numpy(dtype=float)
        ta_climatology = data["DELTA_TA_CLIMATOLOGY"].mean()
        ef_climatology = data["DELTA_EF_CLIMATOLOGY"].mean()

        ta_ax.fill_between(x, ta_mean - ta_se, ta_mean + ta_se,
                           color=TA_COLOR, alpha=0.16, linewidth=0)
        ta_ax.plot(x, ta_mean, color=TA_COLOR, linewidth=3.0,
                   marker="o", markersize=6, markeredgewidth=0)
        ta_ax.axhline(ta_climatology, color="black", linestyle="--", linewidth=2.0)
        ta_ax.set_ylim(*padded_limits(
            np.append(ta_mean, ta_climatology), np.append(ta_se, 0.0)
        ))
        ta_ax.set_ylabel("ΔT (°C)", color=TA_COLOR, fontsize=12, fontweight="bold")
        ta_ax.tick_params(axis="y", labelcolor=TA_COLOR, labelsize=10)
        ta_ax.tick_params(axis="x", labelbottom=False)
        ta_ax.set_title(pair.replace("-", "−"), fontsize=16, fontweight="bold", pad=7)

        ef_ax.fill_between(x, ef_mean - ef_se, ef_mean + ef_se,
                           color=EF_COLOR, alpha=0.14, linewidth=0)
        ef_ax.plot(x, ef_mean, color=EF_COLOR, linewidth=3.0,
                   marker="s", markersize=5.5, markeredgewidth=0)
        ef_ax.axhline(ef_climatology, color="black", linestyle="--", linewidth=2.0)
        ef_ax.set_ylim(*padded_limits(
            np.append(ef_mean, ef_climatology), np.append(ef_se, 0.0)
        ))
        ef_ax.set_ylabel("ΔEF", color=EF_COLOR, fontsize=12, fontweight="bold")
        ef_ax.tick_params(axis="y", labelcolor=EF_COLOR, labelsize=10)
        ef_ax.set_xlabel("Days from group heatwave onset", fontsize=11)

        for ax in (ta_ax, ef_ax):
            ax.axvline(0, color="#888888", linestyle="--", linewidth=1.4, alpha=0.9)
            ax.set_xticks(range(DAY_MIN, DAY_MAX + 1))
            ax.set_xlim(DAY_MIN - 0.35, DAY_MAX + 0.35)
            ax.tick_params(axis="x", labelsize=9)
            ax.grid(alpha=0.16)
    n_events = events[events["GROUP_ID"].eq(group_id)]["GROUP_EVENT_ID"].nunique()
    figure_title = (
        f"Group {group_id}: {pairs[0]} ΔT and ΔEF composite\n"
        f"({n_events} group events)"
        if len(pairs) == 1 else
        f"Group {group_id}: pairwise land-cover ΔT and ΔEF composites "
        f"({n_events} group events)"
    )
    fig.suptitle(
        figure_title,
        fontsize=19, fontweight="bold", y=0.995,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=TA_COLOR, linewidth=3.2, marker="o",
                   markersize=7, markeredgewidth=0, label="ΔT mean ±1 SE (upper panel)"),
            Line2D([0], [0], color=EF_COLOR, linewidth=3.2, marker="s",
                   markersize=6.5, markeredgewidth=0, label="ΔEF mean ±1 SE (lower panel)"),
            Line2D([0], [0], color="black", linewidth=2.2, linestyle="--",
                   label="Climatological Δ"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3,
        frameon=False, fontsize=13,
    )
    stem = OUT_DIR / f"group_{group_id}_pairwise_landcover_delta_T_EF_group_event_composite"
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved Group {group_id}: {len(pairs)} pair panels", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sites, daily, events, climatology = load_inputs()
    samples = calculate_samples(sites, daily, events, climatology)
    samples, flipped_pairs = orient_pairs_to_positive_hw_peak(samples)
    if not flipped_pairs.empty:
        print(
            "Reversed pairs with negative Day 0..+5 ΔT peaks: "
            + ", ".join(
                f"G{x.GROUP_ID} {x.POSITIVE_IGBP}-{x.NEGATIVE_IGBP}"
                for x in flipped_pairs.itertuples(index=False)
            ),
            flush=True,
        )
    summary = summarize(samples)
    samples.to_csv(OUT_DIR / "all_groups_pairwise_landcover_delta_T_EF_event_samples.csv", index=False)
    summary.to_csv(OUT_DIR / "all_groups_pairwise_landcover_delta_T_EF_summary.csv", index=False)
    for group_id in GROUPS:
        plot_group(group_id, sites, events, summary)


if __name__ == "__main__":
    main()
