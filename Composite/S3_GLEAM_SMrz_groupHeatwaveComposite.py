"""GLEAM root-zone soil-moisture composites around group heatwave onsets."""

from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import S1_DD_heatwaveComposite as base


GLEAM_SITE_FILE = Path(
    "/scratch/bell/hu1029/FluxNet_LAHW/"
    "GLEAM_SMrz_selectedSites_2001_2024_daily.parquet"
)
GROUP_EVENT_FILE = (
    base.ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
)
GROUP_FILE = base.ROOT / "Statistics/results/site_pair_groups_north_america.csv"
ANALYSIS_SITE_FILE = (
    base.ROOT
    / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "results/GLEAM_SMrz/group_events"

WINDOW_BEFORE = 40
WINDOW_AFTER = 10
CLIMATOLOGY_WINDOW_DAYS = 15


def load_site_smrz(site_info):
    """Load the previously validated nearest-valid-cell site extraction."""
    daily = pd.read_parquet(GLEAM_SITE_FILE)
    keep_ids = set(site_info["SITE_ID"])
    daily = daily[daily["SITE_ID"].isin(keep_ids)].copy()
    mapping = daily[[
        "GROUP_ID", "SITE_ID", "IGBP", "GLEAM_LAT", "GLEAM_LON",
        "GRID_DISTANCE_KM",
    ]].drop_duplicates("SITE_ID")
    mapping["GRID_ID"] = (
        mapping["GLEAM_LAT"].map(lambda x: f"{x:.2f}") + "_"
        + mapping["GLEAM_LON"].map(lambda x: f"{x:.2f}")
    )
    daily = daily.merge(mapping[["SITE_ID", "GRID_ID"]], on="SITE_ID", how="left")
    return daily, mapping


def calculate_grid_anomalies(daily):
    """Subtract a 15-day calendar climatology calculated per GLEAM cell."""
    daily = daily[
        ~(daily["DATE"].dt.month.eq(2) & daily["DATE"].dt.day.eq(29))
    ].copy()
    daily["DOY"] = base.noleap_day_of_year(daily["DATE"])

    # Collapse duplicate site extractions before calculating each grid once.
    grid_daily = daily[["GRID_ID", "DATE", "DOY", "SMrz"]].drop_duplicates(
        ["GRID_ID", "DATE"]
    )
    half_window = CLIMATOLOGY_WINDOW_DAYS // 2
    rows = []
    for grid_id, grid in grid_daily.groupby("GRID_ID", sort=False):
        for doy in range(1, 366):
            distance = (grid["DOY"] - doy).abs()
            in_window = np.minimum(distance, 365 - distance).le(half_window)
            sample = grid.loc[in_window, "SMrz"].dropna()
            rows.append({
                "GRID_ID": grid_id, "DOY": doy,
                "N_CLIM_SAMPLES": len(sample),
                "SMrz_CLIM": sample.mean(),
            })
    climatology = pd.DataFrame(rows)
    daily = daily.merge(climatology, on=["GRID_ID", "DOY"], how="left")
    daily["SMrz_ANOM"] = daily["SMrz"] - daily["SMrz_CLIM"]
    return daily, climatology


def make_windows(group_events, site_info):
    """Expand every group onset for all selected sites in the group."""
    rows = []
    site_lookup = {
        group_id: sites[["SITE_ID", "IGBP"]].to_dict("records")
        for group_id, sites in site_info.groupby("GROUP_ID")
    }
    for event in group_events.itertuples(index=False):
        for site in site_lookup[event.GROUP_ID]:
            for relative_day in range(-WINDOW_BEFORE, WINDOW_AFTER + 1):
                rows.append({
                    "GROUP_ID": event.GROUP_ID,
                    "SITE_ID": site["SITE_ID"],
                    "IGBP": site["IGBP"],
                    "EVENT_ID": event.GROUP_EVENT_ID,
                    "EVENT_START": event.START_DATE,
                    "RELATIVE_DAY": relative_day,
                    "DATE": event.START_DATE + pd.Timedelta(days=relative_day),
                })
    return pd.DataFrame(rows)


def plot_composite(summary, group_ids):
    ncols = 3
    nrows = ceil(len(group_ids) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows),
        sharex=True, sharey=False, squeeze=False,
    )
    for ax, group_id in zip(axes.flat, group_ids):
        group = summary[summary["GROUP_ID"].eq(group_id)].copy()
        group["IGBP"] = pd.Categorical(
            group["IGBP"], base.IGBP_ORDER, ordered=True
        )
        group = group.sort_values(["IGBP", "SITE_ID", "RELATIVE_DAY"])
        plotted = False
        for site_id, site in group.groupby("SITE_ID", sort=False):
            valid = site["SMrz_ANOM"].notna()
            if not valid.any():
                continue
            igbp = str(site["IGBP"].iloc[0])
            n_events = int(site["N_EVENTS"].iloc[0])
            ax.plot(
                site.loc[valid, "RELATIVE_DAY"], site.loc[valid, "SMrz_ANOM"],
                color=base.IGBP_COLORS.get(igbp, "#555555"), linewidth=1.6,
                label=f"{site_id} ({igbp}, n={n_events})",
            )
            plotted = True
        if not plotted:
            ax.text(0.5, 0.5, "No valid GLEAM data", transform=ax.transAxes,
                    ha="center", va="center")
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.6)
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.55)
        ax.set_title(f"Group {group_id}")
        ax.set_xticks([-40, -30, -20, -10, 0, 10])
        ax.margins(y=0.05)
        ax.grid(alpha=0.18)
        if plotted:
            ax.legend(fontsize=6.3, frameon=False, loc="best")

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Days from group heatwave onset")
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel("SMrz anomaly (m³ m⁻³)")
    fig.suptitle(
        "GLEAM root-zone soil-moisture response around group heatwave onset",
        fontsize=14,
    )
    fig.tight_layout()
    stem = OUT_DIR / "GLEAM_SMrz_group_heatwave_composite_day-40_day+10"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = pd.read_csv(GROUP_FILE)
    selected = pd.read_csv(ANALYSIS_SITE_FILE)
    selected = selected[selected["SELECTED"].eq(True)][["GROUP_ID", "SITE_ID"]]
    site_info = groups.merge(selected, on=["GROUP_ID", "SITE_ID"], how="inner")

    print("Loading validated site-level GLEAM extraction", flush=True)
    daily, mapping = load_site_smrz(site_info)
    mapping.to_csv(OUT_DIR / "GLEAM_SMrz_site_grid_mapping.csv", index=False)
    daily, climatology = calculate_grid_anomalies(daily)
    climatology.to_csv(OUT_DIR / "GLEAM_SMrz_grid_daily_climatology.csv", index=False)

    group_events = pd.read_csv(
        GROUP_EVENT_FILE, parse_dates=["START_DATE", "END_DATE"]
    )
    data_start = daily["DATE"].min()
    data_end = daily["DATE"].max()
    full_window = (
        group_events["START_DATE"].sub(pd.Timedelta(days=WINDOW_BEFORE)).ge(data_start)
        & group_events["START_DATE"].add(pd.Timedelta(days=WINDOW_AFTER)).le(data_end)
    )
    group_events["GLEAM_WINDOW_STATUS"] = np.where(
        full_window, "KEEP", "EXCLUDED_INCOMPLETE_GLEAM_WINDOW"
    )
    group_events.to_csv(OUT_DIR / "GLEAM_SMrz_group_event_selection.csv", index=False)
    kept_events = group_events[full_window].copy()

    windows = make_windows(kept_events, site_info)
    samples = windows.merge(
        daily[["SITE_ID", "DATE", "GRID_ID", "SMrz", "SMrz_CLIM", "SMrz_ANOM"]],
        on=["SITE_ID", "DATE"], how="left", validate="many_to_one",
    )
    samples.to_csv(OUT_DIR / "GLEAM_SMrz_group_composite_event_samples.csv", index=False)
    summary = samples.groupby(
        ["GROUP_ID", "SITE_ID", "IGBP", "RELATIVE_DAY"], as_index=False
    ).agg(
        SMrz_ANOM=("SMrz_ANOM", "mean"),
        SMrz_ANOM_SE=("SMrz_ANOM", lambda x: x.std(ddof=1) / np.sqrt(x.count())),
        N_VALID=("SMrz_ANOM", "count"),
    )
    counts = kept_events.groupby("GROUP_ID")["GROUP_EVENT_ID"].nunique().rename("N_EVENTS")
    summary = summary.merge(counts, on="GROUP_ID", how="left")
    summary.to_csv(OUT_DIR / "GLEAM_SMrz_group_composite_site_summary.csv", index=False)
    plot_composite(summary, sorted(site_info["GROUP_ID"].unique()))
    print(
        f"Kept {len(kept_events)}/{len(group_events)} group events; "
        f"results saved to {OUT_DIR}", flush=True,
    )


if __name__ == "__main__":
    main()
