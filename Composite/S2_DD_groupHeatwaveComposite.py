"""DD composites aligned to the union of site heatwaves within each group."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import S1_DD_heatwaveComposite as base


OUT_DIR = Path(__file__).resolve().parent / "results/DD/group_events"
ANALYSIS_SITE_FILE = (
    base.ROOT
    / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
)
SITE_ELEVATION_FILE = (
    base.ROOT
    / "Statistics/results/S2b_FLUXNET_siteClimatology/group_site_elevation.csv"
)


def merge_group_events(site_events):
    """Return consecutive runs in the union of all site heatwave intervals."""
    rows = []
    for group_id, events in site_events.groupby("GROUP_ID", sort=True):
        intervals = events.sort_values(["START_DATE", "END_DATE"])
        merged = []
        for event in intervals.itertuples(index=False):
            if not merged or event.START_DATE > merged[-1]["END_DATE"] + pd.Timedelta(days=1):
                merged.append({
                    "START_DATE": event.START_DATE,
                    "END_DATE": event.END_DATE,
                    "SITE_EVENT_IDS": [event.EVENT_ID],
                    "SITE_IDS": {event.SITE_ID},
                })
            else:
                merged[-1]["END_DATE"] = max(merged[-1]["END_DATE"], event.END_DATE)
                merged[-1]["SITE_EVENT_IDS"].append(event.EVENT_ID)
                merged[-1]["SITE_IDS"].add(event.SITE_ID)
        for number, event in enumerate(merged, start=1):
            rows.append({
                "GROUP_ID": group_id,
                "GROUP_EVENT_ID": f"G{group_id}_GHW{number:03d}",
                "START_DATE": event["START_DATE"],
                "END_DATE": event["END_DATE"],
                "DURATION_DAYS": (event["END_DATE"] - event["START_DATE"]).days + 1,
                "N_SITE_EVENTS": len(event["SITE_EVENT_IDS"]),
                "N_TRIGGER_SITES": len(event["SITE_IDS"]),
                "TRIGGER_SITE_IDS": ";".join(sorted(event["SITE_IDS"])),
                "SOURCE_SITE_EVENT_IDS": ";".join(event["SITE_EVENT_IDS"]),
            })
    return pd.DataFrame(rows)


def make_group_event_windows(group_events, analysis_sites):
    """Expand every group onset for every selected site in that group."""
    rows = []
    site_lookup = {
        group_id: sites[["SITE_ID", "IGBP"]].to_dict("records")
        for group_id, sites in analysis_sites.groupby("GROUP_ID")
    }
    for event in group_events.itertuples(index=False):
        for site in site_lookup[event.GROUP_ID]:
            for relative_day in range(-base.WINDOW_DAYS, base.WINDOW_DAYS + 1):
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


def make_group_event_day_samples(group_events, analysis_sites, daily):
    """Extract site anomalies on the same group-event calendar days."""
    rows = []
    site_lookup = {
        group_id: sites[["SITE_ID", "IGBP"]].to_dict("records")
        for group_id, sites in analysis_sites.groupby("GROUP_ID")
    }
    for event in group_events.itertuples(index=False):
        event_dates = pd.date_range(event.START_DATE, event.END_DATE, freq="D")
        for site in site_lookup[event.GROUP_ID]:
            for date in event_dates:
                rows.append({
                    "GROUP_ID": event.GROUP_ID,
                    "SITE_ID": site["SITE_ID"],
                    "IGBP": site["IGBP"],
                    "EVENT_ID": event.GROUP_EVENT_ID,
                    "DATE": date,
                })
    samples = pd.DataFrame(rows).merge(
        daily[["SITE_ID", "DATE", "TA_ANOM", "EF_ANOM"]],
        on=["SITE_ID", "DATE"], how="left", validate="many_to_one",
    )

    # The calendar-day sample count must be identical among sites in a group.
    counts = samples.groupby(["GROUP_ID", "SITE_ID"]).size()
    unequal_groups = counts.groupby("GROUP_ID").nunique()
    unequal_groups = unequal_groups[unequal_groups.ne(1)]
    if not unequal_groups.empty:
        raise RuntimeError(
            "Group-event day counts differ among sites in groups: "
            + ", ".join(map(str, unequal_groups.index))
        )
    return samples


def plot_group_event_ta_anomaly_boxplot(samples, analysis_sites):
    """Plot site TA anomalies sampled on group-public heatwave days."""
    group_ids = sorted(samples["GROUP_ID"].unique())
    n_group_rows = ceil(len(group_ids) / 3)
    elevation = pd.read_csv(SITE_ELEVATION_FILE)
    elevation_min = elevation.groupby("GROUP_ID")["LOCATION_ELEV"].min().to_dict()
    elevation_max = elevation.groupby("GROUP_ID")["LOCATION_ELEV"].max().to_dict()

    fig, axes = base.plt.subplots(
        n_group_rows, 3, figsize=(15, 3.75 * n_group_rows), squeeze=False
    )
    for ax, group_id in zip(axes.flat, group_ids):
        data = samples[samples["GROUP_ID"].eq(group_id)]
        site_info = (
            analysis_sites.loc[analysis_sites["GROUP_ID"].eq(group_id), ["IGBP", "SITE_ID"]]
            .drop_duplicates()
            .sort_values(["IGBP", "SITE_ID"])
            .reset_index(drop=True)
        )
        positions = np.arange(1, len(site_info) + 1)
        site_samples = [
            data.loc[data["SITE_ID"].eq(site_id), "TA_ANOM"].dropna()
            for site_id in site_info["SITE_ID"]
        ]
        boxes = ax.boxplot(
            site_samples, positions=positions, patch_artist=True,
            tick_labels=site_info["SITE_ID"],
        )
        for box, igbp in zip(boxes["boxes"], site_info["IGBP"]):
            box.set_facecolor(base.IGBP_COLORS[igbp])
            box.set_alpha(0.65)
        for position, igbp, values in zip(positions, site_info["IGBP"], site_samples):
            jitter = np.linspace(-0.08, 0.08, len(values))
            ax.scatter(
                position + jitter, values, s=10,
                color=base.IGBP_COLORS[igbp], alpha=0.5,
            )
        ax.tick_params(axis="x", labelrotation=45)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        type_change = site_info["IGBP"].ne(site_info["IGBP"].shift())
        for boundary in np.flatnonzero(type_change.to_numpy())[1:]:
            ax.axvline(boundary + 0.5, color="gray", linewidth=0.7, alpha=0.5)
        group_types = site_info["IGBP"].drop_duplicates().tolist()
        ax.legend(
            handles=[Patch(color=base.IGBP_COLORS[x], label=x) for x in group_types],
            title="IGBP", fontsize=7, title_fontsize=8, frameon=False,
        )
        analysis_start = pd.to_datetime(
            analysis_sites.loc[analysis_sites["GROUP_ID"].eq(group_id), "ANALYSIS_START"].iloc[0]
        )
        analysis_end = pd.to_datetime(
            analysis_sites.loc[analysis_sites["GROUP_ID"].eq(group_id), "ANALYSIS_END"].iloc[0]
        )
        n_years = analysis_end.year - analysis_start.year + 1
        ax.set_title(
            f"Group {group_id}: {n_years} years; "
            f"elev.={elevation_min[group_id]:.0f}-{elevation_max[group_id]:.0f} m"
        )
        ax.set_ylabel("TA anomaly on group heatwave days (°C)")
        ax.grid(axis="y", alpha=0.2)

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    fig.tight_layout()
    output = OUT_DIR / "group_site_boxplot_group_heatwave_ta_anomaly.png"
    fig.savefig(output, dpi=250)
    base.plt.close(fig)
    return output


def plot_group_event_ta_anomaly_igbp_boxplot(samples, analysis_sites):
    """Plot group-event-day TA anomalies with one box per IGBP type."""
    group_ids = sorted(samples["GROUP_ID"].unique())
    n_group_rows = ceil(len(group_ids) / 3)
    elevation = pd.read_csv(SITE_ELEVATION_FILE)
    elevation_min = elevation.groupby("GROUP_ID")["LOCATION_ELEV"].min().to_dict()
    elevation_max = elevation.groupby("GROUP_ID")["LOCATION_ELEV"].max().to_dict()

    fig, axes = base.plt.subplots(
        n_group_rows, 3, figsize=(15, 3.75 * n_group_rows), squeeze=False
    )
    for ax, group_id in zip(axes.flat, group_ids):
        data = samples[samples["GROUP_ID"].eq(group_id)]
        types = sorted(data["IGBP"].unique())
        type_samples = [
            data.loc[data["IGBP"].eq(igbp), "TA_ANOM"].dropna()
            for igbp in types
        ]
        site_counts = {
            igbp: data.loc[data["IGBP"].eq(igbp), "SITE_ID"].nunique()
            for igbp in types
        }
        type_labels = [
            f"{igbp}\n(n={site_counts[igbp]} "
            f"{'site' if site_counts[igbp] == 1 else 'sites'})"
            for igbp in types
        ]
        boxes = ax.boxplot(
            type_samples, patch_artist=True, tick_labels=type_labels
        )
        for box, igbp in zip(boxes["boxes"], types):
            box.set_facecolor(base.IGBP_COLORS[igbp])
            box.set_alpha(0.6)
        for position, (igbp, values) in enumerate(
            zip(types, type_samples), start=1
        ):
            jitter = np.linspace(-0.08, 0.08, len(values))
            ax.scatter(
                position + jitter, values, s=10,
                color=base.IGBP_COLORS[igbp], alpha=0.5,
            )
        analysis_start = pd.to_datetime(
            analysis_sites.loc[
                analysis_sites["GROUP_ID"].eq(group_id), "ANALYSIS_START"
            ].iloc[0]
        )
        analysis_end = pd.to_datetime(
            analysis_sites.loc[
                analysis_sites["GROUP_ID"].eq(group_id), "ANALYSIS_END"
            ].iloc[0]
        )
        n_years = analysis_end.year - analysis_start.year + 1
        ax.set_title(
            f"Group {group_id}: {n_years} years; "
            f"elev.={elevation_min[group_id]:.0f}-{elevation_max[group_id]:.0f} m"
        )
        ax.set_ylabel("TA anomaly on group heatwave days (°C)")
        ax.grid(axis="y", alpha=0.2)

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    fig.tight_layout()
    output = OUT_DIR / "group_igbp_group_heatwave_ta_anomaly.png"
    fig.savefig(output, dpi=250)
    base.plt.close(fig)
    return output


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(
        base.DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA", "P", "LE", "H",
                 "NETRAD", "VPD", "GPP"],
    )
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE"])
    daily = daily[~(daily["DATE"].dt.month.eq(2) & daily["DATE"].dt.day.eq(29))].copy()
    daily["DOY"] = base.noleap_day_of_year(daily["DATE"])
    turbulent_sum = daily["LE"] + daily["H"]
    valid_ef = (
        daily["LE"].ge(0) & daily["H"].ge(0)
        & turbulent_sum.gt(base.EF_MIN_TURBULENT_FLUX)
    )
    daily["EF"] = (daily["LE"] / turbulent_sum).where(valid_ef)
    daily["EF"] = daily["EF"].where(daily["EF"].between(0, 1))

    print("Calculating site calendar-day climatologies", flush=True)
    daily, climatology = base.add_site_climatology_anomalies(daily)
    climatology.to_csv(OUT_DIR / "DD_site_daily_climatology.csv", index=False)

    site_events = pd.read_csv(
        base.EVENT_FILE, parse_dates=["START_DATE", "END_DATE"]
    )
    group_events = merge_group_events(site_events)
    group_events.to_csv(OUT_DIR / "DD_group_heatwave_events.csv", index=False)

    analysis_sites = pd.read_csv(ANALYSIS_SITE_FILE)
    analysis_sites = analysis_sites[analysis_sites["SELECTED"].eq(True)].copy()
    windows = make_group_event_windows(group_events, analysis_sites)
    samples = windows.merge(
        daily[["SITE_ID", "DATE"] + base.ANOMALY_VARIABLES],
        on=["SITE_ID", "DATE"], how="left", validate="many_to_one",
    )
    samples.to_csv(OUT_DIR / "DD_group_heatwave_composite_event_samples.csv", index=False)

    event_day_samples = make_group_event_day_samples(
        group_events, analysis_sites, daily
    )
    event_day_samples.to_csv(
        OUT_DIR / "DD_group_heatwave_event_day_anomaly_samples.csv", index=False
    )
    # Retain the original TA-named output for downstream compatibility.
    event_day_samples[[
        "GROUP_ID", "SITE_ID", "IGBP", "EVENT_ID", "DATE", "TA_ANOM"
    ]].to_csv(
        OUT_DIR / "DD_group_heatwave_event_day_TA_anomaly_samples.csv", index=False
    )
    boxplot_file = plot_group_event_ta_anomaly_boxplot(
        event_day_samples, analysis_sites
    )
    print(f"Saved {boxplot_file.name}", flush=True)
    igbp_boxplot_file = plot_group_event_ta_anomaly_igbp_boxplot(
        event_day_samples, analysis_sites
    )
    print(f"Saved {igbp_boxplot_file.name}", flush=True)

    aggregations = {}
    for variable in base.ANOMALY_VARIABLES:
        aggregations[variable] = (variable, "mean")
        aggregations[f"{variable}_SE"] = (
            variable, lambda x: x.std(ddof=1) / np.sqrt(x.count())
        )
        aggregations[f"{variable}_N"] = (variable, "count")
    summary = samples.groupby(
        ["GROUP_ID", "SITE_ID", "IGBP", "RELATIVE_DAY"], as_index=False
    ).agg(**aggregations)
    event_counts = group_events.groupby("GROUP_ID")["GROUP_EVENT_ID"].nunique().rename("N_EVENTS")
    summary = summary.merge(event_counts, on="GROUP_ID", how="left")
    summary.to_csv(OUT_DIR / "DD_group_heatwave_composite_site_summary.csv", index=False)

    group_ids = sorted(analysis_sites["GROUP_ID"].unique())
    for variable in base.ANOMALY_VARIABLES:
        base.plot_composite(
            summary, group_ids, variable, out_dir=OUT_DIR,
            title_prefix="DD group-union heatwave-onset composite",
        )
        print(f"Saved {variable} group-event composite", flush=True)
    print(
        f"Merged {len(site_events)} site events into {len(group_events)} group events; "
        f"results saved to {OUT_DIR}", flush=True,
    )


if __name__ == "__main__":
    main()
