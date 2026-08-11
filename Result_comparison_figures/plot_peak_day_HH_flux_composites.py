"""Peak-day half-hourly surface-energy flux composites for Groups 3, 4 and 7.

Peak day follows the existing project definition: within each group-union
heatwave, select the date with the highest selected-site group-mean daily TA.
Solid curves average the HH fluxes across peak dates. Dashed curves average the
matching site/hour climatologies, calculated from non-group-heatwave dates in a
circular +/-7-day day-of-year window.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
HH_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_HH_groupPeriods.parquet")
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
GROUP_SITE_FILE = ROOT / "Statistics/results/site_pair_groups_north_america.csv"
EVENT_FILE = ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
CENTER_FILE = (
    ROOT / "Composite/results/Z500_anomaly/group_event_centers/"
    "group_heatwave_event_center_dates.csv"
)
OUT_DIR = ROOT / "Result_comparison_figures/results/group_3_4_7_analysis"

GROUPS = [3, 4, 7]
VARIABLES = ["NETRAD", "H", "LE"]
COLORS = {"NETRAD": "black", "H": "#d62728", "LE": "#1f77b4"}
DISPLAY = {"NETRAD": "Rn", "H": "H", "LE": "LE"}
IGBP_ORDER = ["CRO", "GRA", "WET", "WSA", "DBF", "MF"]
IGBP_NAMES = {
    "CRO": "Croplands", "GRA": "Grasslands", "WET": "Wetlands",
    "WSA": "Woody savannas", "DBF": "Deciduous broadleaf forest",
    "MF": "Mixed forest",
}
HALF_WINDOW = 7


def noleap_doy(dates):
    doy = dates.dt.dayofyear.copy()
    after_feb = dates.dt.is_leap_year & dates.dt.month.gt(2)
    return doy - after_feb.astype(int)


def circular_distance(values, target):
    distance = (values - target).abs()
    return np.minimum(distance, 365 - distance)


def load_inputs():
    # Match the maximum-common-period site selection used by the preceding
    # boxplot and composite analyses. This consistently excludes US-Twt.
    sites = pd.read_csv(SITE_FILE)
    sites = sites[
        sites["GROUP_ID"].isin(GROUPS) & sites["SELECTED"].eq(True)
    ][["GROUP_ID", "SITE_ID", "IGBP"]].copy()
    sites["IGBP"] = pd.Categorical(sites["IGBP"], IGBP_ORDER, ordered=True)
    sites = sites.sort_values(["GROUP_ID", "IGBP", "SITE_ID"])

    centers = pd.read_csv(CENTER_FILE, parse_dates=["CENTER_DATE"])
    centers = centers[
        centers["GROUP_ID"].isin(GROUPS) & centers["CENTER_STATUS"].eq("KEEP")
    ].copy()
    centers["CENTER_DATE"] = centers["CENTER_DATE"].dt.normalize()

    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    events = events[events["GROUP_ID"].isin(GROUPS)]
    return sites, centers, events


def load_hh(sites):
    columns = ["GROUP_ID", "SITE_ID", "TIMESTAMP_START"] + VARIABLES
    data = pd.read_parquet(
        HH_FILE, columns=columns, filters=[("GROUP_ID", "in", GROUPS)]
    )
    present = set(data["SITE_ID"].unique())
    extra_frames = []
    for site in sites[~sites["SITE_ID"].isin(present)].itertuples(index=False):
        base_path = Path(
            f"/scratch/bell/hu1029/FluxNet_LAHW/HH_dataset/"
            f"SITE_ID={site.SITE_ID}/data.parquet"
        )
        base = pd.read_parquet(
            base_path, columns=["TIMESTAMP_START", "H", "LE"]
        )
        raw_paths = sorted(
            Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/HH").glob(
                f"AMF_{site.SITE_ID}_*_HH_*.csv"
            )
        )
        if len(raw_paths) != 1:
            raise RuntimeError(f"Expected one raw HH file for {site.SITE_ID}: {raw_paths}")
        raw = pd.read_csv(raw_paths[0], usecols=["TIMESTAMP_START", "NETRAD"])
        raw["NETRAD"] = pd.to_numeric(raw["NETRAD"], errors="coerce").mask(
            lambda x: x <= -999
        )
        extra = base.merge(raw, on="TIMESTAMP_START", how="left", validate="one_to_one")
        extra.insert(0, "SITE_ID", site.SITE_ID)
        extra.insert(0, "GROUP_ID", site.GROUP_ID)
        extra_frames.append(extra)
    if extra_frames:
        data = pd.concat([data] + extra_frames, ignore_index=True)
    data = data.merge(sites, on=["GROUP_ID", "SITE_ID"], validate="many_to_one")
    stamp = data["TIMESTAMP_START"].astype("Int64").astype(str).str.zfill(12)
    data["DATETIME"] = pd.to_datetime(stamp, format="%Y%m%d%H%M", errors="coerce")
    data = data.dropna(subset=["DATETIME"]).copy()
    # Remove February 29 so the climatological day coordinate is 1..365.
    data = data[~(data["DATETIME"].dt.month.eq(2) & data["DATETIME"].dt.day.eq(29))]
    data["DATE"] = data["DATETIME"].dt.normalize()
    data["DOY"] = noleap_doy(data["DATETIME"])
    data["HOUR"] = data["DATETIME"].dt.hour + data["DATETIME"].dt.minute / 60.0
    # Preserve physically plausible negative nighttime fluxes while removing
    # residual fill values or extreme corrupt records.
    data["NETRAD"] = data["NETRAD"].where(data["NETRAD"].between(-500, 1500))
    data["H"] = data["H"].where(data["H"].between(-1000, 1500))
    data["LE"] = data["LE"].where(data["LE"].between(-1000, 1500))
    return data


def all_group_heatwave_dates(events):
    dates = set()
    for event in events.itertuples(index=False):
        dates.update(
            (event.GROUP_ID, date.normalize())
            for date in pd.date_range(event.START_DATE, event.END_DATE, freq="D")
        )
    return dates


def make_composites(data, sites, centers, events):
    heatwave_dates = all_group_heatwave_dates(events)
    summaries = []
    event_rows = []
    for site in sites.itertuples(index=False):
        site_data = data[
            data["GROUP_ID"].eq(site.GROUP_ID) & data["SITE_ID"].eq(site.SITE_ID)
        ].copy()
        site_centers = centers[centers["GROUP_ID"].eq(site.GROUP_ID)]
        normal = site_data[
            ~pd.Series(
                list(zip(site_data["GROUP_ID"], site_data["DATE"])),
                index=site_data.index,
            ).isin(heatwave_dates)
        ]

        peak_profiles = []
        baseline_profiles = []
        for event in site_centers.itertuples(index=False):
            peak = site_data[site_data["DATE"].eq(event.CENTER_DATE)]
            target_doy = int(noleap_doy(pd.Series([event.CENTER_DATE])).iloc[0])
            clim = normal[circular_distance(normal["DOY"], target_doy) <= HALF_WINDOW]
            peak_hourly = peak.groupby("HOUR")[VARIABLES].mean()
            clim_hourly = clim.groupby("HOUR")[VARIABLES].mean()
            peak_profiles.append(peak_hourly)
            baseline_profiles.append(clim_hourly)
            for hour in sorted(set(peak_hourly.index) | set(clim_hourly.index)):
                row = {
                    "GROUP_ID": site.GROUP_ID, "SITE_ID": site.SITE_ID,
                    "IGBP": str(site.IGBP), "GROUP_EVENT_ID": event.GROUP_EVENT_ID,
                    "PEAK_DATE": event.CENTER_DATE.date(), "HOUR": hour,
                }
                for variable in VARIABLES:
                    row[f"{variable}_PEAK"] = peak_hourly[variable].get(hour, np.nan)
                    row[f"{variable}_CLIM"] = clim_hourly[variable].get(hour, np.nan)
                event_rows.append(row)

        hours = np.arange(0, 24, 0.5)
        for hour in hours:
            row = {
                "GROUP_ID": site.GROUP_ID, "SITE_ID": site.SITE_ID,
                "IGBP": str(site.IGBP), "HOUR": hour,
                "N_GROUP_EVENTS_TOTAL": len(site_centers),
            }
            for variable in VARIABLES:
                peak_values = [x[variable].get(hour, np.nan) for x in peak_profiles]
                clim_values = [x[variable].get(hour, np.nan) for x in baseline_profiles]
                row[f"{variable}_PEAK_MEAN"] = (
                    np.nanmean(peak_values) if np.isfinite(peak_values).any() else np.nan
                )
                row[f"{variable}_CLIM_MEAN"] = (
                    np.nanmean(clim_values) if np.isfinite(clim_values).any() else np.nan
                )
                row[f"{variable}_N_PEAK_EVENTS"] = int(np.isfinite(peak_values).sum())
            summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(event_rows)


def plot_group(group_id, sites, summary):
    group_sites = sites[sites["GROUP_ID"].eq(group_id)].copy()
    types = [x for x in IGBP_ORDER if x in group_sites["IGBP"].astype(str).values]
    rows = [group_sites[group_sites["IGBP"].astype(str).eq(igbp)] for igbp in types]
    ncols = max(len(row) for row in rows)
    nrows = len(rows)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 3.15 * nrows),
        sharex=True, sharey=True, squeeze=False,
    )
    for row_index, (igbp, row_sites) in enumerate(zip(types, rows)):
        row_sites = row_sites.sort_values("SITE_ID")
        for col_index, site in enumerate(row_sites.itertuples(index=False)):
            ax = axes[row_index, col_index]
            values = summary[
                summary["GROUP_ID"].eq(group_id) & summary["SITE_ID"].eq(site.SITE_ID)
            ]
            for variable in VARIABLES:
                ax.plot(values["HOUR"], values[f"{variable}_PEAK_MEAN"],
                        color=COLORS[variable], linewidth=2.0)
                ax.plot(values["HOUR"], values[f"{variable}_CLIM_MEAN"],
                        color=COLORS[variable], linewidth=1.55, linestyle="--")
            available = int(values["NETRAD_N_PEAK_EVENTS"].max())
            total = int(values["N_GROUP_EVENTS_TOTAL"].max())
            ax.set_title(f"{site.SITE_ID}  (n={available}/{total} events)", fontsize=10)
            if available == 0:
                ax.text(
                    0.5, 0.58, "No valid peak-day\nHH flux data",
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    bbox={"facecolor": "white", "edgecolor": "#999999", "alpha": 0.9},
                )
            ax.axhline(0, color="#777777", linewidth=0.65, alpha=0.6)
            ax.set_xlim(0, 24)
            ax.set_xticks(np.arange(0, 25, 3))
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlabel("Local time (hour)")
            ax.grid(alpha=0.18)
        for col_index in range(len(row_sites), ncols):
            axes[row_index, col_index].set_visible(False)
        # Land-cover type is intentionally placed at the far left of each row.
        first = axes[row_index, 0]
        first.set_ylabel(
            f"{igbp}\n{IGBP_NAMES.get(igbp, igbp)}\n\nFlux (W m$^{{-2}}$)",
            fontsize=10, fontweight="bold", labelpad=12,
        )

    legend = [
        Line2D([0], [0], color=COLORS[v], lw=2, label=DISPLAY[v]) for v in VARIABLES
    ] + [
        Line2D([0], [0], color="#333333", lw=2, label="Peak-day composite"),
        Line2D([0], [0], color="#333333", lw=1.6, ls="--",
               label="Non-HW climatology (same DOY ±7 d)"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=5, frameon=False, fontsize=9)
    n_events = centers_global[centers_global["GROUP_ID"].eq(group_id)].shape[0]
    fig.suptitle(
        f"Group {group_id}: HH flux composite on group-heatwave peak days "
        f"({n_events} group events)", fontsize=14, y=0.995,
    )
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.91))
    stem = OUT_DIR / f"group_{group_id}_peak_day_HH_flux_composite"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sites_global, centers_global, events_global = load_inputs()
    summary_path = OUT_DIR / "peak_day_HH_flux_composite_summary.csv"
    if "--plot-only" in sys.argv:
        summary = pd.read_csv(summary_path)
    else:
        hh = load_hh(sites_global)
        summary, event_level = make_composites(
            hh, sites_global, centers_global, events_global
        )
        summary.to_csv(summary_path, index=False)
        event_level.to_csv(OUT_DIR / "peak_day_HH_flux_event_profiles.csv", index=False)
        centers_global.to_csv(OUT_DIR / "group_3_4_7_peak_dates.csv", index=False)
    for group_id in GROUPS:
        plot_group(group_id, sites_global, summary)
    print(f"Saved three group figures and composite tables to {OUT_DIR}")
