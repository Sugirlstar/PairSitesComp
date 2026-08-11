"""Shared data loading, heatwave analysis, statistics, and plotting workflow.

Do not normally run this file directly. Use S2a, S2b, or S2c, which configure
the data source, climatology mode, matched period, and output directory before
executing this common workflow.
"""

import os
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import false_discovery_control, kruskal


# =============================================================================
# Parameters
# =============================================================================
CLIMATOLOGY_WINDOW_DAYS = 15
TEMPERATURE_PERCENTILE = 0.90
MIN_HEATWAVE_DAYS = 3
SIGNIFICANCE_LEVEL = 0.05
MONTHS = [5, 6, 7, 8, 9]  # MJJAS
MIN_COMMON_YEARS = 5

# Fixed IGBP colours shared with S3_MJJAS_temperaturePDF.py.
IGBP_COLORS = {
    # The ten classes currently present use deliberately distinct colours.
    "ENF": "#006400",
    "DBF": "#0FB10F",
    "MF":  "#179494",
    "CSH": "#89AF3C",
    "OSH": "#A87F49",
    "WSA": "#764747",
    "SAV": "#F59DAC",
    "GRA": "#FFA500",
    "WET": "#436DCF",
    "CRO": "#D61717",
    # Stable fallback mapping for IGBP classes not currently represented.
    "EBF": "#006400",
    "DNF": "#8CD17D",
    "CVM": "#EDC948",
    "URB": "#A51C30",
    "SNO": "#BAB0AC",
    "BSV": "#D4A72C",
    "WAT": "#2F5597",
}

DATA_SOURCE = os.environ.get("HEATWAVE_DATA_SOURCE", "FLUXNET").upper()
CLIMATOLOGY_MODE = os.environ.get("HEATWAVE_CLIMATOLOGY_MODE", "SITE").upper()
MATCH_FLUXNET_PERIOD = os.environ.get("HEATWAVE_MATCH_FLUXNET_PERIOD", "0") == "1"
DD_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD.parquet")
ERA5_DIR = Path(
    os.environ.get(
        "HEATWAVE_ERA5_DIR",
        "/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/ERA5",
    )
)
ERA5_RAW_FILE = Path(
    os.environ.get(
        "HEATWAVE_ERA5_RAW_FILE",
        "/scratch/bell/hu1029/Data/processed/ERA5_t2m/"
        "ERA5_t2m_global_1979_2025_daily.nc",
    )
)
GROUP_FILE = Path(__file__).resolve().parent / "results/site_pair_groups_north_america.csv"
SITE_META = Path("/scratch/bell/hu1029/FluxNet_LAHW/filtered_site_metadata.csv")
OUT_DIR = Path(
    os.environ.get(
        "HEATWAVE_OUT_DIR",
        str(
            Path(__file__).resolve().parent
            / "results/S2b_FLUXNET_siteClimatology"
        ),
    )
)
FIG_DIR = OUT_DIR / os.environ.get("HEATWAVE_FIG_SUBDIR", "figures_test")


def noleap_day_of_year(dates):
    """Return day 1-365 after removing February 29."""
    doy = dates.dt.dayofyear.copy()
    after_february = dates.dt.is_leap_year & (dates.dt.month > 2)
    return doy - after_february.astype(int)


def load_daily_temperature(site_ids):
    """Load site daily temperature into SITE_ID, TIMESTAMP, TA columns."""
    if DATA_SOURCE == "FLUXNET":
        return pd.read_parquet(
            DD_FILE,
            columns=["SITE_ID", "TIMESTAMP", "TA"],
            filters=[("SITE_ID", "in", site_ids)],
        )

    if DATA_SOURCE == "ERA5_RAW":
        import xarray as xr

        locations = (
            groups.set_index("SITE_ID")
            .loc[site_ids, ["LOCATION_LAT", "LOCATION_LONG"]]
            .copy()
        )
        # The ERA5 file uses 0--360 degrees longitude.
        locations["ERA5_LONGITUDE_REQUESTED"] = (
            locations["LOCATION_LONG"] % 360
        )

        site_coord = pd.Index(site_ids, name="SITE_ID")
        requested_lat = xr.DataArray(
            locations["LOCATION_LAT"].to_numpy(),
            coords={"SITE_ID": site_coord},
            dims="SITE_ID",
        )
        requested_lon = xr.DataArray(
            locations["ERA5_LONGITUDE_REQUESTED"].to_numpy(),
            coords={"SITE_ID": site_coord},
            dims="SITE_ID",
        )

        with xr.open_dataset(ERA5_RAW_FILE) as dataset:
            temperature = dataset["VAR_2T"].sel(
                latitude=requested_lat,
                longitude=requested_lon,
                method="nearest",
            )
            units = temperature.attrs.get("units", "").strip().lower()
            if units in {"k", "kelvin"}:
                temperature = temperature - 273.15
            elif units not in {"degc", "degree_celsius", "degrees_celsius", "c"}:
                raise ValueError(
                    f"Unsupported VAR_2T units {temperature.attrs.get('units')!r}"
                )

            grid_mapping = locations.reset_index()
            grid_mapping["ERA5_LATITUDE"] = temperature["latitude"].to_numpy()
            grid_mapping["ERA5_LONGITUDE"] = temperature["longitude"].to_numpy()
            grid_mapping.to_csv(OUT_DIR / "site_era5_grid_mapping.csv", index=False)

            # Only the selected 51 point series are brought into memory.
            temperature = temperature.transpose("SITE_ID", "time").load()

        extracted = temperature.to_dataframe(name="TA").reset_index()
        extracted["TIMESTAMP"] = extracted["time"].dt.strftime("%Y%m%d")
        return extracted[["SITE_ID", "TIMESTAMP", "TA"]]

    if DATA_SOURCE != "ERA5":
        raise ValueError(
            f"Unknown HEATWAVE_DATA_SOURCE={DATA_SOURCE!r}; "
            "use FLUXNET, ERA5, or ERA5_RAW"
        )

    frames = []
    missing_sites = []
    for site_id in site_ids:
        matches = sorted(ERA5_DIR.glob(f"AMF_{site_id}_FLUXNET_ERA5_DD_*.csv"))
        if not matches:
            missing_sites.append(site_id)
            continue
        if len(matches) > 1:
            names = ", ".join(path.name for path in matches)
            raise RuntimeError(f"Multiple ERA5 DD files found for {site_id}: {names}")

        site = pd.read_csv(matches[0], usecols=["TIMESTAMP", "TA_ERA"])
        site = site.rename(columns={"TA_ERA": "TA"})
        site.insert(0, "SITE_ID", site_id)
        frames.append(site)

    if missing_sites:
        raise FileNotFoundError(
            "Missing ERA5 DD files for grouped sites: " + ", ".join(missing_sites)
        )
    if not frames:
        raise RuntimeError(f"No ERA5 DD files found in {ERA5_DIR}")
    return pd.concat(frames, ignore_index=True)


def load_fluxnet_site_periods(site_ids):
    """Return the observed first and last date for every FLUXNET site."""
    observed = pd.read_parquet(
        DD_FILE,
        columns=["SITE_ID", "TIMESTAMP"],
        filters=[("SITE_ID", "in", site_ids)],
    )
    observed["DATE"] = pd.to_datetime(
        observed["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    return observed.dropna(subset=["DATE"]).groupby("SITE_ID")["DATE"].agg(
        ["min", "max"]
    )


def select_maximum_common_period_subset(group_sites, site_periods):
    """Select the largest cross-IGBP site subset spanning >= MIN_COMMON_YEARS.

    A short-record site must not exclude an otherwise valid group. Candidate
    subsets are ranked by site count, then overlap duration, then site IDs for
    deterministic tie-breaking.
    """
    site_igbp = group_sites.set_index("SITE_ID")["IGBP"].to_dict()
    site_ids = sorted(group_sites["SITE_ID"])
    candidates = []
    for subset_size in range(len(site_ids), 1, -1):
        for subset in combinations(site_ids, subset_size):
            if len({site_igbp[site_id] for site_id in subset}) < 2:
                continue
            common_start = site_periods.loc[list(subset), "min"].max()
            common_end = site_periods.loc[list(subset), "max"].min()
            if pd.isna(common_start) or pd.isna(common_end) or common_start > common_end:
                continue
            n_years = common_end.year - common_start.year + 1
            if n_years < MIN_COMMON_YEARS:
                continue
            candidates.append({
                "sites": subset,
                "start": common_start,
                "end": common_end,
                "n_years": n_years,
                "duration_days": (common_end - common_start).days + 1,
            })
        if candidates:
            break
    if not candidates:
        return None
    return sorted(
        candidates,
        key=lambda x: (-len(x["sites"]), -x["duration_days"], x["sites"]),
    )[0]


def main():
    """Run the configured shared heatwave-analysis workflow."""
    global groups

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    groups = pd.read_csv(GROUP_FILE)
    site_meta = pd.read_csv(SITE_META)
    group_elevation = groups.copy()
    if "LOCATION_ELEV" not in group_elevation:
        group_elevation = group_elevation.merge(
            site_meta[["SITE_ID", "LOCATION_ELEV"]], on="SITE_ID", how="left"
        )
    group_elevation["GROUP_ELEV_MIN"] = group_elevation.groupby("GROUP_ID")[
        "LOCATION_ELEV"
    ].transform("min")
    group_elevation["GROUP_ELEV_MAX"] = group_elevation.groupby("GROUP_ID")[
        "LOCATION_ELEV"
    ].transform("max")
    group_elevation.to_csv(OUT_DIR / "group_site_elevation.csv", index=False)
    elevation_min = group_elevation.groupby("GROUP_ID")["GROUP_ELEV_MIN"].first().to_dict()
    elevation_max = group_elevation.groupby("GROUP_ID")["GROUP_ELEV_MAX"].first().to_dict()

    site_ids = groups["SITE_ID"].unique().tolist()
    fluxnet_site_periods = (
        load_fluxnet_site_periods(site_ids) if MATCH_FLUXNET_PERIOD else None
    )
    print(
        f"[1/6] Loaded {len(site_ids)} sites in {groups['GROUP_ID'].nunique()} groups",
        flush=True,
    )
    print("[1/6] Saved group site elevations", flush=True)

    daily = load_daily_temperature(site_ids)
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE"])
    daily = daily[~((daily["DATE"].dt.month == 2) & (daily["DATE"].dt.day == 29))]
    daily["DOY"] = noleap_day_of_year(daily["DATE"])
    daily = daily.merge(groups[["GROUP_ID", "SITE_ID", "IGBP"]], on="SITE_ID")
    print(
        f"[1/6] Loaded {len(daily):,} {DATA_SOURCE} daily temperature records",
        flush=True,
    )

    half_window = CLIMATOLOGY_WINDOW_DAYS // 2
    mjjas_doys = pd.date_range("2001-05-01", "2001-09-30").dayofyear
    climatology_rows = []
    event_rows = []
    annual_rows = []
    analysis_periods = {}
    analysis_site_rows = []

    print(
        f"[2/6] Calculating {CLIMATOLOGY_MODE.lower()} climatology and "
        "identifying heatwaves",
        flush=True,
    )
    for group_number, (group_id, group_sites) in enumerate(groups.groupby("GROUP_ID"), start=1):
        group_daily = daily[daily["GROUP_ID"] == group_id].copy()

        # Retain the largest cross-IGBP subset with >=5 common years. A single
        # short-record site must not exclude the rest of an otherwise valid group.
        if MATCH_FLUXNET_PERIOD:
            site_periods = fluxnet_site_periods.loc[group_sites["SITE_ID"]]
        else:
            site_periods = group_daily.groupby("SITE_ID")["DATE"].agg(["min", "max"])
        selection = select_maximum_common_period_subset(group_sites, site_periods)
        selected_ids = set(selection["sites"]) if selection else set()
        common_start = selection["start"] if selection else pd.NaT
        common_end = selection["end"] if selection else pd.NaT
        for site_row in group_sites.itertuples(index=False):
            analysis_site_rows.append({
                "GROUP_ID": group_id,
                "SITE_ID": site_row.SITE_ID,
                "IGBP": site_row.IGBP,
                "SELECTED": site_row.SITE_ID in selected_ids,
                "SITE_STATUS": (
                    "KEEP" if site_row.SITE_ID in selected_ids
                    else "EXCLUDED_FROM_MAX_COMMON_SUBSET"
                ),
                "SITE_DATA_START": site_periods.loc[site_row.SITE_ID, "min"],
                "SITE_DATA_END": site_periods.loc[site_row.SITE_ID, "max"],
                "ANALYSIS_START": common_start,
                "ANALYSIS_END": common_end,
            })
        group_sites = group_sites[group_sites["SITE_ID"].isin(selected_ids)].copy()
        group_daily = group_daily[group_daily["SITE_ID"].isin(selected_ids)].copy()
        group_daily = group_daily[
            group_daily["DATE"].between(common_start, common_end)
        ].copy()
        n_analysis_years = group_daily["DATE"].dt.year.nunique()
        analysis_periods[group_id] = {
            "GROUP_ID": group_id,
            "ANALYSIS_START": common_start,
            "ANALYSIS_END": common_end,
            "N_ANALYSIS_YEARS": n_analysis_years,
            "STATUS": (
                "KEEP" if n_analysis_years >= MIN_COMMON_YEARS
                else f"EXCLUDED_LT_{MIN_COMMON_YEARS}_YEARS"
            ),
        }

        print(
            f"  Group {group_id} ({group_number}/{groups['GROUP_ID'].nunique()}): "
            f"{group_sites['SITE_ID'].nunique()}/{len(site_periods)} sites selected, "
            f"{common_start.date() if pd.notna(common_start) else 'NA'} to "
            f"{common_end.date() if pd.notna(common_end) else 'NA'} "
            f"({n_analysis_years} years), {len(group_daily):,} daily records",
            flush=True,
        )

        if n_analysis_years < MIN_COMMON_YEARS:
            print(
                f"    common period < {MIN_COMMON_YEARS} years; group excluded",
                flush=True,
            )
            continue

        group_thresholds = None
        if CLIMATOLOGY_MODE == "GROUP":
            group_thresholds = {}
            for doy in mjjas_doys:
                distance = abs(group_daily["DOY"] - doy)
                in_window = np.minimum(distance, 365 - distance) <= half_window
                sample = group_daily.loc[in_window, "TA"].dropna()
                group_thresholds[doy] = sample.quantile(TEMPERATURE_PERCENTILE)
                climatology_rows.append({
                    "GROUP_ID": group_id,
                    "DOY": doy,
                    "ANALYSIS_START": common_start,
                    "ANALYSIS_END": common_end,
                    "N_ANALYSIS_YEARS": n_analysis_years,
                    "N_SAMPLES": len(sample),
                    "TA_CLIMATOLOGY": sample.mean(),
                    "TA_THRESHOLD": group_thresholds[doy],
                })
        elif CLIMATOLOGY_MODE != "SITE":
            raise ValueError(
                f"Unknown HEATWAVE_CLIMATOLOGY_MODE={CLIMATOLOGY_MODE!r}; "
                "use SITE or GROUP"
            )

        for site_id, site_data in group_daily.groupby("SITE_ID"):
            site_data = site_data.sort_values("DATE").copy()
            igbp = site_data["IGBP"].iloc[0]

            thresholds = group_thresholds
            if CLIMATOLOGY_MODE == "SITE":
                # Each site uses only its own years as the climatology sample.
                thresholds = {}
                for doy in mjjas_doys:
                    distance = abs(site_data["DOY"] - doy)
                    in_window = np.minimum(distance, 365 - distance) <= half_window
                    sample = site_data.loc[in_window, "TA"].dropna()
                    thresholds[doy] = sample.quantile(TEMPERATURE_PERCENTILE)
                    climatology_rows.append({
                        "GROUP_ID": group_id,
                        "SITE_ID": site_id,
                        "IGBP": igbp,
                        "DOY": doy,
                        "ANALYSIS_START": common_start,
                        "ANALYSIS_END": common_end,
                        "N_ANALYSIS_YEARS": n_analysis_years,
                        "N_SAMPLES": len(sample),
                        "TA_CLIMATOLOGY": sample.mean(),
                        "TA_THRESHOLD": thresholds[doy],
                    })

            # Only MJJAS days are retained for event detection and annual statistics.
            site_data = site_data[site_data["DATE"].dt.month.isin(MONTHS)].copy()
            site_data["TA_THRESHOLD"] = site_data["DOY"].map(thresholds)
            site_data["HOT_DAY"] = site_data["TA"] > site_data["TA_THRESHOLD"]

            # A new run starts when hot/non-hot status changes or a calendar day is missing.
            new_run = (
                site_data["HOT_DAY"].ne(site_data["HOT_DAY"].shift())
                | site_data["DATE"].diff().dt.days.ne(1)
            )
            site_data["RUN_ID"] = new_run.cumsum()
            run_lengths = site_data.groupby("RUN_ID")["HOT_DAY"].transform("sum")
            site_data["HEATWAVE_DAY"] = (
                site_data["HOT_DAY"] & (run_lengths >= MIN_HEATWAVE_DAYS)
            )

            heatwave_runs = site_data[site_data["HEATWAVE_DAY"]].groupby("RUN_ID")
            event_start_years = []
            for event_number, (_, event) in enumerate(heatwave_runs, start=1):
                event_start_years.append(event["DATE"].min().year)
                event_rows.append({
                    "GROUP_ID": group_id,
                    "SITE_ID": site_id,
                    "IGBP": igbp,
                    "ANALYSIS_START": common_start,
                    "ANALYSIS_END": common_end,
                    "N_ANALYSIS_YEARS": n_analysis_years,
                    "EVENT_ID": f"G{group_id}_{site_id}_HW{event_number:03d}",
                    "START_DATE": event["DATE"].min(),
                    "END_DATE": event["DATE"].max(),
                    "DURATION_DAYS": len(event),
                    "MEAN_TA": event["TA"].mean(),
                    "MEAN_THRESHOLD": event["TA_THRESHOLD"].mean(),
                    "MAX_TA": event["TA"].max(),
                })

            site_data["YEAR"] = site_data["DATE"].dt.year
            annual = site_data.groupby("YEAR").agg(
                HW_DAYS=("HEATWAVE_DAY", "sum"),
                VALID_TA_DAYS=("TA", "count"),
            ).reset_index()

            frequency = pd.Series(event_start_years, dtype=int).value_counts()
            annual["HW_FREQUENCY"] = annual["YEAR"].map(frequency).fillna(0).astype(int)
            annual["GROUP_ID"] = group_id
            annual["SITE_ID"] = site_id
            annual["IGBP"] = igbp
            annual["ANALYSIS_START"] = common_start
            annual["ANALYSIS_END"] = common_end
            annual["N_ANALYSIS_YEARS"] = n_analysis_years
            annual_rows.extend(annual.to_dict("records"))

        group_event_count = sum(row["GROUP_ID"] == group_id for row in event_rows)
        print(f"    completed: {group_event_count} heatwave events", flush=True)

    climatology = pd.DataFrame(climatology_rows)
    events = pd.DataFrame(event_rows)
    annual = pd.DataFrame(annual_rows)
    analysis_periods = pd.DataFrame(analysis_periods.values())
    analysis_sites = pd.DataFrame(analysis_site_rows)

    # Figure metadata must reflect the selected analysis subset, not excluded
    # short-record sites that remain in the original geographic group table.
    selected_site_ids = set(
        analysis_sites.loc[analysis_sites["SELECTED"], "SITE_ID"]
    )
    selected_elevation = group_elevation[
        group_elevation["SITE_ID"].isin(selected_site_ids)
    ].copy()
    selected_elevation.to_csv(OUT_DIR / "group_site_elevation.csv", index=False)
    elevation_min = selected_elevation.groupby("GROUP_ID")["LOCATION_ELEV"].min().to_dict()
    elevation_max = selected_elevation.groupby("GROUP_ID")["LOCATION_ELEV"].max().to_dict()

    analysis_periods.to_csv(OUT_DIR / "group_analysis_periods.csv", index=False)
    analysis_sites.to_csv(OUT_DIR / "group_analysis_sites.csv", index=False)
    climatology.to_csv(OUT_DIR / "group_daily_temperature_climatology.csv", index=False)
    events.to_csv(OUT_DIR / "site_heatwave_events.csv", index=False)
    annual.to_csv(OUT_DIR / "site_annual_heatwave_metrics.csv", index=False)
    print(
        f"[3/6] Saved climatology, {len(events)} events, and annual site metrics",
        flush=True,
    )

    # Summarize annual heatwave metrics for each vegetation type in each group.
    igbp_summary = annual.groupby(["GROUP_ID", "IGBP"]).agg(
        N_SITES=("SITE_ID", "nunique"),
        N_SITE_YEARS=("YEAR", "size"),
        MEAN_HW_DAYS=("HW_DAYS", "mean"),
        MEDIAN_HW_DAYS=("HW_DAYS", "median"),
        MEAN_HW_FREQUENCY=("HW_FREQUENCY", "mean"),
        MEDIAN_HW_FREQUENCY=("HW_FREQUENCY", "median"),
    ).reset_index()
    igbp_summary = igbp_summary.merge(analysis_periods, on="GROUP_ID", how="left")
    igbp_summary.to_csv(OUT_DIR / "group_igbp_heatwave_summary.csv", index=False)

    # Kruskal-Wallis compares annual site-level values among IGBP types.
    test_rows = []
    for group_id, group_data in annual.groupby("GROUP_ID"):
        for metric in ["HW_DAYS", "HW_FREQUENCY"]:
            samples = [
                values[metric].dropna().to_numpy()
                for _, values in group_data.groupby("IGBP")
            ]
            samples = [sample for sample in samples if len(sample) > 0]
            try:
                statistic, p_value = kruskal(*samples)
            except ValueError:
                statistic, p_value = np.nan, np.nan

            test_rows.append({
                "GROUP_ID": group_id,
                "METRIC": metric,
                "N_IGBP": group_data["IGBP"].nunique(),
                "TEST": "Kruskal-Wallis",
                "STATISTIC": statistic,
                "P_VALUE": p_value,
            })

    tests = pd.DataFrame(test_rows)
    tests["P_FDR"] = np.nan
    valid_p = tests["P_VALUE"].notna()
    if valid_p.any():
        tests.loc[valid_p, "P_FDR"] = false_discovery_control(
            tests.loc[valid_p, "P_VALUE"].to_numpy(), method="bh"
        )
    tests["SIGNIFICANT_FDR"] = tests["P_FDR"] < SIGNIFICANCE_LEVEL
    tests = tests.merge(analysis_periods, on="GROUP_ID", how="left")
    tests.to_csv(OUT_DIR / "group_igbp_heatwave_tests.csv", index=False)
    print("[4/6] Saved IGBP summaries and significance tests", flush=True)

    # =============================================================================
    # Figures
    # =============================================================================
    # Only groups with a non-empty common period have heatwave results to plot.
    group_ids = sorted(annual["GROUP_ID"].unique())
    igbp_types = sorted(groups["IGBP"].unique())
    missing_colors = sorted(set(igbp_types) - set(IGBP_COLORS))
    if missing_colors:
        raise ValueError(
            "Missing fixed IGBP colours for: " + ", ".join(missing_colors)
        )
    igbp_colors = {igbp: IGBP_COLORS[igbp] for igbp in igbp_types}

    # 1. Climatology and threshold, arranged by group
    print(f"[5/6] Plotting {CLIMATOLOGY_MODE.lower()} climatology and thresholds", flush=True)
    n_group_rows = int(np.ceil(len(group_ids) / 3))
    fig, axes = plt.subplots(
        n_group_rows, 3, figsize=(15, 3.5 * n_group_rows), sharex=True, squeeze=False
    )
    for ax, group_id in zip(axes.flat, group_ids):
        data = climatology[climatology["GROUP_ID"] == group_id]
        n_years = analysis_periods.loc[
            analysis_periods["GROUP_ID"] == group_id, "N_ANALYSIS_YEARS"
        ].iloc[0]
        if CLIMATOLOGY_MODE == "GROUP":
            ax.plot(data["DOY"], data["TA_CLIMATOLOGY"], color="black", label="Climatology")
            ax.plot(data["DOY"], data["TA_THRESHOLD"], color="red", label="90th threshold")
        else:
            for site_id, site_data in data.groupby("SITE_ID"):
                igbp = site_data["IGBP"].iloc[0]
                color = igbp_colors[igbp]
                ax.plot(
                    site_data["DOY"], site_data["TA_CLIMATOLOGY"],
                    color=color, linestyle="--", linewidth=0.8, alpha=0.7,
                )
                ax.plot(
                    site_data["DOY"], site_data["TA_THRESHOLD"],
                    color=color, linewidth=1.2, label=f"{site_id} ({igbp})",
                )
        ax.set_title(
            f"Group {group_id} ({n_years} years; "
            f"elev.={elevation_min[group_id]:.0f}-{elevation_max[group_id]:.0f} m)"
        )
        ax.set_ylabel("Temperature (°C)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=5, frameon=False)

    for ax in axes[-1]:
        ax.set_xticks([121, 152, 182, 213, 244], ["May", "Jun", "Jul", "Aug", "Sep"])
    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    fig.suptitle(
        f"MJJAS {CLIMATOLOGY_MODE.lower()} temperature climatology and "
        "heatwave threshold"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "group_climatology_threshold.png", dpi=250)
    plt.close(fig)

    # 2. Heatwave timeline: one figure per group
    print("[5/6] Plotting heatwave timelines", flush=True)
    if not events.empty:
        for group_number, group_id in enumerate(group_ids, start=1):
            print(f"  Timeline group {group_id} ({group_number}/{len(group_ids)})", flush=True)
            n_years = analysis_periods.loc[
                analysis_periods["GROUP_ID"] == group_id, "N_ANALYSIS_YEARS"
            ].iloc[0]
            group_events = events[events["GROUP_ID"] == group_id]
            group_sites = groups[
                groups["GROUP_ID"].eq(group_id)
                & groups["SITE_ID"].isin(selected_site_ids)
            ].sort_values(["IGBP", "SITE_ID"])
            site_order = group_sites["SITE_ID"].tolist()
            site_labels = [
                f"{row.SITE_ID} ({row.IGBP})" for row in group_sites.itertuples(index=False)
            ]

            fig, ax = plt.subplots(figsize=(14, max(3, len(site_order) * 0.55)))
            for y, site_id in enumerate(site_order):
                site_events = group_events[group_events["SITE_ID"] == site_id]
                igbp = group_sites.loc[group_sites["SITE_ID"] == site_id, "IGBP"].iloc[0]
                for event in site_events.itertuples(index=False):
                    start = mdates.date2num(event.START_DATE)
                    width = (event.END_DATE - event.START_DATE).days + 1
                    ax.barh(y, width, left=start, height=0.55, color=igbp_colors[igbp])

            ax.set_yticks(range(len(site_order)), site_labels)
            ax.xaxis_date()
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
            ax.set_xlabel("Year")
            ax.set_title(
                f"Group {group_id}: MJJAS heatwave-event timeline\n"
                f"{n_years} years; elev.={elevation_min[group_id]:.0f}-"
                f"{elevation_max[group_id]:.0f} m"
            )
            ax.grid(axis="x", alpha=0.2)
            legend_types = group_sites["IGBP"].unique()
            ax.legend(
                handles=[Patch(color=igbp_colors[x], label=x) for x in legend_types],
                title="IGBP",
                loc="upper left",
            )
            fig.tight_layout()
            fig.savefig(FIG_DIR / f"group_{group_id}_heatwave_timeline.png", dpi=250)
            plt.close(fig)

    # 3. Site x year heatmap of annual heatwave days
    print("[5/6] Plotting site-by-year heatmaps", flush=True)
    for group_number, group_id in enumerate(group_ids, start=1):
        print(f"  Heatmap group {group_id} ({group_number}/{len(group_ids)})", flush=True)
        n_years = analysis_periods.loc[
            analysis_periods["GROUP_ID"] == group_id, "N_ANALYSIS_YEARS"
        ].iloc[0]
        data = annual[annual["GROUP_ID"] == group_id]
        heatmap = data.pivot(index="SITE_ID", columns="YEAR", values="HW_DAYS")
        site_igbp = data.drop_duplicates("SITE_ID").set_index("SITE_ID")["IGBP"]
        labels = [f"{site} ({site_igbp[site]})" for site in heatmap.index]

        fig, ax = plt.subplots(figsize=(14, max(3, len(heatmap) * 0.55)))
        image = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", vmin=0)
        ax.set_yticks(range(len(heatmap.index)), labels)
        ax.set_xticks(range(len(heatmap.columns)), heatmap.columns, rotation=90)
        ax.set_title(
            f"Group {group_id}: annual MJJAS heatwave days\n"
            f"{n_years} years; elev.={elevation_min[group_id]:.0f}-"
            f"{elevation_max[group_id]:.0f} m"
        )
        ax.set_xlabel("Year")
        fig.colorbar(image, ax=ax, label="Heatwave days")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"group_{group_id}_site_year_hw_days.png", dpi=250)
        plt.close(fig)

    # 4. IGBP comparison of annual HW days and event frequency
    print("[5/6] Plotting IGBP comparisons", flush=True)
    for metric, ylabel, filename in [
        ("HW_DAYS", "Annual MJJAS heatwave days", "group_igbp_hw_days.png"),
        ("HW_FREQUENCY", "Annual MJJAS heatwave frequency", "group_igbp_hw_frequency.png"),
    ]:
        fig, axes = plt.subplots(
            n_group_rows, 3, figsize=(15, 3.75 * n_group_rows), squeeze=False
        )
        for ax, group_id in zip(axes.flat, group_ids):
            data = annual[annual["GROUP_ID"] == group_id]
            n_years = analysis_periods.loc[
                analysis_periods["GROUP_ID"] == group_id, "N_ANALYSIS_YEARS"
            ].iloc[0]
            types = sorted(data["IGBP"].unique())
            samples = [data.loc[data["IGBP"] == x, metric].dropna() for x in types]
            site_counts = {
                igbp: data.loc[data["IGBP"] == igbp, "SITE_ID"].nunique()
                for igbp in types
            }
            type_labels = [
                f"{igbp}\n(n={site_counts[igbp]} "
                f"{'site' if site_counts[igbp] == 1 else 'sites'})"
                for igbp in types
            ]
            boxes = ax.boxplot(
                samples, patch_artist=True, tick_labels=type_labels
            )
            for box, igbp in zip(boxes["boxes"], types):
                box.set_facecolor(igbp_colors[igbp])
                box.set_alpha(0.6)
            for position, (igbp, values) in enumerate(zip(types, samples), start=1):
                jitter = np.linspace(-0.08, 0.08, len(values))
                ax.scatter(
                    position + jitter,
                    values,
                    s=10,
                    color=igbp_colors[igbp],
                    alpha=0.5,
                )

            test = tests[(tests["GROUP_ID"] == group_id) & (tests["METRIC"] == metric)]
            p_fdr = test["P_FDR"].iloc[0]
            p_text = "NA" if pd.isna(p_fdr) else f"{p_fdr:.3g}"
            ax.set_title(
                f"Group {group_id}: {n_years} years; "
                f"elev.={elevation_min[group_id]:.0f}-"
                f"{elevation_max[group_id]:.0f} m\n"
                f"FDR p={p_text}"
            )
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.2)

        for ax in axes.flat[len(group_ids):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / filename, dpi=250)
        plt.close(fig)
        print(f"  Saved {filename}", flush=True)

    # 5. One annual-distribution boxplot per site, grouped and colored by IGBP
    print("[5/6] Plotting site-level boxplots", flush=True)
    for metric, ylabel, filename in [
        (
            "HW_DAYS",
            "Annual MJJAS heatwave days",
            "group_site_boxplot_hw_days.png",
        ),
        (
            "HW_FREQUENCY",
            "Annual MJJAS heatwave frequency",
            "group_site_boxplot_hw_frequency.png",
        ),
    ]:
        fig, axes = plt.subplots(
            n_group_rows, 3, figsize=(15, 3.75 * n_group_rows), squeeze=False
        )
        for ax, group_id in zip(axes.flat, group_ids):
            data = annual[annual["GROUP_ID"] == group_id]
            n_years = analysis_periods.loc[
                analysis_periods["GROUP_ID"] == group_id, "N_ANALYSIS_YEARS"
            ].iloc[0]
            site_info = (
                data[["IGBP", "SITE_ID"]]
                .drop_duplicates()
                .sort_values(["IGBP", "SITE_ID"])
                .reset_index(drop=True)
            )
            positions = np.arange(1, len(site_info) + 1)
            samples = [
                data.loc[data["SITE_ID"] == site_id, metric].dropna()
                for site_id in site_info["SITE_ID"]
            ]
            boxes = ax.boxplot(
                samples,
                positions=positions,
                patch_artist=True,
                tick_labels=site_info["SITE_ID"],
            )
            for box, igbp in zip(boxes["boxes"], site_info["IGBP"]):
                box.set_facecolor(igbp_colors[igbp])
                box.set_alpha(0.65)
            for position, igbp, values in zip(
                positions, site_info["IGBP"], samples
            ):
                jitter = np.linspace(-0.08, 0.08, len(values))
                ax.scatter(
                    position + jitter,
                    values,
                    s=10,
                    color=igbp_colors[igbp],
                    alpha=0.5,
                )
            ax.tick_params(axis="x", labelrotation=45)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")

            # Mark boundaries between adjacent IGBP blocks.
            type_change = site_info["IGBP"].ne(site_info["IGBP"].shift())
            for boundary in np.flatnonzero(type_change.to_numpy())[1:]:
                ax.axvline(boundary + 0.5, color="gray", linewidth=0.7, alpha=0.5)

            group_types = site_info["IGBP"].drop_duplicates().tolist()
            ax.legend(
                handles=[
                    Patch(color=igbp_colors[x], label=x) for x in group_types
                ],
                title="IGBP",
                fontsize=7,
                title_fontsize=8,
                frameon=False,
            )
            ax.set_title(
                f"Group {group_id}: {n_years} years; "
                f"elev.={elevation_min[group_id]:.0f}-"
                f"{elevation_max[group_id]:.0f} m"
            )
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.2)

        for ax in axes.flat[len(group_ids):]:
            ax.set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG_DIR / filename, dpi=250)
        plt.close(fig)
        print(f"  Saved {filename}", flush=True)

    print(f"[6/6] Complete. Results saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
