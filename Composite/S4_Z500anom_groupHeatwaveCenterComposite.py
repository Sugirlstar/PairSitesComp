"""Z500-anomaly maps centred on the hottest day of each group heatwave.

For every group-union heatwave, Day 0 is the day between START_DATE and
END_DATE with the highest mean TA across the selected sites in that group.
Z500 anomaly is composited for both the original selected lags and a new
daily Day -3 through Day +2 sequence.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import xarray as xr

import S1_DD_heatwaveComposite as base


ROOT = Path("/home/hu1029/FluxNet_LAHW")
Z500_FILE = Path(
    "/scratch/bell/hu1029/Data/processed/"
    "ERA5_Z500anomaly_subtractseasonal_daily_NorthAmericaWide_1979_2025_1dg.nc"
)
Z500_RAW_FILE = Path(
    "/scratch/bell/hu1029/Data/processed/"
    "ERA5_Z500_daily_NorthAmericaWide_1979_2021_1dg.nc"
)
EVENT_FILE = ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
SITE_COORD_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_site_elevation.csv"
OUT_DIR = ROOT / "Composite/results/Z500_anomaly/group_event_centers"

ORIGINAL_LAGS = [-7, -5, -3, 0, 3]
DAILY_LAGS = [-3, -2, -1, 0, 1, 2]
LAGS = sorted(set(ORIGINAL_LAGS + DAILY_LAGS))
LOCAL_LON_HALF_WIDTH = 20
LOCAL_LAT_HALF_WIDTH = 12
CONUS_EXTENT = (-125, -66, 24, 50)
ANOMALY_LIMIT = 80.0
GRAVITY = 9.80665


def selected_sites_with_coordinates():
    selected = pd.read_csv(SITE_FILE)
    selected = selected[selected["SELECTED"].eq(True)][["GROUP_ID", "SITE_ID", "IGBP"]]
    coords = pd.read_csv(SITE_COORD_FILE)[
        ["GROUP_ID", "SITE_ID", "LOCATION_LAT", "LOCATION_LONG"]
    ].drop_duplicates()
    sites = selected.merge(coords, on=["GROUP_ID", "SITE_ID"], how="left", validate="one_to_one")
    if sites[["LOCATION_LAT", "LOCATION_LONG"]].isna().any().any():
        missing = sites.loc[
            sites[["LOCATION_LAT", "LOCATION_LONG"]].isna().any(axis=1), "SITE_ID"
        ].tolist()
        raise ValueError(f"Missing coordinates for selected sites: {missing}")
    return sites.sort_values(["GROUP_ID", "SITE_ID"]).reset_index(drop=True)


def determine_event_centers(events, sites):
    """Find the hottest group-mean TA day within each event interval."""
    daily = pd.read_parquet(base.DATA_FILE, columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA"])
    daily = daily.merge(
        sites[["GROUP_ID", "SITE_ID"]], on=["GROUP_ID", "SITE_ID"],
        how="inner", validate="many_to_one",
    )
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    ).dt.normalize()
    group_daily = daily.groupby(["GROUP_ID", "DATE"], as_index=False).agg(
        GROUP_MEAN_TA=("TA", "mean"), N_TA_SITES=("TA", "count")
    )

    rows = []
    for event in events.itertuples(index=False):
        candidates = group_daily[
            group_daily["GROUP_ID"].eq(event.GROUP_ID)
            & group_daily["DATE"].between(event.START_DATE, event.END_DATE)
        ].dropna(subset=["GROUP_MEAN_TA"])
        if candidates.empty:
            rows.append({
                **event._asdict(), "CENTER_DATE": pd.NaT,
                "CENTER_GROUP_MEAN_TA": np.nan, "CENTER_N_TA_SITES": 0,
                "CENTER_STATUS": "EXCLUDED_NO_GROUP_TA",
            })
            continue
        # idxmax returns the first occurrence, so ties use the earliest day.
        center = candidates.loc[candidates["GROUP_MEAN_TA"].idxmax()]
        rows.append({
            **event._asdict(), "CENTER_DATE": center["DATE"],
            "CENTER_GROUP_MEAN_TA": center["GROUP_MEAN_TA"],
            "CENTER_N_TA_SITES": int(center["N_TA_SITES"]),
            "CENTER_STATUS": "KEEP",
        })
    return pd.DataFrame(rows)


def load_z500_and_composite(centers, group_ids):
    """Composite anomaly and raw Z500 using identical available events."""
    requests = []
    for event in centers[centers["CENTER_STATUS"].eq("KEEP")].itertuples(index=False):
        for lag in LAGS:
            requests.append({
                "GROUP_ID": event.GROUP_ID,
                "GROUP_EVENT_ID": event.GROUP_EVENT_ID,
                "LAG": lag,
                "TARGET_DATE": event.CENTER_DATE + pd.Timedelta(days=lag),
            })
    requests = pd.DataFrame(requests)

    with xr.open_dataset(Z500_FILE) as anom_ds, xr.open_dataset(Z500_RAW_FILE) as raw_ds:
        anom = anom_ds["z"].squeeze(drop=True)
        raw = raw_ds["z"].squeeze(drop=True) / GRAVITY

        anom_dates = pd.DatetimeIndex(anom_ds["time"].values).normalize()
        raw_dates = pd.DatetimeIndex(raw_ds["time"].values).normalize()
        anom_lookup = {date: i for i, date in enumerate(anom_dates)}
        raw_lookup = {date: i for i, date in enumerate(raw_dates)}
        requests["ANOM_TIME_INDEX"] = requests["TARGET_DATE"].map(anom_lookup)
        requests["RAW_TIME_INDEX"] = requests["TARGET_DATE"].map(raw_lookup)
        requests["ANOM_AVAILABLE"] = requests["ANOM_TIME_INDEX"].notna()
        requests["RAW_Z500_AVAILABLE"] = requests["RAW_TIME_INDEX"].notna()
        requests["AVAILABLE"] = requests["ANOM_AVAILABLE"] & requests["RAW_Z500_AVAILABLE"]

        anom_indices = sorted(requests.loc[requests["AVAILABLE"], "ANOM_TIME_INDEX"].astype(int).unique())
        raw_indices = sorted(requests.loc[requests["AVAILABLE"], "RAW_TIME_INDEX"].astype(int).unique())
        anom_subset = anom.isel(time=anom_indices).load()
        raw_subset = raw.isel(time=raw_indices).load()
        anom_loaded = {source: loaded for loaded, source in enumerate(anom_indices)}
        raw_loaded = {source: loaded for loaded, source in enumerate(raw_indices)}
        requests["ANOM_LOADED_INDEX"] = requests["ANOM_TIME_INDEX"].map(anom_loaded)
        requests["RAW_LOADED_INDEX"] = requests["RAW_TIME_INDEX"].map(raw_loaded)

        lat_name = "lat" if "lat" in anom_subset.dims else "latitude"
        lon_name = "lon" if "lon" in anom_subset.dims else "longitude"
        lat = anom_subset[lat_name].values
        lon = anom_subset[lon_name].values.astype(float)
        lon = np.where(lon > 180, lon - 360, lon)
        if not np.array_equal(anom_subset[lat_name], raw_subset[lat_name]):
            raise ValueError("Raw and anomaly Z500 latitude grids differ")
        if not np.array_equal(anom_subset[lon_name], raw_subset[lon_name]):
            raise ValueError("Raw and anomaly Z500 longitude grids differ")

        shape = (len(group_ids), len(LAGS), len(lat), len(lon))
        anomaly_fields = np.full(shape, np.nan, dtype=np.float32)
        raw_fields = np.full(shape, np.nan, dtype=np.float32)
        counts = np.zeros((len(group_ids), len(LAGS)), dtype=np.int32)
        for gi, group_id in enumerate(group_ids):
            for li, lag in enumerate(LAGS):
                rows = requests[
                    requests["GROUP_ID"].eq(group_id)
                    & requests["LAG"].eq(lag)
                    & requests["AVAILABLE"]
                ]
                anom_loaded_indices = rows["ANOM_LOADED_INDEX"].astype(int).to_numpy()
                raw_loaded_indices = rows["RAW_LOADED_INDEX"].astype(int).to_numpy()
                if anom_loaded_indices.size:
                    anomaly_fields[gi, li] = anom_subset.isel(
                        time=anom_loaded_indices
                    ).mean("time", skipna=True).values
                    raw_fields[gi, li] = raw_subset.isel(
                        time=raw_loaded_indices
                    ).mean("time", skipna=True).values
                    counts[gi, li] = anom_loaded_indices.size

    composite = xr.Dataset(
        data_vars={
            "z500_anomaly": (("group", "lag", "lat", "lon"), anomaly_fields),
            "z500": (("group", "lag", "lat", "lon"), raw_fields),
            "n_events": (("group", "lag"), counts),
        },
        coords={"group": group_ids, "lag": LAGS, "lat": lat, "lon": lon},
        attrs={
            "description": "Z500 anomaly composite about hottest group-mean-TA day of group-public heatwaves",
            "z500_units": "m",
            "day0_definition": "Highest selected-site group-mean TA during each group event",
            "composite_weighting": "Equal weight per group event",
            "sample_rule": "Only dates available in both anomaly (1979-2025) and raw Z500 (1979-2021)",
        },
    )
    return composite, requests


def add_map_features(ax):
    ax.add_feature(cfeature.LAND, facecolor="#F4F1EA", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#EAF2F8", zorder=0)
    ax.coastlines(resolution="110m", linewidth=0.35, color="#333333")
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor="#444444")
    ax.add_feature(cfeature.STATES, linewidth=0.18, edgecolor="#777777")


def mark_sites(ax, group_sites):
    transform = ccrs.PlateCarree()
    for number, site in enumerate(group_sites.itertuples(index=False)):
        color = base.IGBP_COLORS.get(site.IGBP, "#555555")
        ax.scatter(
            site.LOCATION_LONG, site.LOCATION_LAT, s=14, marker="o",
            facecolor=color, edgecolor="black", linewidth=0.35,
            transform=transform, zorder=5,
        )
        # Alternate the vertical displacement to reduce label collisions.
        y_offset = 3 if number % 2 == 0 else -5
        ax.annotate(
            f"{site.SITE_ID} ({site.IGBP})",
            xy=(site.LOCATION_LONG, site.LOCATION_LAT), xytext=(3, y_offset),
            textcoords="offset points", fontsize=3.5, color="#111111",
            transform=transform, zorder=6,
            path_effects=[],
        )


def mark_group_center(ax, group_sites):
    """Mark the mean selected-site coordinate without individual site labels."""
    ax.scatter(
        group_sites["LOCATION_LONG"].mean(),
        group_sites["LOCATION_LAT"].mean(),
        s=72, marker="*", facecolor="#FFD700", edgecolor="black",
        linewidth=0.7, transform=ccrs.PlateCarree(), zorder=7,
    )


def plot_map_matrix(composite, sites, local, plot_lags, lag_filename,
                    output_group_id=None):
    group_ids = composite["group"].values.tolist()
    # Fixed common anomaly scale makes groups and lags directly comparable.
    levels = np.arange(-ANOMALY_LIMIT, ANOMALY_LIMIT + 10, 10)
    raw_values = composite["z500"].values
    raw_min = np.floor(np.nanpercentile(raw_values, 1) / 60) * 60
    raw_max = np.ceil(np.nanpercentile(raw_values, 99) / 60) * 60
    raw_levels = np.arange(raw_min, raw_max + 60, 60)

    figure_height = 4.2 if output_group_id is not None else 2.45 * len(group_ids)
    fig, axes = plt.subplots(
        len(group_ids), len(plot_lags),
        figsize=(3.1 * len(plot_lags), figure_height),
        subplot_kw={"projection": ccrs.PlateCarree()}, squeeze=False,
    )
    contour = None
    for row, group_id in enumerate(group_ids):
        group_sites = sites[sites["GROUP_ID"].eq(group_id)]
        center_lon = group_sites["LOCATION_LONG"].mean()
        center_lat = group_sites["LOCATION_LAT"].mean()
        extent = (
            center_lon - LOCAL_LON_HALF_WIDTH,
            center_lon + LOCAL_LON_HALF_WIDTH,
            center_lat - LOCAL_LAT_HALF_WIDTH,
            center_lat + LOCAL_LAT_HALF_WIDTH,
        ) if local else CONUS_EXTENT

        for col, lag in enumerate(plot_lags):
            ax = axes[row, col]
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            add_map_features(ax)
            field = composite["z500_anomaly"].sel(group=group_id, lag=lag)
            contour = ax.contourf(
                composite["lon"], composite["lat"], field,
                levels=levels, cmap="RdBu_r", extend="both",
                transform=ccrs.PlateCarree(), zorder=1,
            )
            z500_lines = ax.contour(
                composite["lon"], composite["lat"],
                composite["z500"].sel(group=group_id, lag=lag),
                levels=raw_levels, colors="#222222", linewidths=0.32,
                transform=ccrs.PlateCarree(), zorder=2,
            )
            ax.clabel(z500_lines, inline=True, fontsize=2.7, fmt="%.0f")
            if output_group_id is None:
                mark_sites(ax, group_sites)
            else:
                mark_group_center(ax, group_sites)
            n_events = int(composite["n_events"].sel(group=group_id, lag=lag))
            ax.set_title(f"Day {lag:+d}  (n={n_events})", fontsize=7, pad=2)
            if col == 0:
                ax.text(
                    -0.06, 0.5, f"Group {group_id}", transform=ax.transAxes,
                    rotation=90, va="center", ha="right", fontsize=8,
                    fontweight="bold",
                )

    title = (
        "Z500 anomaly around hottest day of group heatwaves — group-centered domains"
        if local else
        "Z500 anomaly around hottest day of group heatwaves — CONUS domain"
    )
    if output_group_id is not None:
        title += f" — Group {output_group_id}"
    if output_group_id is not None:
        fig.suptitle(title, fontsize=13, y=0.97)
        fig.subplots_adjust(
            left=0.055, right=0.985, top=0.84, bottom=0.22,
            hspace=0.27, wspace=0.06,
        )
        cax = fig.add_axes([0.24, 0.10, 0.52, 0.022])
    else:
        fig.suptitle(title, fontsize=13, y=0.995)
        fig.subplots_adjust(
            left=0.055, right=0.985, top=0.978, bottom=0.035,
            hspace=0.27, wspace=0.06,
        )
        cax = fig.add_axes([0.24, 0.012, 0.52, 0.009])
    fig.colorbar(contour, cax=cax, orientation="horizontal", label="Z500 anomaly (m)")

    kind = "group_centered" if local else "CONUS"
    group_tag = f"_Group{output_group_id}" if output_group_id is not None else ""
    stem = OUT_DIR / (
        f"Z500anom_groupHW_center_composite{group_tag}_{kind}_{lag_filename}"
    )
    fig.savefig(stem.with_suffix(".png"), dpi=220, facecolor="white")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not Z500_FILE.exists():
        raise FileNotFoundError(f"Run the widened Z500-anomaly crop first: {Z500_FILE}")
    if not Z500_RAW_FILE.exists():
        raise FileNotFoundError(f"Run the widened raw-Z500 crop first: {Z500_RAW_FILE}")

    sites = selected_sites_with_coordinates()
    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    centers = determine_event_centers(events, sites)
    centers.to_csv(OUT_DIR / "group_heatwave_event_center_dates.csv", index=False)

    group_ids = sorted(sites["GROUP_ID"].unique())
    composite, requests = load_z500_and_composite(centers, group_ids)
    requests.to_csv(OUT_DIR / "Z500anom_event_lag_date_selection.csv", index=False)
    composite.to_netcdf(OUT_DIR / "Z500anom_groupHW_center_composite.nc")
    sites.to_csv(OUT_DIR / "selected_group_sites_and_coordinates.csv", index=False)

    for plot_lags, lag_filename in [
        (ORIGINAL_LAGS, "day-7_-5_-3_0_+3"),
        (DAILY_LAGS, "daily_day-3_to_+2"),
    ]:
        plot_map_matrix(
            composite, sites, local=True,
            plot_lags=plot_lags, lag_filename=lag_filename,
        )
        plot_map_matrix(
            composite, sites, local=False,
            plot_lags=plot_lags, lag_filename=lag_filename,
        )
    print(
        f"Saved four map matrices for {len(group_ids)} groups; "
        f"event centers kept: {centers['CENTER_STATUS'].eq('KEEP').sum()}/{len(centers)}; "
        f"output: {OUT_DIR}", flush=True,
    )


if __name__ == "__main__":
    main()
