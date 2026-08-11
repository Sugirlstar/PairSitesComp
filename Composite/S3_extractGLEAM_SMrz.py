"""Extract nearest-grid GLEAM SMrz daily series for selected group sites."""

from pathlib import Path
from time import perf_counter

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path("/home/hu1029/FluxNet_LAHW")
INPUT_FILE = Path(
    "/scratch/bell/hu1029/Data/processed/GLEAM/"
    "GLEAM_v4.2a_SMrz_NorthAmerica_2001_2024_daily.nc"
)
OUTPUT_FILE = Path(
    "/scratch/bell/hu1029/FluxNet_LAHW/"
    "GLEAM_SMrz_selectedSites_2001_2024_daily.parquet"
)
GROUP_FILE = ROOT / "Statistics/results/site_pair_groups_north_america.csv"
ANALYSIS_SITE_FILE = (
    ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "results/GLEAM_SMrz"
EXPECTED_DAYS = 8766
MAX_GRID_DISTANCE_KM = 10.0
READ_BLOCK_DAYS = 64


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in kilometers."""
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing GLEAM input: {INPUT_FILE}")

    groups = pd.read_csv(GROUP_FILE)
    analysis_sites = pd.read_csv(ANALYSIS_SITE_FILE)
    analysis_sites = analysis_sites[analysis_sites["SELECTED"].eq(True)][
        ["GROUP_ID", "SITE_ID", "IGBP", "ANALYSIS_START", "ANALYSIS_END"]
    ]
    sites = analysis_sites.merge(
        groups[["GROUP_ID", "SITE_ID", "LOCATION_LAT", "LOCATION_LONG"]],
        on=["GROUP_ID", "SITE_ID"], how="left", validate="one_to_one",
    ).sort_values(["GROUP_ID", "SITE_ID"]).reset_index(drop=True)
    if sites[["LOCATION_LAT", "LOCATION_LONG"]].isna().any().any():
        raise ValueError("Missing coordinates for one or more selected sites")

    print(
        f"Extracting {len(sites)} sites from {INPUT_FILE.name}; "
        f"sequential read block={READ_BLOCK_DAYS} days",
        flush=True,
    )
    with xr.open_dataset(INPUT_FILE) as dataset:
        if "SMrz" not in dataset:
            raise KeyError(f"SMrz not found; variables are {list(dataset.data_vars)}")
        if dataset.sizes.get("time") != EXPECTED_DAYS:
            raise ValueError(
                f"Expected {EXPECTED_DAYS} days, found {dataset.sizes.get('time')}"
            )
        dates = dataset["time"].to_numpy()
        latitudes = dataset["lat"].to_numpy()
        longitudes = dataset["lon"].to_numpy()

    # Integer nearest-neighbor indices avoid xarray/netCDF4 vectorized point
    # indexing, which can issue millions of tiny HDF5 hyperslab reads for this
    # file's (1, lat, lon) chunk layout. Instead, scan contiguous time blocks
    # once and select the paired site indices from each in-memory block.
    smrz_values = np.empty((len(dates), len(sites)), dtype=np.float32)
    started = perf_counter()
    with netCDF4.Dataset(INPUT_FILE) as dataset:
        variable = dataset.variables["SMrz"]
        # GLEAM has a static land mask. Choose the nearest valid land cell,
        # not merely the nearest coordinate; otherwise coastal sites can map
        # to a permanently masked water pixel.
        valid_mask = ~np.ma.getmaskarray(variable[0, :, :])
        valid_lat_indices, valid_lon_indices = np.where(valid_mask)
        valid_lats = latitudes[valid_lat_indices]
        valid_lons = longitudes[valid_lon_indices]
        lat_indices = []
        lon_indices = []
        for site in sites.itertuples(index=False):
            distances = haversine_km(
                site.LOCATION_LAT, site.LOCATION_LONG, valid_lats, valid_lons
            )
            nearest = int(np.argmin(distances))
            lat_indices.append(valid_lat_indices[nearest])
            lon_indices.append(valid_lon_indices[nearest])
        lat_indices = np.asarray(lat_indices)
        lon_indices = np.asarray(lon_indices)

        for start in range(0, len(dates), READ_BLOCK_DAYS):
            stop = min(start + READ_BLOCK_DAYS, len(dates))
            spatial_block = variable[start:stop, :, :]
            point_block = spatial_block[:, lat_indices, lon_indices]
            smrz_values[start:stop] = np.ma.filled(point_block, np.nan)
            print(
                f"  read {stop:,}/{len(dates):,} days "
                f"({100 * stop / len(dates):.1f}%; {perf_counter() - started:.1f} s)",
                flush=True,
            )

    mapping = sites.copy()
    mapping["GLEAM_LAT"] = latitudes[lat_indices]
    mapping["GLEAM_LON"] = longitudes[lon_indices]
    mapping["GRID_DISTANCE_KM"] = haversine_km(
        mapping["LOCATION_LAT"].to_numpy(), mapping["LOCATION_LONG"].to_numpy(),
        mapping["GLEAM_LAT"].to_numpy(), mapping["GLEAM_LON"].to_numpy(),
    )
    if mapping["GRID_DISTANCE_KM"].max() > MAX_GRID_DISTANCE_KM:
        raise ValueError(
            f"Maximum site-grid distance {mapping['GRID_DISTANCE_KM'].max():.2f} km "
            f"exceeds {MAX_GRID_DISTANCE_KM} km"
        )
    mapping.to_csv(OUT_DIR / "GLEAM_SMrz_site_grid_mapping.csv", index=False)

    extracted = pd.DataFrame({
        "DATE": np.repeat(dates, len(sites)),
        "SITE_ID": np.tile(sites["SITE_ID"].to_numpy(), len(dates)),
        "SMrz": smrz_values.reshape(-1),
    })
    extracted = extracted.merge(
        mapping[[
            "GROUP_ID", "SITE_ID", "IGBP", "ANALYSIS_START", "ANALYSIS_END",
            "GLEAM_LAT", "GLEAM_LON", "GRID_DISTANCE_KM",
        ]],
        on="SITE_ID", how="left", validate="many_to_one",
    )
    extracted["TIMESTAMP"] = extracted["DATE"].dt.strftime("%Y%m%d").astype(int)
    extracted = extracted[[
        "GROUP_ID", "SITE_ID", "IGBP", "DATE", "TIMESTAMP", "SMrz",
        "ANALYSIS_START", "ANALYSIS_END", "GLEAM_LAT", "GLEAM_LON",
        "GRID_DISTANCE_KM",
    ]].sort_values(["GROUP_ID", "SITE_ID", "DATE"])
    extracted.to_parquet(OUTPUT_FILE, index=False)

    site_summary = extracted.groupby(["GROUP_ID", "SITE_ID", "IGBP"], as_index=False).agg(
        FIRST_DATE=("DATE", "min"), LAST_DATE=("DATE", "max"),
        N_TOTAL=("SMrz", "size"), N_AVAILABLE=("SMrz", "count"),
        SMrz_MIN=("SMrz", "min"), SMrz_MAX=("SMrz", "max"),
        SMrz_MEAN=("SMrz", "mean"),
    )
    site_summary["MISSING_FRAC"] = 1 - site_summary["N_AVAILABLE"] / site_summary["N_TOTAL"]
    site_summary.to_csv(OUT_DIR / "GLEAM_SMrz_site_summary.csv", index=False)
    print(
        f"Saved {len(extracted):,} rows for {extracted['SITE_ID'].nunique()} sites "
        f"to {OUTPUT_FILE}", flush=True,
    )
    print(
        f"Unique GLEAM grid cells: "
        f"{mapping[['GLEAM_LAT', 'GLEAM_LON']].drop_duplicates().shape[0]}; "
        f"maximum site-grid distance: {mapping['GRID_DISTANCE_KM'].max():.2f} km",
        flush=True,
    )


if __name__ == "__main__":
    main()
