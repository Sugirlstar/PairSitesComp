"""Split the existing CONUS Day -3..+2 Z500 composite into single-group figures."""

from pathlib import Path

import pandas as pd
import xarray as xr

import S4_Z500anom_groupHeatwaveCenterComposite as z500


GROUPS = [3, 4, 7]
COMPOSITE_FILE = (
    z500.OUT_DIR / "Z500anom_groupHW_center_composite.nc"
)
SITE_FILE = z500.OUT_DIR / "selected_group_sites_and_coordinates.csv"


def main():
    sites = pd.read_csv(SITE_FILE)
    with xr.open_dataset(COMPOSITE_FILE) as dataset:
        composite = dataset.load()

    available = set(composite["group"].values.tolist())
    missing = [group_id for group_id in GROUPS if group_id not in available]
    if missing:
        raise ValueError(f"Groups missing from composite: {missing}")

    for group_id in GROUPS:
        z500.plot_map_matrix(
            composite.sel(group=[group_id]),
            sites[sites["GROUP_ID"].eq(group_id)],
            local=False,
            plot_lags=z500.DAILY_LAGS,
            lag_filename="daily_day-3_to_+2",
            output_group_id=group_id,
        )
        print(f"Saved Group {group_id} individual CONUS evolution", flush=True)


if __name__ == "__main__":
    main()
