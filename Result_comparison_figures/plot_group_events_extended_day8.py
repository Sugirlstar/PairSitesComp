"""Create new Group 4/7 DD group-event composites for relative days -5..+8."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "Composite"))

import S1_DD_heatwaveComposite as base
from plot_group_6panel_DD_composites_no_EF import (
    GLOBAL_SCALE_VARIABLES,
    padded_limits,
    plot_group,
)


GROUPS = [4, 7]
DAY_MIN, DAY_MAX = -5, 8
EVENT_FILE = ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
CLIM_FILE = ROOT / "Composite/results/DD/group_events/DD_site_daily_climatology.csv"
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
OUT_DIR = ROOT / "Result_comparison_figures/results/group_3_4_7_analysis"
SUMMARY_FILE = OUT_DIR / "DD_group_heatwave_composite_site_summary_day-5_day+8_groups4_7.csv"


def main():
    selected = pd.read_csv(SITE_FILE)
    selected = selected[
        selected["SELECTED"].eq(True) & selected["GROUP_ID"].isin(GROUPS)
    ][["GROUP_ID", "SITE_ID", "IGBP"]].copy()

    daily = pd.read_parquet(
        base.DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA", "P", "LE", "H",
                 "NETRAD", "VPD", "GPP"],
        filters=[("GROUP_ID", "in", GROUPS)],
    )
    daily = daily[daily["SITE_ID"].isin(selected["SITE_ID"])].copy()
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

    clim = pd.read_csv(CLIM_FILE)
    daily = daily.merge(clim, on=["SITE_ID", "DOY"], how="left", validate="many_to_one")
    for variable in base.SOURCE_VARIABLES:
        daily[f"{variable}_ANOM"] = daily[variable] - daily[f"{variable}_CLIM"]

    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    events = events[events["GROUP_ID"].isin(GROUPS)].copy()
    rows = []
    sites_by_group = {
        group_id: sites[["SITE_ID", "IGBP"]].to_dict("records")
        for group_id, sites in selected.groupby("GROUP_ID")
    }
    for event in events.itertuples(index=False):
        for site in sites_by_group[event.GROUP_ID]:
            for relative_day in range(DAY_MIN, DAY_MAX + 1):
                rows.append({
                    "GROUP_ID": event.GROUP_ID,
                    "SITE_ID": site["SITE_ID"],
                    "IGBP": site["IGBP"],
                    "EVENT_ID": event.GROUP_EVENT_ID,
                    "RELATIVE_DAY": relative_day,
                    "DATE": event.START_DATE + pd.Timedelta(days=relative_day),
                })
    windows = pd.DataFrame(rows)
    samples = windows.merge(
        daily[["SITE_ID", "DATE"] + base.ANOMALY_VARIABLES],
        on=["SITE_ID", "DATE"], how="left", validate="many_to_one",
    )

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
    counts = events.groupby("GROUP_ID")["GROUP_EVENT_ID"].nunique().rename("N_EVENTS")
    summary = summary.merge(counts, on="GROUP_ID", how="left")
    summary.to_csv(SUMMARY_FILE, index=False)

    limits = {
        variable: padded_limits(summary[variable])
        for variable in GLOBAL_SCALE_VARIABLES
    }
    for group_id in GROUPS:
        plot_group(
            summary, group_id, limits, group_events=True,
            x_min=DAY_MIN, x_max=DAY_MAX, output_suffix="_day-5_day+8",
        )
    print(f"Saved extended summaries to {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
