"""Extract extra DD variables for retained groups and their common periods."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_ROOT = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs")
SOURCE_DD = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD.parquet")
OUTPUT = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
GROUP_FILE = ROOT / "Statistics/results/site_pair_groups_north_america.csv"
PERIOD_FILE = (
    ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_periods.csv"
)
ANALYSIS_SITE_FILE = (
    ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
)

SCALAR_VARIABLES = {
    "NETRAD": ["NETRAD"],
    "G": ["G_F_MDS", "G"],
    "GPP": ["GPP_NT_VUT_REF"],
    "VPD": ["VPD_F", "VPD_F_MDS", "VPD"],
}
SWC_COLUMNS = [f"SWC_F_MDS_{i}" for i in range(1, 10)]


def find_dd_file(site_id):
    files = sorted((DATA_ROOT / "DD").glob(f"AMF_{site_id}_*_DD_*.csv"))
    fluxmet = [path for path in files if "_FLUXMET_" in path.name]
    fullset = [path for path in files if "_FULLSET_" in path.name]
    candidates = fluxmet or fullset
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one DD data file for {site_id}, found {candidates}")
    return candidates[0]


def clean(values):
    values = pd.to_numeric(values, errors="coerce")
    return values.mask(values <= -999)


def main():
    groups = pd.read_csv(GROUP_FILE)
    periods = pd.read_csv(
        PERIOD_FILE, parse_dates=["ANALYSIS_START", "ANALYSIS_END"]
    )
    periods = periods[periods["STATUS"].eq("KEEP")][
        ["GROUP_ID", "ANALYSIS_START", "ANALYSIS_END"]
    ]
    analysis_sites = pd.read_csv(ANALYSIS_SITE_FILE)
    analysis_sites = analysis_sites[analysis_sites["SELECTED"].eq(True)][
        ["GROUP_ID", "SITE_ID"]
    ]
    selected = (
        groups.merge(analysis_sites, on=["GROUP_ID", "SITE_ID"], how="inner")
        .merge(periods, on="GROUP_ID", how="inner")
    )

    base = pd.read_parquet(
        SOURCE_DD,
        filters=[("SITE_ID", "in", selected["SITE_ID"].unique().tolist())],
    )
    base["DATE"] = pd.to_datetime(
        base["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    base = base.merge(
        selected[["GROUP_ID", "SITE_ID", "ANALYSIS_START", "ANALYSIS_END"]],
        on="SITE_ID",
        how="inner",
    )
    base = base[
        base["DATE"].between(base["ANALYSIS_START"], base["ANALYSIS_END"])
    ].copy()

    extra_frames = []
    availability = []
    for number, row in enumerate(selected.itertuples(index=False), start=1):
        path = find_dd_file(row.SITE_ID)
        header = pd.read_csv(path, nrows=0).columns.tolist()
        chosen = {
            output: next((name for name in candidates if name in header), None)
            for output, candidates in SCALAR_VARIABLES.items()
        }
        swc = [name for name in SWC_COLUMNS if name in header]
        usecols = ["TIMESTAMP"] + [x for x in chosen.values() if x] + swc
        raw = pd.read_csv(path, usecols=usecols, low_memory=False)
        output = raw[["TIMESTAMP"]].copy()
        output.insert(0, "SITE_ID", row.SITE_ID)
        for name, source in chosen.items():
            output[name] = clean(raw[source]) if source else np.nan
            availability.append({
                "GROUP_ID": row.GROUP_ID,
                "SITE_ID": row.SITE_ID,
                "VARIABLE": name,
                "SOURCE_COLUMN": source,
            })
        for layer in range(1, 10):
            source = f"SWC_F_MDS_{layer}"
            output[f"SWC_{layer}"] = clean(raw[source]) if source in swc else np.nan
            availability.append({
                "GROUP_ID": row.GROUP_ID,
                "SITE_ID": row.SITE_ID,
                "VARIABLE": f"SWC_{layer}",
                "SOURCE_COLUMN": source if source in swc else None,
            })
        extra_frames.append(output)
        print(f"[{number}/{len(selected)}] Extracted {row.SITE_ID}", flush=True)

    extras = pd.concat(extra_frames, ignore_index=True)
    result = base.merge(extras, on=["SITE_ID", "TIMESTAMP"], how="left")
    result = result.drop(columns=["DATE"])
    ordered = [
        "GROUP_ID", "SITE_ID", "TIMESTAMP", "ANALYSIS_START", "ANALYSIS_END",
        "TA", "P", "H", "LE", "NETRAD", "G", "GPP", "VPD",
    ] + [f"SWC_{i}" for i in range(1, 10)]
    result[ordered].to_parquet(OUTPUT, index=False)
    pd.DataFrame(availability).to_csv(
        ROOT / "PreliminaryCheck/results/group_period_variable_sources.csv",
        index=False,
    )
    print(f"Saved {len(result):,} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
