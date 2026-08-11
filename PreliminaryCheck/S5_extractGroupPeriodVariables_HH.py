"""Extract extra HH variables for retained groups and common periods."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_ROOT = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs")
SOURCE_HH = Path("/scratch/bell/hu1029/FluxNet_LAHW/HH_dataset")
OUTPUT = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_HH_groupPeriods.parquet")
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


def find_hh_file(site_id):
    files = sorted((DATA_ROOT / "HH").glob(f"AMF_{site_id}_*_HH_*.csv"))
    candidates = [path for path in files if "_FLUXMET_" in path.name]
    if not candidates:
        candidates = [path for path in files if "_FULLSET_" in path.name]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one HH data file for {site_id}, found {candidates}")
    return candidates[0]


def clean(values):
    values = pd.to_numeric(values, errors="coerce")
    return values.mask(values <= -999)


def main():
    groups = pd.read_csv(GROUP_FILE)
    periods = pd.read_csv(
        PERIOD_FILE, parse_dates=["ANALYSIS_START", "ANALYSIS_END"]
    )
    analysis_sites = pd.read_csv(ANALYSIS_SITE_FILE)
    analysis_sites = analysis_sites[analysis_sites["SELECTED"].eq(True)][
        ["GROUP_ID", "SITE_ID"]
    ]
    selected = (
        groups.merge(analysis_sites, on=["GROUP_ID", "SITE_ID"], how="inner")
        .merge(
            periods[periods["STATUS"].eq("KEEP")][
                ["GROUP_ID", "ANALYSIS_START", "ANALYSIS_END"]
            ],
            on="GROUP_ID",
            how="inner",
        )
    )

    writer = None
    availability = []
    total_rows = 0
    try:
        for number, row in enumerate(selected.itertuples(index=False), start=1):
            base_path = SOURCE_HH / f"SITE_ID={row.SITE_ID}" / "data.parquet"
            base = pd.read_parquet(base_path)
            lower = int(row.ANALYSIS_START.strftime("%Y%m%d") + "0000")
            upper = int(row.ANALYSIS_END.strftime("%Y%m%d") + "2359")
            base = base[base["TIMESTAMP_START"].between(lower, upper)].copy()
            base.insert(0, "SITE_ID", row.SITE_ID)
            base.insert(0, "GROUP_ID", row.GROUP_ID)
            base["ANALYSIS_START"] = row.ANALYSIS_START
            base["ANALYSIS_END"] = row.ANALYSIS_END

            raw_path = find_hh_file(row.SITE_ID)
            header = pd.read_csv(raw_path, nrows=0).columns.tolist()
            chosen = {
                output: next((name for name in candidates if name in header), None)
                for output, candidates in SCALAR_VARIABLES.items()
            }
            swc = [name for name in SWC_COLUMNS if name in header]
            usecols = ["TIMESTAMP_START"] + [x for x in chosen.values() if x] + swc
            raw = pd.read_csv(raw_path, usecols=usecols, low_memory=False)
            raw = raw[raw["TIMESTAMP_START"].between(lower, upper)].copy()
            extra = raw[["TIMESTAMP_START"]].copy()
            for name, source in chosen.items():
                extra[name] = clean(raw[source]) if source else np.nan
                availability.append({
                    "GROUP_ID": row.GROUP_ID, "SITE_ID": row.SITE_ID,
                    "VARIABLE": name, "SOURCE_COLUMN": source,
                })
            for layer in range(1, 10):
                source = f"SWC_F_MDS_{layer}"
                extra[f"SWC_{layer}"] = clean(raw[source]) if source in swc else np.nan
                availability.append({
                    "GROUP_ID": row.GROUP_ID, "SITE_ID": row.SITE_ID,
                    "VARIABLE": f"SWC_{layer}",
                    "SOURCE_COLUMN": source if source in swc else None,
                })

            result = base.merge(extra, on="TIMESTAMP_START", how="left")
            ordered = [
                "GROUP_ID", "SITE_ID", "TIMESTAMP_START", "TIMESTAMP_END",
                "ANALYSIS_START", "ANALYSIS_END", "TA", "P", "H", "LE",
                "NETRAD", "G", "GPP", "VPD",
            ] + [f"SWC_{i}" for i in range(1, 10)]
            table = pa.Table.from_pandas(result[ordered], preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(OUTPUT, table.schema, compression="snappy")
            writer.write_table(table)
            total_rows += len(result)
            print(
                f"[{number}/{len(selected)}] {row.SITE_ID}: {len(result):,} rows",
                flush=True,
            )
    finally:
        if writer is not None:
            writer.close()

    pd.DataFrame(availability).to_csv(
        ROOT / "PreliminaryCheck/results/group_period_HH_variable_sources.csv",
        index=False,
    )
    print(f"Saved {total_rows:,} rows to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
