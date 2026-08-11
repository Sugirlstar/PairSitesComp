"""Filter sites by DD heat-flux completeness and merge HH/DD data."""

from pathlib import Path

import pandas as pd


# =============================================================================
# Parameters
# =============================================================================
MAX_HEAT_MISSING = 0.40

QC_FILE = Path(__file__).resolve().parent / "results/variable_quality_summary.csv"
SITE_META = Path(
    "/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/site_meta.csv"
)
OUT_DIR = Path("/scratch/bell/hu1029/FluxNet_LAHW")

VARIABLES = {
    "air_temperature": "TA",
    "precipitation": "P",
    "sensible_heat_flux": "H",
    "latent_heat_flux": "LE",
}
HEAT_VARIABLES = ["sensible_heat_flux", "latent_heat_flux"]


def read_site_data(site_id, resolution, qc):
    """Read and standardize the four selected variables for one site."""
    rows = qc[
        (qc["SITE_ID"] == site_id)
        & (qc["RESOLUTION"] == resolution)
        & qc["VARIABLE"].isin(VARIABLES)
    ]

    if len(rows) != len(VARIABLES) or not rows["STATUS"].eq("OK").all():
        return None

    path = Path(rows["FILE"].iloc[0])
    source_columns = dict(zip(rows["VARIABLE"], rows["SOURCE_COLUMN"]))
    timestamps = (
        ["TIMESTAMP_START", "TIMESTAMP_END"]
        if resolution == "HH"
        else ["TIMESTAMP"]
    )

    data = pd.read_csv(path, usecols=timestamps + list(source_columns.values()))
    output = data[timestamps].copy()
    output.insert(0, "SITE_ID", site_id)

    for variable, output_name in VARIABLES.items():
        values = pd.to_numeric(data[source_columns[variable]], errors="coerce")
        output[output_name] = values.mask(values <= -999)

    return output


OUT_DIR.mkdir(parents=True, exist_ok=True)
qc = pd.read_csv(QC_FILE)

# Keep a site when both DD H and LE missing fractions are <= 40%.
dd_heat = qc[
    (qc["RESOLUTION"] == "DD")
    & qc["VARIABLE"].isin(HEAT_VARIABLES)
].copy()

site_filter = (
    dd_heat.groupby("SITE_ID")["MISSING_FRAC"]
    .max()
    .rename("MAX_DD_HEAT_MISSING")
    .reset_index()
)
site_filter["KEEP"] = site_filter["MAX_DD_HEAT_MISSING"] <= MAX_HEAT_MISSING
site_filter.to_csv(OUT_DIR / "site_filter_decisions.csv", index=False)

kept_sites = site_filter.loc[site_filter["KEEP"], "SITE_ID"].tolist()
print(
    f"DD heat-flux missing threshold: {MAX_HEAT_MISSING:.0%}\n"
    f"Sites retained: {len(kept_sites)}/{len(site_filter)}",
    flush=True,
)

# Save metadata for retained sites.
site_meta = pd.read_csv(SITE_META)
site_meta[site_meta["SITE_ID"].isin(kept_sites)].to_csv(
    OUT_DIR / "filtered_site_metadata.csv", index=False
)

# DD is small enough to combine in memory and save as one file.
dd_all = []
for number, site_id in enumerate(kept_sites, start=1):
    print(f"[DD {number}/{len(kept_sites)}] {site_id}", flush=True)
    data = read_site_data(site_id, "DD", qc)
    if data is not None:
        dd_all.append(data)

pd.concat(dd_all, ignore_index=True).to_parquet(
    OUT_DIR / "merged_DD.parquet", index=False
)

# HH is saved as a Parquet dataset partitioned by SITE_ID.
hh_dir = OUT_DIR / "HH_dataset"
hh_dir.mkdir(parents=True, exist_ok=True)

for number, site_id in enumerate(kept_sites, start=1):
    print(f"[HH {number}/{len(kept_sites)}] {site_id}", flush=True)
    data = read_site_data(site_id, "HH", qc)
    if data is None:
        print("  HH file or variable missing; skipped", flush=True)
        continue

    partition_dir = hh_dir / f"SITE_ID={site_id}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    data.drop(columns="SITE_ID").to_parquet(
        partition_dir / "data.parquet", index=False
    )

print(f"Results saved to: {OUT_DIR}", flush=True)
