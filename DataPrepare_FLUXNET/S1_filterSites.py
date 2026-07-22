# %% [markdown]
# This is to read, organize and preprocess the site data from original .csv files

# %%
from pathlib import Path
import re
import pandas as pd
import shutil

# %%
# Paths

IN_DIR = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET")

HH_DIR = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/HH")
DD_DIR = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/DD")
ERA5_DIR = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/ERA5")
Filter_INFO = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/filter_info.csv")

HH_DIR.mkdir(parents=True, exist_ok=True)
DD_DIR.mkdir(parents=True, exist_ok=True)
ERA5_DIR.mkdir(parents=True, exist_ok=True)

BIF_FILE = Path(
    "/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET/"
    "AMF_AA-Flx_FLUXNET-BIF_CCBY4_20250804.xlsx"
)
OUT_META = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs/site_meta.csv")

# %%
# 1. Select sites >= 8 years and collect DD/HH/ERA5 files
def parse_site_info(dirname):

    parts = dirname.split("_")
    site_id = parts[1]
    years = None
    for p in parts:
        if re.fullmatch(r"\d{4}-\d{4}", p):
            years = p
            break
    if years is None:
        raise ValueError(f"Cannot find year range in {dirname}")

    ys, ye = map(int, years.split("-"))
    nyears = ye - ys + 1

    return site_id, ys, ye, nyears


records = []
site_dirs = sorted([p for p in IN_DIR.iterdir() if p.is_dir()])

print(f"Found {len(site_dirs)} site folders.", flush=True)

for site_dir in site_dirs:

    site_id, ys, ye, nyears = parse_site_info(site_dir.name)

    if nyears < 8:
        continue

    print(f"Selected {site_id}: {ys}-{ye} ({nyears} years)", flush=True)

    # Check the output separately for each selected site.
    dd_exists = any(DD_DIR.glob(f"AMF_{site_id}_*_DD_*.csv"))
    hh_exists = any(HH_DIR.glob(f"AMF_{site_id}_*_HH_*.csv"))

    if dd_exists and hh_exists:
        print(f"  DD and HH already exist for {site_id}; skip copying.", flush=True)
    else:
        # FLUXMET DD/HH (or legacy FULLSET DD/HH)
        dd_files = sorted(site_dir.glob("*_FLUXMET_DD_*.csv"))
        dd_files += sorted(site_dir.glob("*_FULLSET_DD_*.csv"))
        hh_files = sorted(site_dir.glob("*_FLUXMET_HH_*.csv"))
        hh_files += sorted(site_dir.glob("*_FULLSET_HH_*.csv"))

        if not dd_exists:
            for src in dd_files:
                shutil.copy2(src, DD_DIR / src.name)
        else:
            print(f"  DD already exists for {site_id}; skip DD copying.", flush=True)

        if not hh_exists:
            for src in hh_files:
                shutil.copy2(src, HH_DIR / src.name)
        else:
            print(f"  HH already exists for {site_id}; skip HH copying.", flush=True)

        # Copy ERA5 only when this site's DD or HH data needed copying.
        era5_files = sorted(site_dir.glob("*_ERA5_DD_*.csv"))
        era5_files += sorted(site_dir.glob("*_ERA5_HH_*.csv"))
        for src in era5_files:
            dst = ERA5_DIR / src.name
            if not dst.exists():
                shutil.copy2(src, dst)

    records.append({
        "SITE_ID": site_id,
        "START_YEAR": ys,
        "END_YEAR": ye,
        "N_YEARS": nyears,
        "SOURCE_DIR": str(site_dir),
    })

meta = pd.DataFrame(records).sort_values(["SITE_ID"]).reset_index(drop=True)
meta.to_csv(Filter_INFO, index=False)

print("#" * 60, flush=True)
print(f"Selected sites: {len(meta)}", flush=True)
print(f"Metadata saved to: {Filter_INFO}", flush=True)

print(meta.head(), flush=True)



# %%
# 2. Read BIF metadata
target_vars = [
    "LOCATION_LAT",
    "LOCATION_LONG",
    "LOCATION_ELEV",
    "CLIMATE_KOEPPEN",
    "MAT",
    "MAP",
    "IGBP",
    "TERRAIN",
    "WIND_DIRECTION",
    "SURFACE_HOMOGENEITY",
]

needed_cols = ["SITE_ID", "VARIABLE", "DATAVALUE"]

print("Reading the BIF CSV from each selected site directory...", flush=True)
bif_tables = []

for row in meta.itertuples(index=False):
    source_dir = Path(row.SOURCE_DIR)
    bif_files = sorted(source_dir.glob("*_FLUXNET_BIF_*.csv"))

    if not bif_files:
        print(
            f"No individual BIF CSV found for {row.SITE_ID}; "
            "will use the master BIF table.",
            flush=True,
        )
        continue

    if len(bif_files) > 1:
        print(
            f"!!! WARNING: multiple BIF CSVs found for {row.SITE_ID}; "
            f"using {bif_files[-1].name}",
            flush=True,
        )

    site_bif = pd.read_csv(bif_files[-1], usecols=needed_cols)
    # Use the selected site's ID from filter_info to guarantee an exact match.
    site_bif["SITE_ID"] = row.SITE_ID
    bif_tables.append(site_bif)

if bif_tables:
    individual_bif = pd.concat(bif_tables, ignore_index=True)
else:
    individual_bif = pd.DataFrame(columns=needed_cols)

# The master table is the fallback for missing site files and missing variables.
# Individual BIF rows are concatenated first so they take priority below.
print(f"Reading fallback metadata from: {BIF_FILE}", flush=True)
master_bif = pd.read_excel(BIF_FILE, usecols=needed_cols)
master_bif = master_bif[
    master_bif["SITE_ID"].isin(meta["SITE_ID"])
    & master_bif["VARIABLE"].isin(target_vars)
].copy()

bif = pd.concat([individual_bif, master_bif], ignore_index=True)

bif_sub = bif[
    bif["SITE_ID"].isin(meta["SITE_ID"])
    & bif["VARIABLE"].isin(target_vars)
].copy()

# Treat blank strings as missing. For duplicates, prefer the individual BIF
# value because individual_bif was concatenated before master_bif.
bif_sub["DATAVALUE"] = bif_sub["DATAVALUE"].replace(r"^\s*$", pd.NA, regex=True)
bif_sub = bif_sub.dropna(subset=["DATAVALUE"])
bif_sub = bif_sub.drop_duplicates(
    subset=["SITE_ID", "VARIABLE"],
    keep="first"
)

site_meta = bif_sub.pivot(
    index="SITE_ID",
    columns="VARIABLE",
    values="DATAVALUE"
)

site_meta = site_meta.reindex(columns=target_vars)

# make sure every HH site has one metadata row
site_meta = site_meta.reindex(meta["SITE_ID"])

# convert numeric fields
for col in ["LOCATION_LAT", "LOCATION_LONG", "LOCATION_ELEV", "MAT", "MAP"]:
    site_meta[col] = pd.to_numeric(site_meta[col], errors="coerce")

site_meta = site_meta.reset_index()

missing_counts = site_meta[target_vars].isna().sum()
remaining_missing = missing_counts[missing_counts > 0]
if not remaining_missing.empty:
    print(
        "!!! WARNING: values still missing after individual and master BIF lookup:\n"
        f"{remaining_missing.to_string()}",
        flush=True,
    )

# save to csv
site_meta.to_csv(OUT_META, index=False)

# print to see the head
print(site_meta.head(), flush=True)
