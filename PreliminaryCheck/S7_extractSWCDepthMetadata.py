"""Extract SWC layer depths from BIF metadata for selected analysis sites."""

from pathlib import Path

import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_ROOT = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs")


def main():
    groups = pd.read_csv(ROOT / "Statistics/results/site_pair_groups_north_america.csv")
    selected = pd.read_csv(
        ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
    )
    selected = selected[selected["SELECTED"].eq(True)][["GROUP_ID", "SITE_ID"]]
    sites = groups.merge(selected, on=["GROUP_ID", "SITE_ID"], how="inner")
    sources = pd.read_csv(DATA_ROOT / "filter_info.csv")[["SITE_ID", "SOURCE_DIR"]]
    sites = sites.merge(sources, on="SITE_ID", how="left")

    rows = []
    for site in sites.itertuples(index=False):
        files = sorted(Path(site.SOURCE_DIR).glob("*BIFVARINFO_DD*.csv"))
        if not files:
            continue
        bif = pd.read_csv(files[-1], dtype=str, encoding="latin1")
        names = bif[
            bif["VARIABLE"].eq("VAR_INFO_VARNAME")
            & bif["DATAVALUE"].str.match(r"SWC_F_MDS_[1-9]$", na=False)
        ]
        for record in names.itertuples(index=False):
            block = (
                bif[bif["GROUP_ID"].eq(record.GROUP_ID)]
                .drop_duplicates("VARIABLE")
                .set_index("VARIABLE")["DATAVALUE"]
            )
            height = block.get("VAR_INFO_HEIGHT")
            try:
                depth = abs(float(height))
            except (TypeError, ValueError):
                depth = float("nan")
            rows.append({
                "GROUP_ID": site.GROUP_ID, "SITE_ID": site.SITE_ID,
                "IGBP": site.IGBP, "SWC_COLUMN": record.DATAVALUE,
                "LAYER": int(record.DATAVALUE.rsplit("_", 1)[1]),
                "HEIGHT_M": height, "DEPTH_M": depth,
                "UNIT": block.get("VAR_INFO_UNIT"),
                "DATE": block.get("VAR_INFO_DATE"),
            })
    output = pd.DataFrame(rows).sort_values(["GROUP_ID", "SITE_ID", "LAYER"])
    path = ROOT / "PreliminaryCheck/results/group_period_swc_depths.csv"
    output.to_csv(path, index=False)
    print(f"Saved {len(output)} SWC depth records for {output['SITE_ID'].nunique()} sites")


if __name__ == "__main__":
    main()
