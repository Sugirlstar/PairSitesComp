"""Individual MJJAS temperature PDFs for Groups 3, 4 and 7."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
OUT_DIR = ROOT / "Result_comparison_figures/results/group_3_4_7_analysis"
GROUPS = [3, 4, 7]
MONTHS = [5, 6, 7, 8, 9]
PDF_POINTS = 500
IGBP_ORDER = ["ENF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO"]
IGBP_COLORS = {
    "ENF": "#006400", "DBF": "#0FB10F", "MF": "#179494",
    "CSH": "#89AF3C", "OSH": "#A87F49", "WSA": "#764747",
    "SAV": "#F59DAC", "GRA": "#FFA500", "WET": "#436DCF",
    "CRO": "#D61717",
}
GROUP_COLOR_OVERRIDES = {7: {"MF": "#3A4141"}}


def color(group_id, igbp):
    return GROUP_COLOR_OVERRIDES.get(group_id, {}).get(
        igbp, IGBP_COLORS.get(igbp, "#555555")
    )


def main():
    selected = pd.read_csv(SITE_FILE)
    selected = selected[
        selected["SELECTED"].eq(True) & selected["GROUP_ID"].isin(GROUPS)
    ][["GROUP_ID", "SITE_ID", "IGBP", "ANALYSIS_START", "ANALYSIS_END"]]
    site_ids = selected["SITE_ID"].unique().tolist()
    daily = pd.read_parquet(
        DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA"],
        filters=[("GROUP_ID", "in", GROUPS), ("SITE_ID", "in", site_ids)],
    )
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE", "TA"])
    daily = daily[daily["DATE"].dt.month.isin(MONTHS)].copy()
    daily = daily.merge(
        selected[["GROUP_ID", "SITE_ID", "IGBP"]],
        on=["GROUP_ID", "SITE_ID"], how="inner", validate="many_to_one",
    )

    summary_rows = []
    for group_id in GROUPS:
        group = daily[daily["GROUP_ID"].eq(group_id)].copy()
        group["IGBP"] = pd.Categorical(group["IGBP"], IGBP_ORDER, ordered=True)
        group = group.sort_values(["IGBP", "SITE_ID"])
        group_p90 = float(group["TA"].quantile(0.90))
        grid_min = np.floor(group["TA"].quantile(0.001) - 1)
        grid_max = np.ceil(group["TA"].quantile(0.999) + 1)
        temperature_grid = np.linspace(grid_min, grid_max, PDF_POINTS)

        fig, ax = plt.subplots(figsize=(10.5, 7.4))
        max_density = 0.0
        for site_id, site in group.groupby("SITE_ID", sort=False, observed=True):
            temperatures = site["TA"].to_numpy()
            density = gaussian_kde(temperatures)(temperature_grid)
            max_density = max(max_density, float(np.nanmax(density)))
            igbp = str(site["IGBP"].iloc[0])
            ax.plot(
                temperature_grid, density,
                color=color(group_id, igbp), linewidth=3.2,
                label=f"{site_id} ({igbp})",
            )
            summary_rows.append({
                "GROUP_ID": group_id, "SITE_ID": site_id, "IGBP": igbp,
                "N_MJJAS_DAYS": len(temperatures),
                "GROUP_MJJAS_TA_P90": group_p90,
            })

        ax.axvline(
            group_p90, color="black", linewidth=2.4, linestyle="--", zorder=5
        )
        ax.text(
            group_p90 + 0.35, max_density * 0.96,
            f"Group P90 = {group_p90:.1f} °C",
            rotation=0, ha="left", va="top", fontsize=14,
            fontweight="bold", color="black",
        )
        period = selected[selected["GROUP_ID"].eq(group_id)].iloc[0]
        start_year = pd.Timestamp(period["ANALYSIS_START"]).year
        end_year = pd.Timestamp(period["ANALYSIS_END"]).year
        ax.set_title(
            f"Group {group_id}: MJJAS daily temperature distributions "
            f"({start_year}–{end_year})",
            fontsize=20, fontweight="bold", pad=14,
        )
        ax.set_xlabel("Daily mean air temperature (°C)", fontsize=17)
        ax.set_ylabel("Probability density", fontsize=17)
        ax.tick_params(axis="both", labelsize=15, width=1.2, length=6)
        ax.grid(alpha=0.20)
        ax.legend(fontsize=14, frameon=False, loc="upper left")
        ax.set_ylim(0, max_density * 1.08)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)
        fig.tight_layout()
        stem = OUT_DIR / f"group_{group_id}_site_MJJAS_temperature_PDF"
        fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
        plt.close(fig)
        print(f"Saved {stem.with_suffix('.png')} and PDF", flush=True)

    pd.DataFrame(summary_rows).to_csv(
        OUT_DIR / "group_3_4_7_site_MJJAS_temperature_PDF_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
