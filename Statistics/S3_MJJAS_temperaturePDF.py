"""Plot site-level PDFs using all available MJJAS daily temperatures.

Each panel is one site group, each line is one site, and line colour denotes
IGBP land-cover type. Heatwave days are retained.
"""

from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, skew


# =============================================================================
# Parameters
# =============================================================================
MONTHS = [5, 6, 7, 8, 9]  # MJJAS
MIN_PDF_SAMPLES = 30
PDF_POINTS = 400

SCRIPT_DIR = Path(__file__).resolve().parent
GROUP_FILE = SCRIPT_DIR / "results/site_pair_groups_north_america.csv"
HEATWAVE_RESULT_DIR = SCRIPT_DIR / "results/S2b_FLUXNET_siteClimatology"
DD_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD.parquet")
OUT_DIR = SCRIPT_DIR / "results/S3_MJJAS_temperaturePDF"

# Fixed colours make the same land-cover type identical in every panel.
IGBP_COLORS = {
    # The ten classes currently present use deliberately distinct colours.
    "ENF": "#006400",
    "DBF": "#0FB10F",
    "MF":  "#179494",
    "CSH": "#89AF3C",
    "OSH": "#A87F49",
    "WSA": "#764747",
    "SAV": "#F59DAC",
    "GRA": "#FFA500",
    "WET": "#436DCF",
    "CRO": "#D61717",
    # Stable fallback mapping for IGBP classes not currently represented.
    "EBF": "#006400",
    "DNF": "#8CD17D",
    "CVM": "#EDC948",
    "URB": "#A51C30",
    "SNO": "#BAB0AC",
    "BSV": "#D4A72C",
    "WAT": "#2F5597",
}

# Official IGBP class-number order (classes absent from these groups are kept
# here so ordering remains stable if the site selection changes).
IGBP_ORDER = [
    "ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV",
    "GRA", "WET", "CRO", "URB", "CVM", "SNO", "BSV", "WAT",
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    groups = pd.read_csv(GROUP_FILE)
    # Match the groups retained in the S2b heatwave boxplots. This filters only
    # groups; all available MJJAS days (including heatwave days) remain in PDFs.
    analysis_sites = pd.read_csv(HEATWAVE_RESULT_DIR / "group_analysis_sites.csv")
    selected_sites = analysis_sites.loc[
        analysis_sites["SELECTED"].eq(True), ["GROUP_ID", "SITE_ID"]
    ]
    groups = groups.merge(selected_sites, on=["GROUP_ID", "SITE_ID"], how="inner")
    site_ids = groups["SITE_ID"].unique().tolist()
    daily = pd.read_parquet(
        DD_FILE,
        columns=["SITE_ID", "TIMESTAMP", "TA"],
        filters=[("SITE_ID", "in", site_ids)],
    )
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE", "TA"])
    daily = daily[daily["DATE"].dt.month.isin(MONTHS)].copy()
    daily = daily.merge(
        groups[["GROUP_ID", "SITE_ID", "IGBP"]], on="SITE_ID", how="inner"
    )

    if daily.empty:
        raise RuntimeError("No MJJAS temperature observations found")

    # Use one temperature grid and shared axes so PDFs can be compared directly.
    grid_min = np.floor(daily["TA"].quantile(0.001) - 1)
    grid_max = np.ceil(daily["TA"].quantile(0.999) + 1)
    temperature_grid = np.linspace(grid_min, grid_max, PDF_POINTS)

    group_ids = sorted(daily["GROUP_ID"].unique())
    ncols = 3
    nrows = ceil(len(group_ids) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 3.7 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    summary_rows = []
    for ax, group_id in zip(axes.flat, group_ids):
        group_data = daily[daily["GROUP_ID"] == group_id].copy()
        group_data["IGBP"] = pd.Categorical(
            group_data["IGBP"], categories=IGBP_ORDER, ordered=True
        )
        group_data = group_data.sort_values(["IGBP", "SITE_ID"])
        for site_id, site_data in group_data.groupby("SITE_ID", sort=False):
            temperatures = site_data["TA"].to_numpy()
            igbp = site_data["IGBP"].iloc[0]
            if len(temperatures) < MIN_PDF_SAMPLES or np.ptp(temperatures) == 0:
                print(
                    f"Skipping {site_id}: only {len(temperatures)} usable samples "
                    "or zero temperature variance",
                    flush=True,
                )
                continue

            density = gaussian_kde(temperatures)(temperature_grid)
            mean_ta = np.mean(temperatures)
            sd_ta = np.std(temperatures, ddof=1)
            skewness = skew(temperatures, bias=False)
            ax.plot(
                temperature_grid,
                density,
                color=IGBP_COLORS.get(igbp, "#555555"),
                linewidth=1.8,
                label=(
                    f"{site_id} ({igbp}): mean={mean_ta:.1f}, "
                    f"std={sd_ta:.1f}, skew={skewness:.2f}"
                ),
            )
            summary_rows.append({
                "GROUP_ID": group_id,
                "SITE_ID": site_id,
                "IGBP": igbp,
                "N_MJJAS_DAYS": len(temperatures),
                "MEAN_TA": mean_ta,
                "SD_TA": sd_ta,
                "SKEWNESS": skewness,
                "MEDIAN_TA": np.median(temperatures),
            })

        ax.set_title(f"Group {group_id}", fontsize=10)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, frameon=False, loc="best")

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Daily mean air temperature (°C)")
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel("Probability density")

    fig.suptitle(
        "MJJAS daily temperature distributions (all days)",
        fontsize=15,
        y=1.0,
    )
    fig.tight_layout()
    figure_stem = OUT_DIR / "group_site_MJJAS_temperature_PDF"
    fig.savefig(figure_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    pd.DataFrame(summary_rows).to_csv(
        OUT_DIR / "site_MJJAS_temperature_summary.csv", index=False
    )
    print(
        f"Saved PNG and site summary to {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
