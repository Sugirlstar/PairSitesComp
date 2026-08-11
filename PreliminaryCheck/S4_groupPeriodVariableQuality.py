"""Run S1-style quality checks on retained-group DD variables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
OUT_DIR = Path(__file__).resolve().parent / "results"
VARIABLES = [
    "TA", "P", "H", "LE", "NETRAD", "G", "GPP", "VPD",
] + [f"SWC_{i}" for i in range(1, 10)]
LIMITS = {
    "TA": (-70, 60),
    "P": (0, 500),
    "H": (-1000, 1500),
    "LE": (-1000, 1500),
    "NETRAD": (-500, 1500),
    "G": (-500, 1000),
    "GPP": (-10, 50),
    "VPD": (0, 100),  # hPa
    **{f"SWC_{i}": (0, 100) for i in range(1, 10)},  # percent volume
}


def plot_heatmap(summary, value, title, output, cmap, vmax=None):
    data = summary.pivot(index="SITE_ID", columns="VARIABLE", values=value)
    data = data.reindex(columns=VARIABLES)
    fig, ax = plt.subplots(figsize=(15, max(8, len(data) * 0.3)))
    image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(data.index)), data.index, fontsize=7)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(output, dpi=250)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATA_FILE)
    records = []
    for (group_id, site_id), site in data.groupby(["GROUP_ID", "SITE_ID"]):
        for variable in VARIABLES:
            values = pd.to_numeric(site[variable], errors="coerce")
            available = values.dropna()
            low, high = LIMITS[variable]
            outliers = (available < low) | (available > high)
            records.append({
                "GROUP_ID": group_id,
                "SITE_ID": site_id,
                "VARIABLE": variable,
                "LOWER_LIMIT": low,
                "UPPER_LIMIT": high,
                "N_TOTAL": len(values),
                "N_MISSING": int(values.isna().sum()),
                "MISSING_FRAC": values.isna().mean(),
                "N_AVAILABLE": len(available),
                "N_OUTLIER": int(outliers.sum()),
                "OUTLIER_FRAC": outliers.mean() if len(available) else np.nan,
                "DATA_MIN": available.min() if len(available) else np.nan,
                "DATA_MAX": available.max() if len(available) else np.nan,
                "DATA_MEAN": available.mean() if len(available) else np.nan,
                "STATUS": "OK" if len(available) else "VARIABLE_MISSING",
            })
    summary = pd.DataFrame(records)
    summary.to_csv(OUT_DIR / "group_period_variable_quality_summary.csv", index=False)
    plot_heatmap(
        summary, "MISSING_FRAC", "Group-period DD missing fraction",
        OUT_DIR / "group_period_DD_missing_fraction.png", "viridis", vmax=1,
    )
    plot_heatmap(
        summary, "N_OUTLIER", "Group-period DD physical outlier count",
        OUT_DIR / "group_period_DD_outlier_count.png", "magma",
    )
    print(f"Quality results saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
