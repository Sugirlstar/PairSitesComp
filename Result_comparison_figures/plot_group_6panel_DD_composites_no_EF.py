"""Six-panel DD site-event composites without EF for Groups 3, 4 and 7."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
INPUT = ROOT / "Composite/results/DD/site_events/DD_heatwave_composite_site_summary.csv"
GROUP_EVENT_INPUT = (
    ROOT / "Composite/results/DD/group_events/"
    "DD_group_heatwave_composite_site_summary.csv"
)
OUT_DIR = ROOT / "Result_comparison_figures/results/group_3_4_7_analysis"
GROUPS = [3, 4, 7]
IGBP_ORDER = ["ENF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO"]
IGBP_COLORS = {
    "ENF": "#006400", "DBF": "#0FB10F", "MF": "#179494",
    "CSH": "#89AF3C", "OSH": "#A87F49", "WSA": "#764747",
    "SAV": "#F59DAC", "GRA": "#FFA500", "WET": "#436DCF",
    "CRO": "#D61717",
}
# Optional group-specific colors. Edit only these three hex values to change
# Group 7 without changing Group 3, Group 4, or any source Composite figures.
GROUP_COLOR_OVERRIDES = {
    7: {
        "DBF": "#0FB10F",
        "MF": "#3A4141",
        "WET": "#436DCF",
    },
}
# Required panel order: first row TA/P/VPD; second row NETRAD/LE/H.
PANELS = [
    ("TA_ANOM", "TA", "TA anomaly (°C)"),
    ("P_ANOM", "P", "P anomaly (mm d$^{-1}$)"),
    ("VPD_ANOM", "VPD", "VPD anomaly (hPa)"),
    ("NETRAD_ANOM", "NETRAD", "NETRAD anomaly (W m$^{-2}$)"),
    ("LE_ANOM", "LE", "LE anomaly (W m$^{-2}$)"),
    ("H_ANOM", "H", "H anomaly (W m$^{-2}$)"),
]
# These variables shared y axes among all groups in the original reference.
GLOBAL_SCALE_VARIABLES = {"P_ANOM", "NETRAD_ANOM"}
SITE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]
IGBP_NAMES = {
    "CRO": "Croplands", "GRA": "Grasslands", "WET": "Wetlands",
    "WSA": "Woody savannas", "DBF": "Deciduous broadleaf forest",
    "MF": "Mixed forest",
}


def padded_limits(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    lower = min(float(values.min()), 0.0)
    upper = max(float(values.max()), 0.0)
    span = upper - lower
    pad = span * 0.05 if span else 1.0
    return lower - pad, upper + pad


def landcover_color(group_id, igbp):
    return GROUP_COLOR_OVERRIDES.get(group_id, {}).get(
        igbp, IGBP_COLORS.get(igbp, "#555555")
    )


def plot_group(summary, group_id, global_limits, group_events=False,
               x_min=-5, x_max=5, output_suffix=""):
    group = summary[summary["GROUP_ID"].eq(group_id)].copy()
    group["IGBP"] = pd.Categorical(group["IGBP"], IGBP_ORDER, ordered=True)
    group = group.sort_values(["IGBP", "SITE_ID", "RELATIVE_DAY"])
    site_ids = group["SITE_ID"].drop_duplicates().tolist()
    site_markers = dict(zip(site_ids, SITE_MARKERS))
    fig, axes = plt.subplots(2, 3, figsize=(18.0, 10.4), squeeze=False)

    for ax, (variable, title, ylabel) in zip(axes.flat, PANELS):
        for site_id, site in group.groupby("SITE_ID", sort=False, observed=True):
            valid = site[variable].notna()
            if not valid.any():
                continue
            igbp = str(site["IGBP"].iloc[0])
            n_events = int(site.loc[valid, "N_EVENTS"].max())
            ax.plot(
                site.loc[valid, "RELATIVE_DAY"], site.loc[valid, variable],
                color=landcover_color(group_id, igbp), linewidth=2.2,
                marker=site_markers[site_id], markersize=6.0,
                markeredgewidth=0,
                label=f"{site_id} (n={n_events})",
            )
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.7)
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.6)
        if variable in GLOBAL_SCALE_VARIABLES:
            ax.set_ylim(*global_limits[variable])
        ax.set_title(title, fontsize=16, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_xlabel("Days from heatwave onset", fontsize=13)
        ax.tick_params(axis="both", which="major", labelsize=12)
        ax.set_xticks(np.arange(x_min, x_max + 1))
        ax.set_xlim(x_min - 0.4, x_max + 0.4)
        ax.grid(alpha=0.18)

    site_handles = [
        Line2D(
            [0], [0], linestyle="none", marker=site_markers[site_id],
            markersize=9, markerfacecolor="#333333", markeredgewidth=0,
            label=(site_id if group_events else
                   f"{site_id} (n={int(group.loc[group['SITE_ID'].eq(site_id), 'N_EVENTS'].max())})"),
        )
        for site_id in site_ids
    ]
    type_order = [
        igbp for igbp in IGBP_ORDER
        if igbp in group["IGBP"].astype(str).unique()
    ]
    type_handles = [
        Line2D(
            [0], [0], color=landcover_color(group_id, igbp), linewidth=4.0,
            label=f"{igbp} ({IGBP_NAMES.get(igbp, igbp)})",
        )
        for igbp in type_order
    ]
    site_legend = fig.legend(
        handles=site_handles, title="Sites", loc="upper center",
        bbox_to_anchor=(0.5, 0.925), ncol=min(len(site_handles), 8),
        fontsize=11, title_fontsize=12, frameon=False,
        handletextpad=0.45, columnspacing=1.25,
    )
    fig.add_artist(site_legend)
    fig.legend(
        handles=type_handles, title="Land-cover types",
        loc="upper center", bbox_to_anchor=(0.5, 0.855),
        ncol=len(type_handles), fontsize=12, title_fontsize=13,
        frameon=False, handlelength=2.8, columnspacing=1.7,
    )

    n_group_events = int(group["N_EVENTS"].max())
    fig.suptitle(
        (
            f"Group {group_id}: DD group-event heatwave-onset composites "
            f"(n={n_group_events} group events)"
            if group_events else
            f"Group {group_id}: DD site-specific heatwave-onset composites"
        ),
        fontsize=19, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    basis = "group_events" if group_events else "site_events"
    stem = OUT_DIR / (
        f"group_{group_id}_6panel_DD_{basis}_heatwave_composite_no_EF"
        f"{output_suffix}"
    )
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    group_events_mode = "--group-events" in sys.argv
    data = pd.read_csv(GROUP_EVENT_INPUT if group_events_mode else INPUT)
    limits = {
        variable: padded_limits(data[variable])
        for variable in GLOBAL_SCALE_VARIABLES
    }
    for group_id in GROUPS:
        plot_group(data, group_id, limits, group_events=group_events_mode)
    mode = "group-events" if group_events_mode else "site-events"
    print(f"Saved {len(GROUPS)} {mode} no-EF six-panel figures to {OUT_DIR}")
