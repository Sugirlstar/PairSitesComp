"""Land-cover contrasts during Group 3 and Group 4 public heatwave events."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
SITE_FILE = ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/group_analysis_sites.csv"
EVENT_FILE = ROOT / "Composite/results/DD/group_events/DD_group_heatwave_events.csv"
CLIM_FILE = ROOT / "Composite/results/DD/group_events/DD_site_daily_climatology.csv"
OUT_DIR = ROOT / "Result_comparison_figures/results/group_3_4_7_analysis"
SOURCE_VARIABLES = ["TA", "VPD", "LE", "H", "NETRAD"]
VARIABLES = SOURCE_VARIABLES + ["EF"]
VARIABLE_INFO = {
    "TA": ("TA", "ΔTA (°C)"),
    "VPD": ("VPD", "ΔVPD (hPa)"),
    "LE": ("LE", "ΔLE (W m$^{-2}$)"),
    "H": ("H", "ΔH (W m$^{-2}$)"),
    "NETRAD": ("NETRAD", "ΔNETRAD (W m$^{-2}$)"),
    "EF": ("EF", "ΔEF"),
}
CONFIG = {
    3: {
        "positive": "WSA", "negative": "WET", "day_min": -5, "day_max": 5,
        "color": "#6A3D9A",
    },
    4: {
        "positive": "WSA", "negative": "DBF", "day_min": -5, "day_max": 8,
        "color": "#E6550D",
    },
}


def load_inputs():
    sites = pd.read_csv(SITE_FILE)
    sites = sites[
        sites["GROUP_ID"].isin(CONFIG) & sites["SELECTED"].eq(True)
    ][["GROUP_ID", "SITE_ID", "IGBP"]].copy()
    daily = pd.read_parquet(
        DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP"] + SOURCE_VARIABLES,
        filters=[("GROUP_ID", "in", list(CONFIG))],
    )
    daily = daily.merge(sites, on=["GROUP_ID", "SITE_ID"], validate="many_to_one")
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE"])
    daily["TA"] = daily["TA"].where(daily["TA"].between(-60, 60))
    daily["VPD"] = daily["VPD"].where(daily["VPD"].between(0, 100))
    for variable in ["LE", "H", "NETRAD"]:
        daily[variable] = daily[variable].where(daily[variable].between(-1000, 1500))
    turbulent_sum = daily["LE"] + daily["H"]
    valid_ef = daily["LE"].ge(0) & daily["H"].ge(0) & turbulent_sum.gt(20.0)
    daily["EF"] = (daily["LE"] / turbulent_sum).where(valid_ef)
    daily["EF"] = daily["EF"].where(daily["EF"].between(0, 1))
    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    events = events[events["GROUP_ID"].isin(CONFIG)].copy()
    climatology = pd.read_csv(CLIM_FILE)
    climatology = climatology[climatology["SITE_ID"].isin(sites["SITE_ID"])].copy()
    return sites, daily, events, climatology


def calculate_event_deltas(sites, daily, events, climatology):
    rows = []
    for group_id, config in CONFIG.items():
        group_sites = sites[sites["GROUP_ID"].eq(group_id)]
        positive_sites = group_sites.loc[
            group_sites["IGBP"].eq(config["positive"]), "SITE_ID"
        ].tolist()
        negative_sites = group_sites.loc[
            group_sites["IGBP"].eq(config["negative"]), "SITE_ID"
        ].tolist()
        if not positive_sites or not negative_sites:
            raise RuntimeError(
                f"Group {group_id} lacks {config['positive']} or {config['negative']} sites"
            )
        group_daily = daily[daily["GROUP_ID"].eq(group_id)]
        group_climatology = climatology[
            climatology["SITE_ID"].isin(positive_sites + negative_sites)
        ]
        for event in events[events["GROUP_ID"].eq(group_id)].itertuples(index=False):
            for relative_day in range(config["day_min"], config["day_max"] + 1):
                date = event.START_DATE + pd.Timedelta(days=relative_day)
                date_data = group_daily[group_daily["DATE"].eq(date)]
                doy = date.dayofyear - int(date.is_leap_year and date.month > 2)
                date_climatology = group_climatology[group_climatology["DOY"].eq(doy)]
                positive = date_data[date_data["SITE_ID"].isin(positive_sites)]
                negative = date_data[date_data["SITE_ID"].isin(negative_sites)]
                positive_clim = date_climatology[
                    date_climatology["SITE_ID"].isin(positive_sites)
                ]
                negative_clim = date_climatology[
                    date_climatology["SITE_ID"].isin(negative_sites)
                ]
                row = {
                    "GROUP_ID": group_id,
                    "GROUP_EVENT_ID": event.GROUP_EVENT_ID,
                    "EVENT_START": event.START_DATE,
                    "RELATIVE_DAY": relative_day,
                    "DATE": date,
                    "POSITIVE_IGBP": config["positive"],
                    "NEGATIVE_IGBP": config["negative"],
                    "POSITIVE_SITE_IDS": ";".join(positive_sites),
                    "NEGATIVE_SITE_IDS": ";".join(negative_sites),
                }
                for variable in VARIABLES:
                    pos_values = positive[variable].dropna()
                    neg_values = negative[variable].dropna()
                    pos_mean = pos_values.mean() if not pos_values.empty else np.nan
                    neg_mean = neg_values.mean() if not neg_values.empty else np.nan
                    row[f"{variable}_POSITIVE_MEAN"] = pos_mean
                    row[f"{variable}_NEGATIVE_MEAN"] = neg_mean
                    row[f"DELTA_{variable}"] = pos_mean - neg_mean
                    pos_clim = positive_clim[f"{variable}_CLIM"].mean()
                    neg_clim = negative_clim[f"{variable}_CLIM"].mean()
                    row[f"DELTA_{variable}_CLIMATOLOGY"] = pos_clim - neg_clim
                    row[f"{variable}_N_POSITIVE_SITES"] = len(pos_values)
                    row[f"{variable}_N_NEGATIVE_SITES"] = len(neg_values)
                rows.append(row)
    return pd.DataFrame(rows)


def summarize(samples):
    rows = []
    for (group_id, relative_day), data in samples.groupby(
        ["GROUP_ID", "RELATIVE_DAY"], sort=True
    ):
        row = {"GROUP_ID": group_id, "RELATIVE_DAY": relative_day}
        for variable in VARIABLES:
            values = data[f"DELTA_{variable}"].dropna()
            row[f"DELTA_{variable}_MEAN"] = values.mean()
            row[f"DELTA_{variable}_SE"] = (
                values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
            )
            row[f"DELTA_{variable}_N_EVENTS"] = len(values)
            row[f"DELTA_{variable}_CLIMATOLOGY"] = data[
                f"DELTA_{variable}_CLIMATOLOGY"
            ].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def plot_group(group_id, summary, events):
    config = CONFIG[group_id]
    group = summary[summary["GROUP_ID"].eq(group_id)].copy()
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), squeeze=False)
    for ax, variable in zip(axes.flat, VARIABLES):
        x = group["RELATIVE_DAY"].to_numpy()
        mean = group[f"DELTA_{variable}_MEAN"].to_numpy(dtype=float)
        se = group[f"DELTA_{variable}_SE"].to_numpy(dtype=float)
        ax.fill_between(
            x, mean - se, mean + se,
            color=config["color"], alpha=0.20, linewidth=0,
            label="±1 SE",
        )
        ax.plot(
            x, mean, color=config["color"], linewidth=3.2,
            marker="o", markersize=6.5, markeredgewidth=0,
            label="Event-composite mean",
        )
        ax.axvline(0, color="#888888", linestyle="--", linewidth=1.5, alpha=0.9)
        ax.axhline(0, color="#666666", linewidth=1.0, alpha=0.7)
        climatological_delta = group[f"DELTA_{variable}_CLIMATOLOGY"].mean()
        ax.axhline(
            climatological_delta, color="black", linestyle="--",
            linewidth=2.2, alpha=0.95, label="Climatological ΔX",
        )
        # Do not force zero into view when all contrasts are far from zero;
        # use the event spread and climatological reference to reveal change.
        y_values = np.concatenate([
            mean - se, mean + se, np.asarray([climatological_delta])
        ])
        y_values = y_values[np.isfinite(y_values)]
        if y_values.size:
            y_min, y_max = y_values.min(), y_values.max()
            y_span = y_max - y_min
            y_pad = 0.12 * y_span if y_span > 0 else max(abs(y_min) * 0.08, 0.1)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_title(VARIABLE_INFO[variable][0], fontsize=18, fontweight="bold")
        ax.set_xlabel("Days from group heatwave onset", fontsize=14)
        ax.set_ylabel(VARIABLE_INFO[variable][1], fontsize=14)
        ax.set_xticks(range(config["day_min"], config["day_max"] + 1))
        ax.set_xlim(config["day_min"] - 0.35, config["day_max"] + 0.35)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(alpha=0.18)
    n_events = events[events["GROUP_ID"].eq(group_id)]["GROUP_EVENT_ID"].nunique()
    fig.suptitle(
        f"Group {group_id}: land-cover contrast during group heatwave events\n"
        f"ΔX = {config['positive']} − {config['negative']} "
        f"({n_events} group events)",
        fontsize=21, fontweight="bold", y=0.995,
    )
    fig.legend(
        handles=[
            Patch(facecolor=config["color"], alpha=0.20, edgecolor="none",
                  label="±1 SE"),
            Line2D([0], [0], color=config["color"], linewidth=3.8,
                   marker="o", markersize=8, markeredgewidth=0,
                   label="Event-composite mean"),
            Line2D([0], [0], color="black", linewidth=2.6, linestyle="--",
                   label="Climatological ΔX"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.885), ncol=3,
        frameon=False, fontsize=15, handlelength=2.4,
        columnspacing=2.0, handletextpad=0.7,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    stem = OUT_DIR / (
        f"group_{group_id}_landcover_delta_{config['positive']}_minus_"
        f"{config['negative']}_group_event_composite"
    )
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {stem.with_suffix('.png')} and PDF", flush=True)


def main():
    sites, daily, events, climatology = load_inputs()
    samples = calculate_event_deltas(sites, daily, events, climatology)
    summary = summarize(samples)
    samples.to_csv(OUT_DIR / "landcover_delta_group_event_daily_samples.csv", index=False)
    summary.to_csv(OUT_DIR / "landcover_delta_group_event_composite_summary.csv", index=False)
    for group_id in CONFIG:
        plot_group(group_id, summary, events)


if __name__ == "__main__":
    main()
