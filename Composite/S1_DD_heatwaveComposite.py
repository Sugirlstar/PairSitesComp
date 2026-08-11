"""DD heatwave composites for flux and meteorological anomalies.

Heatwave events come from the S2b site-climatology analysis. Day 0 is the
calendar day on which each event starts; the extracted window is day -5 to +5.
"""

from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path("/home/hu1029/FluxNet_LAHW")
DATA_FILE = Path("/scratch/bell/hu1029/FluxNet_LAHW/merged_DD_groupPeriods.parquet")
EVENT_FILE = (
    ROOT / "Statistics/results/S2b_FLUXNET_siteClimatology/site_heatwave_events.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "results/DD/site_events"

WINDOW_DAYS = 5
CLIMATOLOGY_WINDOW_DAYS = 15
EF_MIN_TURBULENT_FLUX = 20.0  # W m-2; avoids unstable LE/(LE+H)

SOURCE_VARIABLES = ["TA", "P", "LE", "H", "NETRAD", "VPD", "GPP", "EF"]
ANOMALY_VARIABLES = [f"{name}_ANOM" for name in SOURCE_VARIABLES]
INDEPENDENT_Y_VARIABLES = {"TA_ANOM", "VPD_ANOM", "H_ANOM", "LE_ANOM"}
IGBP_ORDER = ["ENF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO"]
IGBP_COLORS = {
    "ENF": "#006400", "DBF": "#0FB10F", "MF": "#179494",
    "CSH": "#89AF3C", "OSH": "#A87F49", "WSA": "#764747",
    "SAV": "#F59DAC", "GRA": "#FFA500", "WET": "#436DCF",
    "CRO": "#D61717",
}
PLOT_INFO = {
    "TA_ANOM": ("Air temperature anomaly", "TA anomaly (°C)", "TA"),
    "P_ANOM": ("Precipitation anomaly", "P anomaly (mm d⁻¹)", "P"),
    "LE_ANOM": ("Latent heat flux anomaly", "LE anomaly (W m⁻²)", "LE"),
    "H_ANOM": ("Sensible heat flux anomaly", "H anomaly (W m⁻²)", "H"),
    "NETRAD_ANOM": ("Net radiation anomaly", "NETRAD anomaly (W m⁻²)", "NETRAD"),
    "VPD_ANOM": ("Vapor pressure deficit anomaly", "VPD anomaly (hPa)", "VPD"),
    "GPP_ANOM": ("Gross primary productivity anomaly", "GPP anomaly (g C m⁻² d⁻¹)", "GPP"),
    "EF_ANOM": ("Evaporative fraction anomaly", "EF anomaly", "EF"),
}


def noleap_day_of_year(dates):
    """Return day 1--365 after February 29 is removed."""
    doy = dates.dt.dayofyear.copy()
    after_february = dates.dt.is_leap_year & dates.dt.month.gt(2)
    return doy - after_february.astype(int)


def add_site_climatology_anomalies(daily):
    """Subtract a site-specific 15-day moving calendar-day climatology."""
    half_window = CLIMATOLOGY_WINDOW_DAYS // 2
    climatology_rows = []
    for site_id, site in daily.groupby("SITE_ID", sort=False):
        for doy in range(1, 366):
            distance = (site["DOY"] - doy).abs()
            in_window = np.minimum(distance, 365 - distance).le(half_window)
            means = site.loc[in_window, SOURCE_VARIABLES].mean()
            climatology_rows.append({
                "SITE_ID": site_id,
                "DOY": doy,
                **{f"{name}_CLIM": means[name] for name in SOURCE_VARIABLES},
            })
    climatology = pd.DataFrame(climatology_rows)
    daily = daily.merge(climatology, on=["SITE_ID", "DOY"], how="left")
    for name in SOURCE_VARIABLES:
        daily[f"{name}_ANOM"] = daily[name] - daily[f"{name}_CLIM"]
    return daily, climatology


def make_event_windows(events):
    """Expand every event start into one row per relative day."""
    rows = []
    for event in events.itertuples(index=False):
        for relative_day in range(-WINDOW_DAYS, WINDOW_DAYS + 1):
            rows.append({
                "GROUP_ID": event.GROUP_ID,
                "SITE_ID": event.SITE_ID,
                "IGBP": event.IGBP,
                "EVENT_ID": event.EVENT_ID,
                "EVENT_START": event.START_DATE,
                "RELATIVE_DAY": relative_day,
                "DATE": event.START_DATE + pd.Timedelta(days=relative_day),
            })
    return pd.DataFrame(rows)


def plot_composite(
    summary, group_ids, variable, out_dir=OUT_DIR,
    title_prefix="DD site-specific heatwave-onset composite",
):
    title, ylabel, short_name = PLOT_INFO[variable]
    ncols = 3
    nrows = ceil(len(group_ids) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows),
        sharex=True, sharey=variable not in INDEPENDENT_Y_VARIABLES, squeeze=False,
    )
    for ax, group_id in zip(axes.flat, group_ids):
        group = summary[summary["GROUP_ID"].eq(group_id)].copy()
        group["IGBP"] = pd.Categorical(group["IGBP"], IGBP_ORDER, ordered=True)
        group = group.sort_values(["IGBP", "SITE_ID", "RELATIVE_DAY"])
        plotted_sites = []
        for site_id, site in group.groupby("SITE_ID", sort=False):
            valid = site[variable].notna()
            if not valid.any():
                continue
            igbp = str(site["IGBP"].iloc[0])
            n_events = int(site.loc[valid, "N_EVENTS"].max())
            ax.plot(
                site.loc[valid, "RELATIVE_DAY"], site.loc[valid, variable],
                color=IGBP_COLORS.get(igbp, "#555555"), linewidth=1.6,
                marker="o", markersize=2.5,
                label=f"{site_id} ({igbp}, n={n_events})",
            )
            plotted_sites.append(site_id)

        if not plotted_sites:
            ax.text(0.5, 0.5, "No valid data", transform=ax.transAxes,
                    ha="center", va="center")
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.55)
        ax.axhline(0, color="gray", linewidth=0.8, alpha=0.55)
        ax.set_title(f"Group {group_id}")
        ax.set_xticks(range(-5, 6))
        if variable in INDEPENDENT_Y_VARIABLES:
            # Use each group's own y range so between-site differences occupy
            # more of the panel instead of being compressed by a global scale.
            ax.margins(y=0.05)
        ax.grid(alpha=0.18)
        if plotted_sites:
            ax.legend(fontsize=6.5, frameon=False, loc="best")

    for ax in axes.flat[len(group_ids):]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Days from heatwave onset")
    for ax in axes[:, 0]:
        if ax.get_visible():
            ax.set_ylabel(ylabel)
    fig.suptitle(f"{title_prefix}: {title}", fontsize=14)
    fig.tight_layout()
    stem = out_dir / f"DD_heatwave_composite_{short_name}"
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_parquet(
        DATA_FILE,
        columns=["GROUP_ID", "SITE_ID", "TIMESTAMP", "TA", "P", "LE", "H",
                 "NETRAD", "VPD", "GPP"],
    )
    daily["DATE"] = pd.to_datetime(
        daily["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce"
    )
    daily = daily.dropna(subset=["DATE"])
    daily = daily[~(daily["DATE"].dt.month.eq(2) & daily["DATE"].dt.day.eq(29))].copy()
    daily["DOY"] = noleap_day_of_year(daily["DATE"])

    turbulent_sum = daily["LE"] + daily["H"]
    valid_ef = (
        daily["LE"].ge(0) & daily["H"].ge(0)
        & turbulent_sum.gt(EF_MIN_TURBULENT_FLUX)
    )
    daily["EF"] = (daily["LE"] / turbulent_sum).where(valid_ef)
    daily["EF"] = daily["EF"].where(daily["EF"].between(0, 1))

    print("Calculating site calendar-day climatologies", flush=True)
    daily, climatology = add_site_climatology_anomalies(daily)
    climatology.to_csv(OUT_DIR / "DD_site_daily_climatology.csv", index=False)

    events = pd.read_csv(EVENT_FILE, parse_dates=["START_DATE", "END_DATE"])
    valid_groups = sorted(daily["GROUP_ID"].unique())
    events = events[events["GROUP_ID"].isin(valid_groups)].copy()
    windows = make_event_windows(events)
    samples = windows.merge(
        daily[["SITE_ID", "DATE"] + ANOMALY_VARIABLES],
        on=["SITE_ID", "DATE"], how="left", validate="many_to_one",
    )
    samples.to_csv(OUT_DIR / "DD_heatwave_composite_event_samples.csv", index=False)

    aggregations = {}
    for variable in ANOMALY_VARIABLES:
        aggregations[variable] = (variable, "mean")
        aggregations[f"{variable}_SE"] = (
            variable, lambda x: x.std(ddof=1) / np.sqrt(x.count())
        )
        aggregations[f"{variable}_N"] = (variable, "count")
    summary = samples.groupby(
        ["GROUP_ID", "SITE_ID", "IGBP", "RELATIVE_DAY"], as_index=False
    ).agg(**aggregations)
    event_counts = events.groupby("SITE_ID")["EVENT_ID"].nunique().rename("N_EVENTS")
    summary = summary.merge(event_counts, on="SITE_ID", how="left")
    summary.to_csv(OUT_DIR / "DD_heatwave_composite_site_summary.csv", index=False)

    for variable in ANOMALY_VARIABLES:
        plot_composite(summary, valid_groups, variable)
        print(f"Saved {variable} composite", flush=True)
    print(f"All results saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
