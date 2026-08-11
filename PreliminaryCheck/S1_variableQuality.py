"""Check missing values and physical outliers in selected FLUXNET sites."""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_ROOT = Path("/scratch/bell/hu1029/Data/raw/AmeriFlux/FLUXNET_8yrs")
FILTER_INFO = DATA_ROOT / "filter_info.csv"
SITE_META = DATA_ROOT / "site_meta.csv"
OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Prefer gap-filled/processed variables; use the next name only if unavailable.
VARIABLES = {
    "precipitation": ["P_F", "P"],
    "air_temperature": ["TA_F", "TA_F_MDS", "TA"],
    "sensible_heat_flux": ["H_F_MDS", "H"],
    "latent_heat_flux": ["LE_F_MDS", "LE"],
    "wind_speed": ["WS_F", "WS"],
}

# Physical screening limits. Values outside these ranges are counted as
# outliers but are not changed in the source data.
LIMITS = {
    "HH": {
        "precipitation": (0, 100),       # mm per half-hour/hour
        "air_temperature": (-70, 60),    # deg C
        "sensible_heat_flux": (-1000, 1500),  # W m-2
        "latent_heat_flux": (-1000, 1500),    # W m-2
        "wind_speed": (0, 75),           # m s-1
    },
    "DD": {
        "precipitation": (0, 500),       # mm d-1
        "air_temperature": (-70, 60),    # deg C
        "sensible_heat_flux": (-1000, 1500),  # W m-2
        "latent_heat_flux": (-1000, 1500),    # W m-2
        "wind_speed": (0, 75),           # m s-1
    },
}

CHUNK_SIZE = 200_000


def find_site_file(site_id, resolution):
    """Return one data file, preferring the newer FLUXMET product."""
    files = sorted((DATA_ROOT / resolution).glob(
        f"AMF_{site_id}_*_{resolution}_*.csv"
    ))
    if not files:
        return None
    fluxmet = [path for path in files if "_FLUXMET_" in path.name]
    return fluxmet[-1] if fluxmet else files[-1]


def choose_columns(path):
    """Choose the highest-priority available column for each variable."""
    columns = set(pd.read_csv(path, nrows=0).columns)
    return {
        label: next((name for name in candidates if name in columns), None)
        for label, candidates in VARIABLES.items()
    }


def empty_record(site_id, resolution, variable, path=None, column=None):
    low, high = LIMITS[resolution][variable]
    return {
        "SITE_ID": site_id,
        "RESOLUTION": resolution,
        "VARIABLE": variable,
        "SOURCE_COLUMN": column,
        "FILE": str(path) if path else None,
        "LOWER_LIMIT": low,
        "UPPER_LIMIT": high,
        "N_TOTAL": 0,
        "N_MISSING": 0,
        "MISSING_FRAC": np.nan,
        "N_AVAILABLE": 0,
        "N_OUTLIER": 0,
        "OUTLIER_FRAC": np.nan,
        "DATA_MIN": np.nan,
        "DATA_MAX": np.nan,
        "DATA_MEAN": np.nan,
        "STATUS": "FILE_MISSING" if path is None else "VARIABLE_MISSING",
    }


def check_file(site_id, resolution, path):
    selected = choose_columns(path)
    records = {}
    states = {}

    for variable, column in selected.items():
        if column is None:
            records[variable] = empty_record(
                site_id, resolution, variable, path=path
            )
            continue
        low, high = LIMITS[resolution][variable]
        states[variable] = {
            "column": column,
            "low": low,
            "high": high,
            "total": 0,
            "missing": 0,
            "available": 0,
            "outlier": 0,
            "sum": 0.0,
            "min": np.inf,
            "max": -np.inf,
        }

    usecols = sorted({state["column"] for state in states.values()})
    if usecols:
        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            for state in states.values():
                values = pd.to_numeric(chunk[state["column"]], errors="coerce")
                # FLUXNET fill values include -999, -9999, and similar values.
                missing = values.isna() | (values <= -999)
                available = values[~missing]
                outlier = (available < state["low"]) | (available > state["high"])

                state["total"] += len(values)
                state["missing"] += int(missing.sum())
                state["available"] += len(available)
                state["outlier"] += int(outlier.sum())
                if not available.empty:
                    state["sum"] += float(available.sum())
                    state["min"] = min(state["min"], float(available.min()))
                    state["max"] = max(state["max"], float(available.max()))

    for variable, state in states.items():
        total = state["total"]
        available = state["available"]
        records[variable] = {
            "SITE_ID": site_id,
            "RESOLUTION": resolution,
            "VARIABLE": variable,
            "SOURCE_COLUMN": state["column"],
            "FILE": str(path),
            "LOWER_LIMIT": state["low"],
            "UPPER_LIMIT": state["high"],
            "N_TOTAL": total,
            "N_MISSING": state["missing"],
            "MISSING_FRAC": state["missing"] / total if total else np.nan,
            "N_AVAILABLE": available,
            "N_OUTLIER": state["outlier"],
            "OUTLIER_FRAC": state["outlier"] / available if available else np.nan,
            "DATA_MIN": state["min"] if available else np.nan,
            "DATA_MAX": state["max"] if available else np.nan,
            "DATA_MEAN": state["sum"] / available if available else np.nan,
            "STATUS": "OK",
        }

    return [records[variable] for variable in VARIABLES]


def plot_heatmap(summary, resolution, value, title, output, cmap, vmax=None):
    data = summary[summary["RESOLUTION"] == resolution].pivot(
        index="SITE_ID", columns="VARIABLE", values=value
    )
    data = data.reindex(columns=VARIABLES)
    data = data.loc[data.mean(axis=1, skipna=True).sort_values(ascending=False).index]

    height = max(10, len(data) * 0.18)
    fig, ax = plt.subplots(figsize=(10, height))
    image = ax.imshow(data.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(len(data.columns)), data.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(data.index)), data.index, fontsize=6)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.5)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def plot_site_map():
    meta = pd.read_csv(SITE_META)
    fig, ax = plt.subplots(figsize=(11, 6))
    for igbp, group in meta.groupby("IGBP", dropna=False):
        ax.scatter(
            group["LOCATION_LONG"],
            group["LOCATION_LAT"],
            s=24,
            alpha=0.8,
            label=str(igbp),
        )
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Selected FLUXNET sites by IGBP")
    ax.grid(alpha=0.2)
    ax.legend(title="IGBP", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "site_map_igbp.png", dpi=200)
    plt.close(fig)


def main():
    sites = pd.read_csv(FILTER_INFO)["SITE_ID"].astype(str)
    records = []

    for number, site_id in enumerate(sites, start=1):
        print(f"[{number}/{len(sites)}] Starting {site_id}", flush=True)
        for resolution in ("HH", "DD"):
            start_time = perf_counter()
            path = find_site_file(site_id, resolution)
            if path is None:
                print(f"  [{resolution}] file missing", flush=True)
                records.extend(
                    empty_record(site_id, resolution, variable)
                    for variable in VARIABLES
                )
            else:
                print(f"  [{resolution}] reading {path.name}", flush=True)
                file_records = check_file(site_id, resolution, path)
                records.extend(file_records)
                n_rows = max(record["N_TOTAL"] for record in file_records)
                elapsed = perf_counter() - start_time
                print(
                    f"  [{resolution}] completed: {n_rows:,} rows "
                    f"in {elapsed:.1f} s",
                    flush=True,
                )
        print(f"[{number}/{len(sites)}] Finished {site_id}", flush=True)

    summary = pd.DataFrame(records)
    summary.to_csv(OUT_DIR / "variable_quality_summary.csv", index=False)

    for resolution in ("HH", "DD"):
        plot_heatmap(
            summary,
            resolution,
            "MISSING_FRAC",
            f"{resolution} missing fraction",
            OUT_DIR / f"{resolution}_missing_fraction.png",
            "viridis",
            vmax=1,
        )
        plot_heatmap(
            summary,
            resolution,
            "N_OUTLIER",
            f"{resolution} physical outlier count",
            OUT_DIR / f"{resolution}_outlier_count.png",
            "magma",
        )

    plot_site_map()
    print(f"Results saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

