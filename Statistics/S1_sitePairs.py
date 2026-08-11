"""Find nearby, elevation-matched sites with different IGBP types."""

from itertools import combinations
from io import BytesIO
import hashlib
import os
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.geodesic import Geodesic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image
import requests
from scipy.cluster.hierarchy import fcluster, linkage


# =============================================================================
# Parameters
# =============================================================================
MAX_DISTANCE_KM = 100
MAX_ELEVATION_DIFFERENCE_M = 300
NORTH_AMERICA_LAT = (20, 50)
NORTH_AMERICA_LON = (-140, -60)

SITE_META = Path(
    "/scratch/bell/hu1029/FluxNet_LAHW/filtered_site_metadata.csv"
)
OUT_DIR = Path(__file__).resolve().parent / "results"
GOOGLE_KEY_FILE = Path("/home/hu1029/.google_maps_api_key")
GOOGLE_CACHE_DIR = OUT_DIR / "google_satellite_cache"
USE_GOOGLE_SATELLITE = True

IGBP_NAMES = {
    "BSV": "Barren or Sparsely Vegetated",
    "CRO": "Croplands",
    "CSH": "Closed Shrublands",
    "CVM": "Cropland/Natural Vegetation Mosaic",
    "DBF": "Deciduous Broadleaf Forest",
    "DNF": "Deciduous Needleleaf Forest",
    "EBF": "Evergreen Broadleaf Forest",
    "ENF": "Evergreen Needleleaf Forest",
    "GRA": "Grasslands",
    "MF": "Mixed Forests",
    "OSH": "Open Shrublands",
    "SAV": "Savannas",
    "SNO": "Snow and Ice",
    "URB": "Urban and Built-up Lands",
    "WAT": "Water Bodies",
    "WET": "Permanent Wetlands",
    "WSA": "Woody Savannas",
}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two locations in kilometers."""
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def assign_groups(site_data, pair_data):
    """Build groups whose complete elevation range does not exceed the limit."""
    neighbors = {}
    for row in pair_data.itertuples(index=False):
        neighbors.setdefault(row.SITE_ID_1, set()).add(row.SITE_ID_2)
        neighbors.setdefault(row.SITE_ID_2, set()).add(row.SITE_ID_1)

    site_to_group = {}
    group_rows = []
    visited = set()
    next_group_id = 1

    for start_site in sorted(neighbors):
        if start_site in visited:
            continue

        stack = [start_site]
        members = []
        while stack:
            site_id = stack.pop()
            if site_id in visited:
                continue
            visited.add(site_id)
            members.append(site_id)
            stack.extend(neighbors[site_id] - visited)

        member_data = site_data[site_data["SITE_ID"].isin(members)]

        # Pairwise filtering alone is insufficient: A-B and B-C can each be
        # within 300 m while A-C exceeds 300 m. Complete linkage guarantees
        # that the full elevation range of every final group is <= 300 m.
        if len(member_data) == 1:
            member_data = member_data.assign(ELEVATION_CLUSTER=1)
        else:
            elevation_tree = linkage(
                member_data[["LOCATION_ELEV"]].to_numpy(), method="complete"
            )
            member_data = member_data.assign(
                ELEVATION_CLUSTER=fcluster(
                    elevation_tree,
                    t=MAX_ELEVATION_DIFFERENCE_M,
                    criterion="distance",
                )
            )

        elevation_clusters = sorted(
            member_data.groupby("ELEVATION_CLUSTER"),
            key=lambda item: item[1]["LOCATION_ELEV"].min(),
        )
        for _, cluster_data in elevation_clusters:
            cluster_sites = set(cluster_data["SITE_ID"])
            internal_pairs = pair_data[
                pair_data["SITE_ID_1"].isin(cluster_sites)
                & pair_data["SITE_ID_2"].isin(cluster_sites)
            ]
            # Retain only subgroups that still contain a cross-IGBP pair.
            if internal_pairs.empty:
                continue

            group_id = next_group_id
            next_group_id += 1
            for site_id in cluster_sites:
                site_to_group[site_id] = group_id

            elevation_min = cluster_data["LOCATION_ELEV"].min()
            elevation_max = cluster_data["LOCATION_ELEV"].max()
            for row in cluster_data.itertuples(index=False):
                group_rows.append({
                    "GROUP_ID": group_id,
                    "GROUP_SIZE": len(cluster_data),
                    "SITE_ID": row.SITE_ID,
                    "IGBP": row.IGBP,
                    "IGBP_NAME": IGBP_NAMES.get(row.IGBP, row.IGBP),
                    "LOCATION_LAT": row.LOCATION_LAT,
                    "LOCATION_LONG": row.LOCATION_LONG,
                    "LOCATION_ELEV": row.LOCATION_ELEV,
                    "GROUP_ELEV_MIN": elevation_min,
                    "GROUP_ELEV_MAX": elevation_max,
                    "GROUP_ELEV_RANGE": elevation_max - elevation_min,
                })

    pair_data = pair_data.copy()
    pair_data["GROUP_ID_1"] = pair_data["SITE_ID_1"].map(site_to_group)
    pair_data["GROUP_ID_2"] = pair_data["SITE_ID_2"].map(site_to_group)
    pair_data = pair_data[
        pair_data["GROUP_ID_1"].notna()
        & pair_data["GROUP_ID_1"].eq(pair_data["GROUP_ID_2"])
    ].copy()
    pair_data["GROUP_ID"] = pair_data["GROUP_ID_1"].astype(int)
    pair_data = pair_data.drop(columns=["GROUP_ID_1", "GROUP_ID_2"])
    group_columns = [
        "GROUP_ID", "GROUP_SIZE", "SITE_ID", "IGBP", "IGBP_NAME",
        "LOCATION_LAT", "LOCATION_LONG", "LOCATION_ELEV",
        "GROUP_ELEV_MIN", "GROUP_ELEV_MAX", "GROUP_ELEV_RANGE",
    ]
    group_data = pd.DataFrame(group_rows, columns=group_columns)
    return pair_data, group_data


def plot_sites(site_data, pair_data, group_data, output, title, extent=None):
    """Plot all sites in black and highlight pair sites by IGBP."""
    fig = plt.figure(figsize=(13, 9))
    ax = plt.axes(projection=ccrs.PlateCarree())

    if extent is None:
        extent = [
            site_data["LOCATION_LONG"].min() - 5,
            site_data["LOCATION_LONG"].max() + 5,
            site_data["LOCATION_LAT"].min() - 5,
            site_data["LOCATION_LAT"].max() + 5,
        ]
    ax.set_extent(extent)

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4f1e8")
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f3f8")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5)
    ax.add_feature(cfeature.STATES.with_scale("50m"), linewidth=0.35, edgecolor="gray")

    ax.scatter(
        site_data["LOCATION_LONG"],
        site_data["LOCATION_LAT"],
        s=12,
        color="black",
        marker="o",
        transform=ccrs.PlateCarree(),
        label="All retained sites",
        zorder=3,
    )

    for row in pair_data.itertuples(index=False):
        ax.plot(
            [row.LON_1, row.LON_2],
            [row.LAT_1, row.LAT_2],
            color="gray",
            linewidth=0.8,
            alpha=0.7,
            transform=ccrs.Geodetic(),
            zorder=4,
        )

    pair_site_ids = set(pair_data["SITE_ID_1"]) | set(pair_data["SITE_ID_2"])
    pair_sites = site_data[site_data["SITE_ID"].isin(pair_site_ids)]
    for igbp in sorted(pair_sites["IGBP"].unique()):
        group = pair_sites[pair_sites["IGBP"] == igbp]
        ax.scatter(
            group["LOCATION_LONG"],
            group["LOCATION_LAT"],
            s=65,
            color=igbp_colors[igbp],
            marker=igbp_markers[igbp],
            edgecolor="black",
            linewidth=0.6,
            transform=ccrs.PlateCarree(),
            label=f"{igbp} — {IGBP_NAMES.get(igbp, igbp)}",
            zorder=5,
        )

    # Write each connected group ID near its geographic center.
    for group_id, group in group_data.groupby("GROUP_ID"):
        ax.text(
            group["LOCATION_LONG"].mean()+1,
            group["LOCATION_LAT"].mean()+1,
            f"G{group_id}",
            fontsize=8,
            fontweight="bold",
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    ax.set_title(
        f"{title}\n{len(site_data)} sites, {len(pair_data)} pairs, "
        f"{group_data['GROUP_ID'].nunique()} groups"
    )
    ax.legend(title="Pair-site IGBP", loc="lower left", fontsize=8, framealpha=0.9)
    gridlines = ax.gridlines(
        draw_labels=True, linewidth=0.3, color="gray", alpha=0.5
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def minimum_spanning_edges(group):
    """Return a distance-minimizing set of edges connecting all group sites."""
    rows = list(group.itertuples(index=False))
    if len(rows) < 2:
        return []
    connected = {0}
    edges = []
    while len(connected) < len(rows):
        candidates = []
        for i in connected:
            for j in set(range(len(rows))) - connected:
                distance = haversine_km(
                    rows[i].LOCATION_LAT, rows[i].LOCATION_LONG,
                    rows[j].LOCATION_LAT, rows[j].LOCATION_LONG,
                )
                candidates.append((distance, i, j))
        distance, i, j = min(candidates)
        edges.append((rows[i], rows[j], distance))
        connected.add(j)
    return edges


def farthest_site_edge(group):
    """Return the two most distant sites and their great-circle distance."""
    rows = list(group.itertuples(index=False))
    candidates = []
    for site1, site2 in combinations(rows, 2):
        distance = haversine_km(
            site1.LOCATION_LAT, site1.LOCATION_LONG,
            site2.LOCATION_LAT, site2.LOCATION_LONG,
        )
        candidates.append((distance, site1, site2))
    distance, site1, site2 = max(candidates, key=lambda item: item[0])
    return site1, site2, distance


def google_api_key():
    """Read the Google Maps key without embedding it in project files."""
    key = os.environ.get("GOOGLE_MAPS_API_KEY", "").strip()
    if not key and GOOGLE_KEY_FILE.exists():
        key = GOOGLE_KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError(
            "Set GOOGLE_MAPS_API_KEY or create /home/hu1029/.google_maps_api_key"
        )
    return key


def web_mercator_normalized(lon, lat):
    """Convert longitude/latitude to normalized Web Mercator coordinates."""
    lat = np.clip(lat, -85.05112878, 85.05112878)
    x = (lon + 180.0) / 360.0
    y = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2.0
    return x, y


def add_google_satellite(ax, extent, size=(640, 400)):
    """Add a cached Google Static Maps satellite image in Web Mercator."""
    west, east, south, north = extent
    x_west, y_south = web_mercator_normalized(west, south)
    x_east, y_north = web_mercator_normalized(east, north)
    dx = max(x_east - x_west, 1e-8)
    dy = max(y_south - y_north, 1e-8)
    width, height = size
    zoom = int(np.floor(np.log2(min(
        width / (256 * dx), height / (256 * dy)
    ))))
    zoom = int(np.clip(zoom, 0, 21))
    center_x = (x_west + x_east) / 2
    center_y = (y_north + y_south) / 2
    center_lon = center_x * 360 - 180
    center_lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * center_y))))

    cache_token = hashlib.sha256(
        f"{center_lat:.8f},{center_lon:.8f},{zoom},{width},{height}".encode()
    ).hexdigest()[:20]
    GOOGLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = GOOGLE_CACHE_DIR / f"satellite_{cache_token}.png"
    if not cache_file.exists():
        response = requests.get(
            "https://maps.googleapis.com/maps/api/staticmap",
            params={
                "center": f"{center_lat:.8f},{center_lon:.8f}",
                "zoom": zoom, "size": f"{width}x{height}", "scale": 2,
                "maptype": "satellite", "format": "png", "key": google_api_key(),
            },
            timeout=60,
        )
        if response.status_code != 200 or "image" not in response.headers.get(
            "content-type", ""
        ):
            raise RuntimeError(
                f"Google Static Maps request failed with status {response.status_code}"
            )
        cache_file.write_bytes(response.content)

    image = np.asarray(Image.open(BytesIO(cache_file.read_bytes())).convert("RGB"))
    world_pixels = 256 * 2 ** zoom
    returned_x_min = center_x - width / (2 * world_pixels)
    returned_x_max = center_x + width / (2 * world_pixels)
    returned_y_min = center_y - height / (2 * world_pixels)
    returned_y_max = center_y + height / (2 * world_pixels)
    earth_radius = 6378137.0
    circumference = 2 * np.pi * earth_radius
    mercator_extent = [
        (returned_x_min - 0.5) * circumference,
        (returned_x_max - 0.5) * circumference,
        (0.5 - returned_y_max) * circumference,
        (0.5 - returned_y_min) * circumference,
    ]
    ax.imshow(
        image, extent=mercator_extent, origin="upper",
        transform=ccrs.Mercator.GOOGLE, zorder=0,
    )


def fit_extent_aspect(extent, target_ratio=2.0):
    """Expand the shorter geographic dimension to fit a wide local panel."""
    west, east, south, north = extent
    center_lon = (west + east) / 2
    center_lat = (south + north) / 2
    lon_km = (east - west) * 111.32 * np.cos(np.radians(center_lat))
    lat_km = (north - south) * 111.32
    if lon_km / lat_km > target_ratio:
        target_lat_degrees = lon_km / target_ratio / 111.32
        south = center_lat - target_lat_degrees / 2
        north = center_lat + target_lat_degrees / 2
    else:
        target_lon_degrees = (
            lat_km * target_ratio
            / (111.32 * np.cos(np.radians(center_lat)))
        )
        west = center_lon - target_lon_degrees / 2
        east = center_lon + target_lon_degrees / 2
    return [west, east, south, north]


def add_map_features(ax, scale="50m", satellite=False):
    """Add the common subdued geographic context to a map axis."""
    if not satellite:
        ax.add_feature(cfeature.LAND.with_scale(scale), facecolor="#f4f1e8")
        ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor="#e8f3f8")
    line_color = "white" if satellite else "black"
    ax.add_feature(
        cfeature.COASTLINE.with_scale(scale), linewidth=0.55, edgecolor=line_color
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale(scale), linewidth=0.45, edgecolor=line_color
    )
    ax.add_feature(
        cfeature.STATES.with_scale(scale), linewidth=0.3,
        edgecolor="white" if satellite else "gray",
    )


def plot_north_america_group_detail(group_data, output):
    """Plot grouped sites only, with group circles and readable local panels."""
    group_ids = sorted(group_data["GROUP_ID"].unique())
    fig = plt.figure(figsize=(28, 31))
    grid = fig.add_gridspec(
        6, 3, height_ratios=[2.25, 1, 1, 1, 1, 1],
        hspace=0.42, wspace=0.20,
    )
    main_ax = fig.add_subplot(grid[0, :], projection=ccrs.PlateCarree())
    main_extent = [
        NORTH_AMERICA_LON[0], NORTH_AMERICA_LON[1],
        NORTH_AMERICA_LAT[0], NORTH_AMERICA_LAT[1],
    ]
    main_ax.set_extent(main_extent)
    if USE_GOOGLE_SATELLITE:
        add_google_satellite(main_ax, main_extent, size=(640, 400))
    add_map_features(main_ax, satellite=USE_GOOGLE_SATELLITE)

    for igbp in sorted(group_data["IGBP"].unique()):
        sites_igbp = group_data[group_data["IGBP"].eq(igbp)]
        main_ax.scatter(
            sites_igbp["LOCATION_LONG"], sites_igbp["LOCATION_LAT"],
            s=55, color=igbp_colors[igbp], marker=igbp_markers[igbp],
            edgecolor="black", linewidth=0.55,
            transform=ccrs.PlateCarree(), zorder=5,
        )

    geodesic = Geodesic()
    # Point offsets deliberately separate geographically adjacent group labels
    # (notably G2/G4, G6/G10, and G7/G12).
    group_label_offsets = {
        1: (18, 10), 2: (-28, 16), 3: (-20, 15), 4: (24, -15),
        5: (18, 8), 6: (-28, 16), 7: (22, 15), 8: (20, -12),
        9: (-22, 14), 10: (25, -17), 11: (20, 2), 12: (-24, -15),
        13: (20, 2),
    }
    for group_id, group in group_data.groupby("GROUP_ID", sort=True):
        center_lon = group["LOCATION_LONG"].mean()
        center_lat = group["LOCATION_LAT"].mean()
        center_distances = [
            haversine_km(
                center_lat, center_lon, row.LOCATION_LAT, row.LOCATION_LONG
            )
            for row in group.itertuples(index=False)
        ]
        radius_m = max(70, max(center_distances) + 35) * 1000
        circle = geodesic.circle(
            lon=center_lon, lat=center_lat, radius=radius_m, n_samples=100
        )
        main_ax.plot(
            circle[:, 0], circle[:, 1], color="black", linewidth=1.35,
            transform=ccrs.PlateCarree(), zorder=7,
        )
        main_ax.annotate(
            f"G{group_id}", xy=(center_lon, center_lat),
            xytext=group_label_offsets[group_id], textcoords="offset points",
            fontsize=9, fontweight="bold", ha="left", va="center",
            transform=ccrs.PlateCarree(), zorder=7,
            arrowprops={
                "arrowstyle": "-", "color": "black", "linewidth": 0.65,
                "shrinkA": 1, "shrinkB": 5,
            },
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75,
                  "pad": 0.8},
        )

    main_gridlines = main_ax.gridlines(
        draw_labels=True, linewidth=0.3, color="gray", alpha=0.45
    )
    main_gridlines.top_labels = False
    main_gridlines.right_labels = False
    main_ax.set_title(
        f"North American cross-IGBP site groups ({len(group_data)} sites; "
        f"{len(group_ids)} groups)", fontsize=16, pad=10
    )
    legend_handles = [
        Line2D(
            [0], [0], linestyle="none", marker=igbp_markers[igbp],
            markersize=7, markerfacecolor=igbp_colors[igbp],
            markeredgecolor="black",
            label=f"{igbp} — {IGBP_NAMES.get(igbp, igbp)}",
        )
        for igbp in sorted(group_data["IGBP"].unique())
    ]
    main_ax.legend(
        handles=legend_handles, title="IGBP", loc="lower left",
        bbox_to_anchor=(0.0, 0.0), borderaxespad=0.0,
        fontsize=10, title_fontsize=11.5, markerscale=1.25,
        framealpha=0.9, ncol=2,
    )

    # Each inset shows a minimum spanning tree so all sites are connected while
    # avoiding the unreadable 22-arrow complete candidate network in Group 3.
    local_slots = [(row, col) for row in range(1, 6) for col in range(3)]
    site_label_offset_overrides = {
        "US-Ton": (14, -26),
        "US-Syv": (14, -26),
        "US-Ro2": (14, -26),
    }
    for (row, col), group_id in zip(local_slots, group_ids):
        ax = fig.add_subplot(grid[row, col], projection=ccrs.PlateCarree())
        group = group_data[group_data["GROUP_ID"].eq(group_id)].copy()
        lon_min, lon_max = group["LOCATION_LONG"].agg(["min", "max"])
        lat_min, lat_max = group["LOCATION_LAT"].agg(["min", "max"])
        lon_pad = max(0.006, (lon_max - lon_min) * 0.28)
        lat_pad = max(0.005, (lat_max - lat_min) * 0.35)
        local_extent = fit_extent_aspect([
            lon_min - lon_pad, lon_max + lon_pad,
            lat_min - lat_pad, lat_max + lat_pad,
        ])
        ax.set_extent(local_extent)
        # Reuse the locally cached Natural Earth 50 m layers.
        if USE_GOOGLE_SATELLITE:
            add_google_satellite(ax, local_extent, size=(640, 320))
        add_map_features(
            ax, scale="50m", satellite=USE_GOOGLE_SATELLITE
        )

        # One distance per group: the maximum site-to-site separation.
        for site1, site2, distance in [farthest_site_edge(group)]:
            distance_line_color = "white"
            ax.annotate(
                "", xy=(site2.LOCATION_LONG, site2.LOCATION_LAT),
                xytext=(site1.LOCATION_LONG, site1.LOCATION_LAT),
                xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                textcoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                arrowprops={
                    "arrowstyle": "<->", "color": distance_line_color,
                    "linewidth": 2.8, "shrinkA": 10, "shrinkB": 10,
                },
                zorder=4,
            )
            mid_lon = (site1.LOCATION_LONG + site2.LOCATION_LONG) / 2
            mid_lat = (site1.LOCATION_LAT + site2.LOCATION_LAT) / 2
            ax.annotate(
                f"{distance:.1f} km", xy=(mid_lon, mid_lat), xytext=(0, 5),
                textcoords="offset points", fontsize=12.5, fontweight="bold",
                ha="center", va="bottom",
                transform=ccrs.PlateCarree(),
                zorder=7,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82,
                      "pad": 0.5},
            )

        local_sites = sorted(group.itertuples(index=False), key=lambda x: x.SITE_ID)
        label_radius = 23 + 2.0 * len(local_sites)
        for site_number, site in enumerate(local_sites):
            ax.scatter(
                site.LOCATION_LONG, site.LOCATION_LAT, s=145,
                color=igbp_colors[site.IGBP], marker=igbp_markers[site.IGBP],
                edgecolor="black", linewidth=0.55,
                transform=ccrs.PlateCarree(), zorder=6,
            )
            angle = 2 * np.pi * site_number / len(local_sites)
            label_offset = (
                label_radius * np.cos(angle), label_radius * np.sin(angle)
            )
            label_offset = site_label_offset_overrides.get(
                site.SITE_ID, label_offset
            )
            ax.annotate(
                f"{site.SITE_ID} ({site.IGBP})",
                xy=(site.LOCATION_LONG, site.LOCATION_LAT), xytext=label_offset,
                textcoords="offset points", fontsize=12.5, fontweight="bold",
                ha="left" if label_offset[0] >= 0 else "right",
                va="bottom" if label_offset[1] >= 0 else "top",
                transform=ccrs.PlateCarree(), zorder=8,
                arrowprops={
                    "arrowstyle": "-", "color": "#333333", "linewidth": 0.9,
                    "shrinkA": 2, "shrinkB": 6,
                },
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.68,
                      "pad": 0.4},
            )
        n_group_sites = group["SITE_ID"].nunique()
        ax.set_title(
            f"Group {group_id} (n={n_group_sites} sites)",
            fontsize=14, fontweight="bold", pad=4,
        )
        local_gridlines = ax.gridlines(
            draw_labels=True, linewidth=0.25, color="gray", alpha=0.35,
            x_inline=False, y_inline=False,
        )
        local_gridlines.top_labels = False
        local_gridlines.right_labels = False
        local_gridlines.xlabel_style = {"size": 9}
        local_gridlines.ylabel_style = {"size": 9}

    for row, col in local_slots[len(group_ids):]:
        ax = fig.add_subplot(grid[row, col])
        ax.set_visible(False)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


OUT_DIR.mkdir(parents=True, exist_ok=True)

sites = pd.read_csv(SITE_META)
sites = sites.dropna(
    subset=["LOCATION_LAT", "LOCATION_LONG", "LOCATION_ELEV", "IGBP"]
).copy()

# Check every unique site combination once.
pairs = []
for (_, site1), (_, site2) in combinations(sites.iterrows(), 2):
    distance = haversine_km(
        site1["LOCATION_LAT"],
        site1["LOCATION_LONG"],
        site2["LOCATION_LAT"],
        site2["LOCATION_LONG"],
    )

    elevation_difference = abs(
        site1["LOCATION_ELEV"] - site2["LOCATION_ELEV"]
    )

    if (
        distance <= MAX_DISTANCE_KM
        and elevation_difference <= MAX_ELEVATION_DIFFERENCE_M
        and site1["IGBP"] != site2["IGBP"]
    ):
        pairs.append({
            "SITE_ID_1": site1["SITE_ID"],
            "IGBP_1": site1["IGBP"],
            "IGBP_NAME_1": IGBP_NAMES.get(site1["IGBP"], site1["IGBP"]),
            "LAT_1": site1["LOCATION_LAT"],
            "LON_1": site1["LOCATION_LONG"],
            "ELEV_1": site1["LOCATION_ELEV"],
            "SITE_ID_2": site2["SITE_ID"],
            "IGBP_2": site2["IGBP"],
            "IGBP_NAME_2": IGBP_NAMES.get(site2["IGBP"], site2["IGBP"]),
            "LAT_2": site2["LOCATION_LAT"],
            "LON_2": site2["LOCATION_LONG"],
            "ELEV_2": site2["LOCATION_ELEV"],
            "DISTANCE_KM": distance,
            "ELEVATION_DIFFERENCE_M": elevation_difference,
        })

pair_columns = [
    "SITE_ID_1", "IGBP_1", "IGBP_NAME_1", "LAT_1", "LON_1", "ELEV_1",
    "SITE_ID_2", "IGBP_2", "IGBP_NAME_2", "LAT_2", "LON_2", "ELEV_2",
    "DISTANCE_KM", "ELEVATION_DIFFERENCE_M",
]
pairs = pd.DataFrame(pairs, columns=pair_columns).sort_values("DISTANCE_KM")
pairs, groups = assign_groups(sites, pairs)
pairs.to_csv(OUT_DIR / "site_pairs.csv", index=False)
groups.to_csv(OUT_DIR / "site_pair_groups.csv", index=False)

print(f"Sites checked: {len(sites)}", flush=True)
print(
    f"Pairs within {MAX_DISTANCE_KM} km and {MAX_ELEVATION_DIFFERENCE_M} m "
    f"with different IGBP: {len(pairs)}",
    flush=True,
)
print(f"Connected groups: {groups['GROUP_ID'].nunique()}", flush=True)

# Keep IGBP colors and markers consistent between the two maps.
markers = ["o", "s", "^", "v", "D", "P", "X", "*", "<", ">", "h", "p", "8", "d"]
all_igbp = sorted(sites["IGBP"].unique())
colors = plt.cm.tab20(np.linspace(0, 1, len(all_igbp)))
igbp_colors = dict(zip(all_igbp, colors))
igbp_markers = dict(zip(all_igbp, markers))

plot_sites(
    sites,
    pairs,
    groups,
    OUT_DIR / "site_pairs_map.png",
    f"Cross-IGBP pairs within {MAX_DISTANCE_KM} km and "
    f"{MAX_ELEVATION_DIFFERENCE_M} m elevation",
)

# A second set restricted to 20-60 N and 140-60 W.
north_america_sites = sites[
    sites["LOCATION_LAT"].between(*NORTH_AMERICA_LAT)
    & sites["LOCATION_LONG"].between(*NORTH_AMERICA_LON)
].copy()
north_america_ids = set(north_america_sites["SITE_ID"])
north_america_pairs = pairs[
    pairs["SITE_ID_1"].isin(north_america_ids)
    & pairs["SITE_ID_2"].isin(north_america_ids)
].drop(columns="GROUP_ID").copy()
north_america_pairs, north_america_groups = assign_groups(
    north_america_sites, north_america_pairs
)
north_america_pairs.to_csv(
    OUT_DIR / "site_pairs_north_america.csv", index=False
)
north_america_groups.to_csv(
    OUT_DIR / "site_pair_groups_north_america.csv", index=False
)

plot_north_america_group_detail(
    north_america_groups,
    OUT_DIR / "site_pairs_map_north_america.png",
)

print(
    f"North America: {len(north_america_sites)} sites, "
    f"{len(north_america_pairs)} pairs, "
    f"{north_america_groups['GROUP_ID'].nunique()} groups",
    flush=True,
)

print(f"Results saved to: {OUT_DIR}", flush=True)
