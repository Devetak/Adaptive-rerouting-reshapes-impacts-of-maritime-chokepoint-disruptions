from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

WEB_MERCATOR_LIMIT = 20_037_508.342789244
WORLD_XLIM = (-WEB_MERCATOR_LIMIT, WEB_MERCATOR_LIMIT)
WORLD_YLIM = (-15_000_000, 18_500_000)
MAP_PROJECTIONS = ("web-mercator", "equal-earth", "robinson", "mollweide")
ALTERNATE_MAP_PROJECTIONS = ("equal-earth", "robinson", "mollweide")
MAP_PROJECTION_CRS = {
    "web-mercator": "EPSG:3857",
    "equal-earth": "EPSG:8857",
    "robinson": "ESRI:54030",
    "mollweide": "ESRI:54009",
}


def _marker_sizes(values: pd.Series, scale_max: float) -> pd.Series:
    maximum = max(float(scale_max), 1e-12)
    return 8.0 + (values.fillna(0.0).clip(lower=0.0) / maximum).clip(upper=1.0) * 520.0

def map_projection_crs(projection: str) -> str:
    try:
        return MAP_PROJECTION_CRS[projection]
    except KeyError as exc:
        raise ValueError(f"Unknown map projection: {projection}") from exc

def map_projection_values(projection: str | tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(projection, tuple):
        for value in projection:
            map_projection_crs(value)
        return projection
    if projection == "all":
        return MAP_PROJECTIONS
    if projection == "alternates":
        return ALTERNATE_MAP_PROJECTIONS
    map_projection_crs(projection)
    return (projection,)

def effective_basemap(basemap: bool, projection: str) -> bool:
    map_projection_crs(projection)
    return bool(basemap)

def projected_world_limits(projection: str) -> tuple[tuple[float, float], tuple[float, float]]:
    if projection == "web-mercator":
        return WORLD_XLIM, WORLD_YLIM

    transformer = Transformer.from_crs("EPSG:4326", map_projection_crs(projection), always_xy=True)
    lons = np.linspace(-180.0, 180.0, 361)
    lats = np.linspace(-89.9, 89.9, 181)
    edge_lons = np.concatenate([lons, lons, np.full_like(lats, -180.0), np.full_like(lats, 180.0)])
    edge_lats = np.concatenate([np.full_like(lons, -89.9), np.full_like(lons, 89.9), lats, lats])
    xs, ys = transformer.transform(edge_lons, edge_lats)
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    finite = np.isfinite(xs) & np.isfinite(ys)
    if not finite.any():
        raise ValueError(f"Projection produced no finite world bounds: {projection}")
    x_min, x_max = float(xs[finite].min()), float(xs[finite].max())
    y_min, y_max = float(ys[finite].min()), float(ys[finite].max())
    x_pad = (x_max - x_min) * 0.015
    y_pad = (y_max - y_min) * 0.015
    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)

def plot_maps(
    out_dir: Path,
    port_metrics: pd.DataFrame,
    projections: str | tuple[str, ...] = "web-mercator",
    basemap: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scale_max = float(port_metrics["missed_arrivals"].max())
    vmax = max(float(port_metrics["net_shipping_days_lost"].quantile(0.98)), 1.0)
    for projection in map_projection_values(projections):
        use_basemap = effective_basemap(basemap, projection)
        xlim, ylim = projected_world_limits(projection)
        projection_suffix = "" if projection == "web-mercator" else f"_{projection}"
        for duration, frame in port_metrics.groupby("duration"):
            plot = frame.dropna(subset=["lat", "lon"]).copy()
            plot = plot[plot["missed_arrivals"] > 0].sort_values("missed_arrivals")
            geo = gpd.GeoDataFrame(plot, geometry=gpd.points_from_xy(plot["lon"], plot["lat"]), crs="EPSG:4326")
            geo = geo.to_crs(map_projection_crs(projection))
            fig, ax = plt.subplots(figsize=(15.74, 8.44))
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal", adjustable="box")
            ax.set_axis_off()
            if use_basemap:
                cx.add_basemap(
                    ax,
                    source=cx.providers.CartoDB.PositronNoLabels,
                    zoom=2,
                    attribution=False,
                    crs=map_projection_crs(projection),
                )
            else:
                ax.set_facecolor("#b9dce6")
            scatter = ax.scatter(
                geo.geometry.x,
                geo.geometry.y,
                c=geo["net_shipping_days_lost"].clip(upper=vmax),
                s=_marker_sizes(geo["missed_arrivals"], scale_max),
                cmap=SIGNED_CMAP,
                norm=SIGNED_NORM,
                alpha=0.78,
                linewidths=0.25,
                edgecolors="#222222",
                zorder=3,
            )
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015, location="right")
            if cbar.solids is not None:
                cbar.solids.set_rasterized(False)
                cbar.solids.set_edgecolor("face")
            cbar.set_label("Normalized net shipping-days lost")
            fig.tight_layout()
            fig.savefig(out_dir / f"hormuz_net_loss_{int(duration)}d_map{projection_suffix}.png", dpi=250)
            fig.savefig(out_dir / f"hormuz_net_loss_{int(duration)}d_map{projection_suffix}.pdf")
            plt.close(fig)
