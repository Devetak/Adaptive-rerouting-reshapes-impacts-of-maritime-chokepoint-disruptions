#!/usr/bin/env python3


from __future__ import annotations
MODULE_DESCRIPTION = 'Generate publication figures for the 20-day Malacca disruption analysis.'

import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib-codex"

import contextily as cx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from pyproj import Transformer


PORT_ID_RE = re.compile(r"^port(\d+)$")
PORT_NAME_ID_RE = re.compile(r"_port(\d+)$")
WEB_MERCATOR_LIMIT = 20_037_508.342789244
WORLD_XLIM = (-WEB_MERCATOR_LIMIT, WEB_MERCATOR_LIMIT)
WORLD_YLIM = (-15_000_000, 18_500_000)
MAP_PROJECTIONS = ("web-mercator", "equal-earth", "robinson", "mollweide")
MAP_PROJECTION_CRS = {
    "web-mercator": "EPSG:3857",
    "equal-earth": "EPSG:8857",
    "robinson": "ESRI:54030",
    "mollweide": "ESRI:54009",
}
DEFAULT_MODEL_CACHE = (
    "out_tandem_net_loss_shipping_days/timeseries"
)
DEFAULT_NET_LOSS_METRICS = (
    "out_tandem_net_loss_shipping_days/metrics/ports_net_loss_shipping_days.csv"
)
DEFAULT_NETWORK = "model/data/network.txt"
DEFAULT_MAP_TOP_N = 500
DEFAULT_COLOR_TOP_N = 100
T_CRIT_95_DF19 = 2.093
FONT_SCALE = 3.6
FIGURE_SCALE = 1.55
SCATTER_LEGEND_SCALE = 2.0
SCATTER_AXIS_LABEL_SCALE = 4.0
SCATTER_TEXT_SCALE = 2.0


def fs(size: float) -> float:
    return size * FONT_SCALE


def fs_scatter_legend(size: float) -> float:
    return size * SCATTER_LEGEND_SCALE


def fs_scatter_axis(size: float) -> float:
    return size * SCATTER_AXIS_LABEL_SCALE


def fs_scatter_text(size: float) -> float:
    return size * SCATTER_TEXT_SCALE


def fig_size(width: float, height: float) -> tuple[float, float]:
    return width * FIGURE_SCALE, height * FIGURE_SCALE


plt.rcParams.update(
    {
        "font.size": fs(10),
        "axes.titlesize": fs(12),
        "axes.labelsize": fs(10),
        "xtick.labelsize": fs(9),
        "ytick.labelsize": fs(9),
        "legend.fontsize": fs(8),
        "figure.titlesize": fs(12),
    }
)


@dataclass(frozen=True)
class MapSpec:
    stem: str
    title: str
    color_col: str
    size_col: str
    color_label: str
    size_label: str


@dataclass(frozen=True)
class MapSizeConfig:
    mode: str
    scale_max: float | None
    min_area: float
    max_area: float
    legend_values: list[float] | None


def scenario_display_name(scenario: str) -> str:
    return str(scenario).replace("_", " ").replace("-", " ").title()


def make_map_specs(scenario: str, duration: int) -> list[MapSpec]:
    scenario_name = scenario_display_name(scenario)
    return [
        MapSpec(
            stem="dynamic_slope",
            title=f"Estimated Shipping Days Lost from a {duration}-Day {scenario_name} Disruption: Dynamic Slope",
            color_col="slope_dynamic_pct",
            size_col="slope_dynamic_missed_arrivals",
            color_label="Normalized Net Shipping Days Lost",
            size_label="Missed Arrivals",
        ),
        MapSpec(
            stem=f"dynamic_net_loss_{duration}d",
            title=f"Missed Shipping Arrivals for a {duration}-Day {scenario_name} Disruption",
            color_col="dynamic_net_loss_days",
            size_col="dynamic_net_loss_missed_arrivals",
            color_label="Normalized Net Shipping Days Lost",
            size_label="Ships Missing",
        ),
        MapSpec(
            stem=f"static_loss_{duration}d",
            title=f"Estimated Shipping Days Lost from a {duration}-Day {scenario_name} Disruption: Static {duration}-Day Loss",
            color_col="static_loss_days",
            size_col="static_loss_missed_arrivals",
            color_label="Normalized Static Shipping Days Lost",
            size_label="Missed Arrivals",
        ),
    ]


MAP_SPECS = [
    MapSpec(
        stem="dynamic_slope",
        title="Estimated Shipping Days Lost from a 20-Day Malacca Disruption: Dynamic Slope",
        color_col="slope_dynamic_pct",
        size_col="slope_dynamic_missed_arrivals",
        color_label="Normalized Net Shipping Days Lost",
        size_label="Missed Arrivals",
    ),
    MapSpec(
        stem="dynamic_net_loss_20d",
        title="Missed Shipping Arrivals for a 20-Day Malacca Disruption",
        color_col="dynamic_net_loss_20d_days",
        size_col="dynamic_net_loss_20d_missed_arrivals",
        color_label="Normalized Net Shipping Days Lost",
        size_label="Ships Missing",
    ),
    MapSpec(
        stem="static_loss_20d",
        title="Estimated Shipping Days Lost from a 20-Day Malacca Disruption: Static 20-Day Loss",
        color_col="static_loss_20d_days",
        size_col="static_loss_20d_missed_arrivals",
        color_label="Normalized Static Shipping Days Lost",
        size_label="Missed Arrivals",
    ),
]

CURATED_SCATTER_PORT_IDS = {
    "MALACCA": [1201, 960, 1269, 514, 309, 241, 1188, 474],
    "SUEZ": [1114, 1201, 518, 1265, 31, 908, 57, 744],
    "PANAMA": [481, 812, 101, 2200, 700, 1032, 1057, 183],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=MODULE_DESCRIPTION)
    parser.add_argument("--metrics", default="data/raw/final_malacca_port_dynamic_static.csv")
    parser.add_argument("--model-cache", default=DEFAULT_MODEL_CACHE)
    parser.add_argument(
        "--model-avg-csv",
        default="",
        help="Optional precomputed model-average arrivals CSV with PORT_ID and model_avg_per_day columns.",
    )
    parser.add_argument("--net-loss-metrics", default=DEFAULT_NET_LOSS_METRICS)
    parser.add_argument("--scenario", default="MALACCA")
    parser.add_argument("--duration", type=int, default=20)
    parser.add_argument("--port-db", default="data/raw/metadata/PortWatch_ports_database.csv")
    parser.add_argument("--network", default=DEFAULT_NETWORK)
    parser.add_argument(
        "--exclude-removed-bridges",
        default="",
        help="Optional CSV from repair_tides_network.py; matching ports are excluded from stale cached metrics.",
    )
    parser.add_argument("--out-dir", default="outputs/recovered/malacca_disruption")
    parser.add_argument("--map-top-n", type=int, default=DEFAULT_MAP_TOP_N)
    parser.add_argument("--color-top-n", type=int, default=DEFAULT_COLOR_TOP_N)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--tile-zoom", type=int, default=2)
    parser.add_argument("--no-basemap", action="store_true", help="Skip OpenStreetMap tiles.")
    parser.add_argument(
        "--map-projection",
        default="web-mercator",
        choices=(*MAP_PROJECTIONS, "all"),
        help="Projection for map coordinates. Tile basemaps are only available with web-mercator.",
    )
    return parser.parse_args()


def _parse_port_id(value: object) -> int | None:
    match = PORT_ID_RE.match(str(value))
    if not match:
        return None
    return int(match.group(1))


def load_model_average_arrivals(
    cache_dir: Path,
    scenario: str,
    duration: int,
    model_avg_csv_path: Path | None = None,
) -> tuple[pd.Series, dict[str, object]]:
    if model_avg_csv_path is not None and str(model_avg_csv_path) and model_avg_csv_path.exists():
        table = pd.read_csv(model_avg_csv_path)
        required = {"PORT_ID", "model_avg_per_day"}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"Missing columns in {model_avg_csv_path}: {sorted(missing)}")
        table = table.dropna(subset=["PORT_ID", "model_avg_per_day"]).copy()
        table["PORT_ID"] = table["PORT_ID"].astype(int)
        avg = table.set_index("PORT_ID")["model_avg_per_day"].astype(float)
        avg.name = "model_avg_per_day"
        avg.index.name = "PORT_ID"
        seed_coverage = table.get("seed_coverage")
        qa = {
            "model_avg_source": str(model_avg_csv_path),
            "model_cache_dir": str(cache_dir),
            "model_cache_pattern": "precomputed_csv",
            "model_cache_files": int(seed_coverage.max()) if seed_coverage is not None and len(seed_coverage) else 0,
            "model_avg_ports": len(avg),
            "model_avg_min_seed_coverage": int(seed_coverage.min()) if seed_coverage is not None and len(seed_coverage) else 0,
            "model_avg_max_seed_coverage": int(seed_coverage.max()) if seed_coverage is not None and len(seed_coverage) else 0,
        }
        return avg, qa

    pattern = f"{scenario}_d{duration}_seed*.npz"
    files = sorted(cache_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No model cache files matched {cache_dir / pattern}")

    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for path in files:
        with np.load(path) as data:
            for port_id, avg in zip(data["port_ids"], data["avg_ports"], strict=False):
                value = float(avg)
                if not np.isfinite(value):
                    continue
                pid = int(port_id)
                sums[pid] = sums.get(pid, 0.0) + value
                counts[pid] = counts.get(pid, 0) + 1

    avg = pd.Series({pid: sums[pid] / counts[pid] for pid in sums}, name="model_avg_per_day")
    avg.index.name = "PORT_ID"
    qa = {
        "model_cache_dir": str(cache_dir),
        "model_cache_pattern": pattern,
        "model_cache_files": len(files),
        "model_avg_ports": len(avg),
        "model_avg_min_seed_coverage": min(counts.values()) if counts else 0,
        "model_avg_max_seed_coverage": max(counts.values()) if counts else 0,
    }
    return avg, qa


def load_port_coordinates(path: Path) -> pd.DataFrame:
    ports = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=["portid", "portname", "country", "ISO3", "lat", "lon"],
    )
    ports["PORT_ID"] = ports["portid"].map(_parse_port_id)
    ports = ports.dropna(subset=["PORT_ID", "lat", "lon"]).copy()
    ports["PORT_ID"] = ports["PORT_ID"].astype(int)
    return ports[["PORT_ID", "portname", "country", "ISO3", "lat", "lon"]]


def load_dynamic_net_loss_h0(
    path: Path,
    scenario: str,
    duration: int,
    seed_count: int,
) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "PORT_ID",
                "dynamic_net_loss_std",
                "dynamic_net_loss_t",
                "dynamic_net_loss_reject_h0",
            ]
        )

    metrics = pd.read_csv(path)
    if "PORT_ID" in metrics.columns and "port_id" in metrics.columns:
        metrics = metrics.drop(columns=["PORT_ID"])
    metrics = metrics[
        metrics["scenario"].eq(scenario)
        & metrics["duration"].eq(duration)
    ].copy()
    metrics = metrics.rename(
        columns={
            "port_id": "PORT_ID",
            "net_loss_shipping_days_std": "dynamic_net_loss_std",
        }
    )
    std = metrics["dynamic_net_loss_std"].astype(float)
    mean = metrics["net_loss_shipping_days"].astype(float)
    se = std / math.sqrt(seed_count) if seed_count > 0 else np.nan
    t_stat = mean / se.replace(0.0, np.nan)
    t_stat = t_stat.where(std.ne(0.0), np.where(mean.ne(0.0), np.inf, 0.0))
    metrics["dynamic_net_loss_t"] = t_stat
    metrics["dynamic_net_loss_reject_h0"] = t_stat.abs() > T_CRIT_95_DF19
    return metrics[
        [
            "PORT_ID",
            "dynamic_net_loss_std",
            "dynamic_net_loss_t",
            "dynamic_net_loss_reject_h0",
        ]
    ]


def _port_id_from_network_name(name: str) -> int | None:
    match = PORT_NAME_ID_RE.search(name)
    if not match:
        return None
    return int(match.group(1))


def load_suspicious_bridge_edges(network_path: Path, metrics: pd.DataFrame) -> pd.DataFrame:
    if not network_path.exists():
        return pd.DataFrame(
            columns=["PORT_ID", "PORT_NAME", "edge_from", "edge_to", "distance", "edge_name", "reason"]
        )

    port_ids = set(metrics["PORT_ID"].astype(int))
    port_names_by_id = dict(zip(metrics["PORT_ID"].astype(int), metrics["PORT_NAME"], strict=False))
    rows: list[dict[str, object]] = []
    with network_path.open(encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3 or parts[1] in {"PORT", "GENERIC"}:
                continue
            edge_from, edge_to = parts[0], parts[1]
            edge_name = parts[4] if len(parts) >= 5 else "opensea"
            if edge_name != "opensea":
                continue
            try:
                distance = float(parts[2])
            except ValueError:
                continue
            for endpoint in (edge_from, edge_to):
                port_id = _port_id_from_network_name(endpoint)
                if port_id not in port_ids:
                    continue


                if distance < 100.0:
                    continue
                rows.append(
                    {
                        "PORT_ID": port_id,
                        "PORT_NAME": port_names_by_id.get(port_id, endpoint),
                        "edge_from": edge_from,
                        "edge_to": edge_to,
                        "distance": distance,
                        "edge_name": edge_name,
                        "reason": "long opensea port-generic bridge",
                    }
                )
                break
    return pd.DataFrame(rows).sort_values(["distance", "PORT_ID"], ascending=[False, True])


def build_plot_table(
    metrics_path: Path,
    model_cache_path: Path,
    net_loss_metrics_path: Path,
    port_db_path: Path,
    network_path: Path,
    scenario: str,
    duration: int,
    model_avg_csv_path: Path | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, object], pd.DataFrame]:
    metrics = pd.read_csv(metrics_path)
    dynamic_col = f"TOTAL_DYNAMIC_NET_LOSS_AT_{duration}_DAYS"
    if dynamic_col not in metrics.columns and "TOTAL_DYNAMIC_NET_LOSS_AT_20_DAYS" in metrics.columns:
        dynamic_col = "TOTAL_DYNAMIC_NET_LOSS_AT_20_DAYS"
    metrics = metrics.rename(
        columns={
            "SLOPE_DYNAMIC": "slope_dynamic_pct",
            "SLOPE_STATIC": "slope_static_pct",
            dynamic_col: "dynamic_net_loss_days",
        }
    )
    metrics["PORT_ID"] = metrics["PORT_ID"].astype(int)

    avg_per_day, model_qa = load_model_average_arrivals(model_cache_path, scenario, duration, model_avg_csv_path)
    h0_metrics = load_dynamic_net_loss_h0(
        net_loss_metrics_path,
        scenario,
        duration,
        int(model_qa["model_cache_files"]),
    )
    coords = load_port_coordinates(port_db_path)

    table = (
        metrics.merge(avg_per_day, on="PORT_ID", how="left")
        .merge(h0_metrics, on="PORT_ID", how="left")
        .merge(coords, on="PORT_ID", how="left")
    )
    table["dynamic_net_loss_reject_h0"] = table["dynamic_net_loss_reject_h0"].fillna(False)
    table["static_loss_pct"] = table["slope_static_pct"] * float(duration)
    table["static_loss_days"] = table["static_loss_pct"] / 100.0


    table["slope_dynamic_missed_arrivals"] = table["slope_dynamic_pct"] / 100.0 * table["model_avg_per_day"]
    table["dynamic_net_loss_missed_arrivals"] = (
        table["dynamic_net_loss_days"] * table["model_avg_per_day"]
    )
    table["static_loss_missed_arrivals"] = table["static_loss_pct"] / 100.0 * table["model_avg_per_day"]

    missing_avg = int(table["model_avg_per_day"].isna().sum())
    missing_coords = int(table[["lat", "lon"]].isna().any(axis=1).sum())
    if missing_avg or missing_coords:
        raise ValueError(f"Missing joins: model_avg_per_day={missing_avg}, coordinates={missing_coords}")

    geo = gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table["lon"], table["lat"]), crs="EPSG:4326")
    suspicious_edges = load_suspicious_bridge_edges(network_path, metrics)

    qa = {
        "metrics_rows": len(metrics),
        "plot_rows": len(geo),
        **model_qa,
        "missing_model_avg_per_day": missing_avg,
        "missing_coordinates": missing_coords,
        "dynamic_net_loss_h0_source": str(net_loss_metrics_path),
        "dynamic_net_loss_h0_t_critical": T_CRIT_95_DF19,
        "dynamic_net_loss_h0_rejected_ports": int(table["dynamic_net_loss_reject_h0"].sum()),
        "suspicious_bridge_edges": len(suspicious_edges),
        "scenario": scenario,
        "duration": duration,
    }
    return geo, qa, suspicious_edges


def signed_loss_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "loss_gain",
        ["#2166ac", "#92c5de", "#f7f7f7", "#fdb863", "#e08214"],
        N=256,
    )


def positive_loss_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "positive_loss",
        ["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"],
        N=256,
    )


def symmetric_norm(values: pd.Series) -> TwoSlopeNorm:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    vmax = float(np.nanpercentile(np.abs(finite), 98)) if finite.size else 1.0
    vmax = max(vmax, 1e-9)
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def one_sided_norm(values: pd.Series, cap_values: pd.Series | None = None) -> Normalize:
    source = cap_values if cap_values is not None else values
    finite = source.replace([np.inf, -np.inf], np.nan).dropna()
    finite = finite[finite > 0].to_numpy(dtype=float)
    vmax = float(np.nanmax(finite)) if finite.size else 1.0
    vmax = max(vmax, 1e-9)
    return Normalize(vmin=0.0, vmax=vmax, clip=True)


def signed_capped_norm(values: pd.Series, cap_values: pd.Series | None = None) -> Normalize:
    source = cap_values if cap_values is not None else values
    finite = source.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    negative = finite[finite < 0]
    positive = finite[finite > 0]
    if negative.size and positive.size:
        return TwoSlopeNorm(vmin=float(np.nanmin(negative)), vcenter=0.0, vmax=float(np.nanmax(positive)))
    return one_sided_norm(values, cap_values)


def shared_symmetric_norm(gdf: gpd.GeoDataFrame, specs: list[MapSpec]) -> TwoSlopeNorm:
    values = pd.concat([gdf[spec.color_col] for spec in specs]).replace([np.inf, -np.inf], np.nan).dropna()
    vmax = float(np.nanpercentile(np.abs(values.to_numpy(dtype=float)), 98)) if len(values) else 1.0
    vmax = max(vmax, 1e-9)
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def shared_size_max(gdf: gpd.GeoDataFrame, specs: list[MapSpec], mode: str) -> float:
    values = pd.concat([gdf[spec.size_col].abs() for spec in specs]).fillna(0.0)
    scaled = np.sqrt(values) if mode == "sqrt" else values
    maximum = float(scaled.max())
    return max(maximum, 1e-12)


def marker_sizes(
    values: pd.Series,
    mode: str,
    min_area: float = 10.0,
    max_area: float = 1500.0,
    scale_max: float | None = None,
) -> pd.Series:
    magnitude = values.abs().fillna(0.0).astype(float)
    if mode == "sqrt":
        scaled = np.sqrt(magnitude)
    elif mode == "raw":
        scaled = magnitude
    else:
        raise ValueError(f"Unknown size mode: {mode}")

    maximum = float(scale_max) if scale_max is not None else float(scaled.max())
    if maximum <= 0:
        return pd.Series(np.full(len(values), min_area), index=values.index)
    return min_area + (scaled / maximum) * (max_area - min_area)


def map_subset(gdf: gpd.GeoDataFrame, spec: MapSpec, top_n: int | None) -> gpd.GeoDataFrame:
    subset = gdf[gdf[spec.size_col].abs() > 0].copy()
    if top_n and top_n > 0 and len(subset) > top_n:
        subset = subset.assign(_size_abs=subset[spec.size_col].abs()).nlargest(top_n, "_size_abs").drop(columns="_size_abs")
    return subset


def color_cap_values(gdf: gpd.GeoDataFrame, spec: MapSpec, top_n: int | None) -> pd.Series:
    subset = gdf[gdf["model_avg_per_day"] > 0].copy()
    if top_n and top_n > 0 and len(subset) > top_n:
        subset = subset.nlargest(top_n, "model_avg_per_day").copy()
    return subset[spec.color_col]


def map_size_config(spec: MapSpec, size_mode: str, fallback_scale_max: float | None = None) -> MapSizeConfig:
    if size_mode == "raw" and spec.stem == "dynamic_slope":
        return MapSizeConfig(size_mode, 5.0, 8.0, 1200.0, [0.5, 1.0, 5.0])
    if size_mode == "raw" and spec.stem.startswith("dynamic_net_loss_"):
        return MapSizeConfig(size_mode, 100.0, 8.0, 1873.469387755102, [20.0, 50.0, 100.0])
    if size_mode == "raw":
        return MapSizeConfig(size_mode, 100.0, 8.0, 1200.0, [20.0, 50.0, 100.0])
    return MapSizeConfig(size_mode, fallback_scale_max, 10.0, 1500.0, None)


def has_both_signs(values: pd.Series) -> bool:
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    return bool((finite < 0).any() and (finite > 0).any())


def map_projection_crs(projection: str) -> str:
    try:
        return MAP_PROJECTION_CRS[projection]
    except KeyError as exc:
        raise ValueError(f"Unknown map projection: {projection}") from exc


def effective_basemap(basemap: bool, projection: str) -> bool:
    map_projection_crs(projection)
    return bool(basemap)


def map_projection_values(projection: str) -> tuple[str, ...]:
    if projection == "all":
        return MAP_PROJECTIONS
    map_projection_crs(projection)
    return (projection,)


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


def projected_map_frame(gdf: gpd.GeoDataFrame, projection: str) -> gpd.GeoDataFrame:
    return gdf.to_crs(map_projection_crs(projection))


def _legend_values(values: pd.Series) -> list[float]:
    magnitude = values.abs().replace([np.inf, -np.inf], np.nan).dropna()
    positive = magnitude[magnitude > 0]
    if positive.empty:
        return [0.0]
    candidates = [np.nanpercentile(positive, 90), np.nanpercentile(positive, 99), positive.max()]
    rounded: list[float] = []
    for value in candidates:
        if value <= 0:
            continue
        rounded_value = float(value) if value == positive.max() else _nice_number(float(value))
        if not rounded or not math.isclose(rounded[-1], rounded_value):
            rounded.append(rounded_value)
    return rounded[-3:]


def _nice_number(value: float) -> float:
    if value == 0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    fraction = value / (10**exponent)
    if fraction < 1.5:
        nice = 1.0
    elif fraction < 3.5:
        nice = 2.0
    elif fraction < 7.5:
        nice = 5.0
    else:
        nice = 10.0
    return nice * (10**exponent)


def format_loss(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def add_size_legend(
    ax: plt.Axes,
    values: pd.Series,
    mode: str,
    label: str,
    scale_max: float | None = None,
    min_area: float = 10.0,
    max_area: float = 1500.0,
    legend_values: list[float] | None = None,
    box: list[float] | None = None,
    title_font_size: float = 6.8,
    label_font_size: float = 6.4,
    label_x: float = 0.82,
    max_radius: float = 0.28,
    separate_bubbles: bool = False,
) -> None:
    size_values = legend_values or _legend_values(values)
    if not size_values:
        return

    sorted_values = sorted((float(value) for value in size_values), reverse=True)
    max_value = max(float(scale_max or max(sorted_values)), 1e-12)

    legend_ax = ax.inset_axes(box or [0.035, 0.075, 0.16, 0.19], zorder=8)
    legend_ax.set_xlim(0.0, 1.55)
    legend_ax.set_ylim(0.0, 1.25)
    legend_ax.set_aspect("equal")
    legend_ax.axis("off")
    legend_ax.text(
        0.0,
        1.12,
        label,
        ha="left",
        va="top",
        fontsize=fs(title_font_size),
        fontweight="semibold",
        color="#222222",
    )

    x0 = 0.34
    y0 = 0.34
    previous_label_y: float | None = None
    legend_areas = marker_sizes(
        pd.Series(sorted_values),
        mode,
        min_area=min_area,
        max_area=max_area,
        scale_max=scale_max,
    )
    if separate_bubbles:
        y_positions = np.linspace(0.74, 0.28, len(sorted_values))
        legend_ax.scatter(
            [x0] * len(sorted_values),
            y_positions,
            s=legend_areas,
            marker="o",
            facecolors="#bdbdbd",
            edgecolors="#777777",
            linewidths=0.8,
            alpha=0.58,
        )
        for value, y_pos in zip(sorted_values, y_positions, strict=False):
            legend_ax.text(
                label_x,
                y_pos,
                format_loss(value),
                ha="left",
                va="center",
                fontsize=fs(label_font_size),
                color="#222222",
            )
        return

    centers_y: list[float] = []
    label_positions: list[float] = []
    for value in sorted_values:
        radius = max_radius * math.sqrt(min(value, max_value) / max_value)
        natural_label_y = y0 + radius
        label_y = (
            natural_label_y
            if previous_label_y is None
            else min(natural_label_y, previous_label_y - 0.14)
        )
        centers_y.append(y0)
        label_positions.append(label_y)
        previous_label_y = label_y

    legend_ax.scatter(
        [x0] * len(sorted_values),
        centers_y,
        s=legend_areas,
        marker="o",
        facecolors="#bdbdbd",
        edgecolors="#777777",
        linewidths=0.8,
        alpha=0.58,
    )
    for value, label_y in zip(sorted_values, label_positions):
        legend_ax.text(
            label_x,
            label_y,
            format_loss(value),
            ha="left",
            va="center",
            fontsize=fs(label_font_size),
            color="#222222",
        )


def plot_map(
    gdf: gpd.GeoDataFrame,
    spec: MapSpec,
    out_dir: Path,
    size_mode: str,
    dpi: int,
    tile_zoom: int,
    basemap: bool,
    color_norm: Normalize,
    size_scale_max: float,
    cmap: LinearSegmentedColormap,
    scenario: str = "MALACCA",
    projection: str = "web-mercator",
) -> None:
    projected_gdf = projected_map_frame(gdf, projection)
    use_basemap = effective_basemap(basemap, projection)
    fig, ax = plt.subplots(figsize=fig_size(15.74, 8.44))
    xlim, ylim = projected_world_limits(projection)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    if use_basemap:
        cx.add_basemap(
            ax,
            source=cx.providers.CartoDB.PositronNoLabels,
            zoom=tile_zoom,
            attribution=False,
            crs=map_projection_crs(projection),
        )
    else:
        ax.set_facecolor("#b9dce6")

    size_config = map_size_config(spec, size_mode, size_scale_max)
    plot_df = projected_gdf.assign(
        _marker_size=marker_sizes(
            gdf[spec.size_col],
            size_config.mode,
            min_area=size_config.min_area,
            max_area=size_config.max_area,
            scale_max=size_config.scale_max,
        )
    )
    plot_df = plot_df.sort_values("_marker_size", ascending=True)
    sizes = plot_df["_marker_size"]
    color_values = plot_df[spec.color_col]
    if getattr(color_norm, "vmin", None) is not None and getattr(color_norm, "vmax", None) is not None:
        color_values = color_values.clip(lower=color_norm.vmin, upper=color_norm.vmax)
    scatter = ax.scatter(
        plot_df.geometry.x,
        plot_df.geometry.y,
        c=color_values,
        s=sizes,
        cmap=cmap,
        norm=color_norm,
        alpha=0.82,
        linewidths=0.35,
        edgecolors="#222222",
        zorder=3,
    )

    cbar = fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.015, location="right")
    if cbar.solids is not None:
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
    cbar.set_label(spec.color_label, fontsize=fs(10))
    cbar.ax.tick_params(labelsize=fs(9))
    compact_panama_dynamic_legend = (
        str(scenario).upper().replace("-", "_") == "PANAMA"
        and spec.stem.startswith("dynamic_net_loss_")
    )
    add_size_legend(
        ax,
        gdf[spec.size_col],
        size_config.mode,
        spec.size_label,
        scale_max=size_config.scale_max,
        min_area=size_config.min_area,
        max_area=900.0 if compact_panama_dynamic_legend else size_config.max_area,
        legend_values=size_config.legend_values,
        box=[0.035, 0.13, 0.135, 0.145] if compact_panama_dynamic_legend else None,
        title_font_size=5.9 if compact_panama_dynamic_legend else 6.8,
        label_font_size=5.8 if compact_panama_dynamic_legend else 6.4,
        label_x=0.68 if compact_panama_dynamic_legend else 0.82,
        max_radius=0.21 if compact_panama_dynamic_legend else 0.28,
        separate_bubbles=compact_panama_dynamic_legend,
    )
    fig.tight_layout()
    projection_suffix = "" if projection == "web-mercator" else f"_{projection}"
    for suffix in ("png", "pdf"):
        fig.savefig(
            out_dir / f"{spec.stem}_{size_mode}_size{projection_suffix}.{suffix}",
            dpi=dpi if suffix == "png" else None,
        )
    plt.close(fig)


def _scatter_sizes(missed_arrivals: pd.Series) -> pd.Series:
    return marker_sizes(missed_arrivals, "sqrt", min_area=12.0, max_area=600.0)


COUNTRY_LABELS = {
    "Brunei Darussalam": "Brunei",
    "Korea": "South Korea",
    "Northern Mariana Islands": "N. Mariana Islands",
}


def port_label(row: pd.Series) -> str:
    name = str(row.get("portname") or row.get("PORT_NAME") or "").replace("_", " ").strip()
    country = str(row.get("country") or "").strip()
    country = COUNTRY_LABELS.get(country, country)
    if country and country.lower() != "nan" and country.casefold() != name.casefold():
        return f"{name}, {country}"
    return name


LABEL_OFFSETS = {
    "Port Klang": (14, -6, "left", "top"),
    "Port Dickson": (12, -4, "left", "top"),
    "Pelabuhan Sungai Udang": (12, -18, "left", "top"),
    "Sungai Pakning": (12, -18, "left", "top"),
    "Lumut": (8, 10, "left", "bottom"),
    "Singapore": (-32, 16, "right", "bottom"),
    "Rotterdam": (10, 10, "left", "bottom"),
    "Shanghai (Pudong)": (10, -8, "left", "top"),
    "Busan": (10, -10, "left", "top"),
    "Amurang": (10, -8, "left", "top"),
    "Pomalaa": (10, -8, "left", "top"),
    "Tanjung Priok": (10, 8, "left", "bottom"),
    "Shanghai (Pudong)": (10, -8, "left", "top"),
    "Hong Kong": (10, -8, "left", "top"),
    "Busan": (10, -8, "left", "top"),
    "Yangon": (10, -8, "left", "top"),
}

LINEAR_LABEL_OFFSETS = {
    "Singapore": (-44, 12, "right", "bottom"),
    "Port Klang": (16, -2, "left", "center"),
    "Port Dickson": (-26, -8, "right", "top"),
    "Sungai Pakning": (-24, -16, "right", "top"),
    "Lumut": (12, 10, "left", "bottom"),
    "Amurang": (12, -10, "left", "top"),
    "Pomalaa": (-52, 12, "right", "bottom"),
}

PANAMA_ARRIVAL_LABEL_OFFSETS = {
    "Taboguilla": (36, -24, "left", "top"),
    "Houston": (-20, -14, "right", "top"),
    "New Orleans": (-18, -12, "right", "top"),
    "Rotterdam": (-42, 40, "right", "bottom"),
    "Singapore": (-12, 18, "right", "bottom"),
    "Shanghai (Pudong)": (-8, 58, "right", "bottom"),
}


def selected_scatter_point_indices(
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    scenario: str = "MALACCA",
) -> list[int]:
    return selected_scatter_point_indices_for_scenario(plot_df, x_col, y_col, scenario)


def selected_scatter_point_indices_for_scenario(
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    scenario: str,
) -> list[int]:
    scenario_key = str(scenario).upper().replace("-", "_")
    port_ids = CURATED_SCATTER_PORT_IDS.get(scenario_key)
    if port_ids is not None and "PORT_ID" in plot_df.columns:
        selected: list[int] = []
        for port_id in port_ids:
            matches = plot_df[plot_df["PORT_ID"].astype(int).eq(port_id)]
            if matches.empty:
                continue
            idx = matches.assign(_effect=matches[[x_col, y_col]].abs().max(axis=1)).nlargest(1, "_effect").index[0]
            selected.append(idx)
        return selected

    preferred_ports = [
        "Singapore",
        "Port Klang",
        "Port Dickson",
        "Sungai Pakning",
        "Lumut",
        "Amurang",
        "Pomalaa",
    ]
    selected: list[int] = []
    seen_names: set[str] = set()
    for port in preferred_ports:
        matches = plot_df[plot_df["portname"].eq(port)]
        if matches.empty or port in seen_names:
            continue
        seen_names.add(port)

        idx = matches.assign(_effect=matches[[x_col, y_col]].max(axis=1)).nlargest(1, "_effect").index[0]
        selected.append(idx)
    return selected


def loglog_scatter_subset(plot_df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    return plot_df[(plot_df[x_col] > 0) & (plot_df[y_col] > 0)].copy()


def highlight_scatter_points(
    ax: plt.Axes,
    plot_df: gpd.GeoDataFrame,
    x_col: str,
    y_col: str,
    scale: str,
    scenario: str = "MALACCA",
    selection_df: pd.DataFrame | None = None,
) -> None:
    selected = selected_scatter_point_indices(
        selection_df if selection_df is not None else plot_df,
        x_col,
        y_col,
        scenario,
    )

    for idx in selected:
        row = plot_df.loc[idx]
        x_lo, x_hi = ax.get_xlim()
        y_lo, y_hi = ax.get_ylim()
        if scale == "linear" and not (x_lo <= row[x_col] <= x_hi and y_lo <= row[y_col] <= y_hi):
            continue
        ax.scatter(
            [row[x_col]],
            [row[y_col]],
            s=58,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.8,
            zorder=4,
        )
        port_name = str(row.get("portname") or "").strip()
        if scale == "linear":
            offset = LINEAR_LABEL_OFFSETS.get(port_name, LABEL_OFFSETS.get(port_name, (8, -10, "left", "top")))
        else:
            offset = LABEL_OFFSETS.get(port_name, (8, -10, "left", "top"))
        if scale == "linear" and port_name == "Rotterdam":
            offset = (22, 34, "left", "bottom")
        ax.annotate(
            port_label(row),
            xy=(row[x_col], row[y_col]),
            xytext=offset[:2],
            textcoords="offset points",
            fontsize=fs_scatter_text(7.2),
            color="#1e1e1e",
            ha=offset[2],
            va=offset[3],
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.45, "alpha": 0.7},
            zorder=5,
        )


def add_parity_line(ax: plt.Axes, x: pd.Series, y: pd.Series, scale: str) -> None:
    if scale == "loglog":
        values = pd.concat([x[x > 0], y[y > 0]])
        lo = float(values.min())
        hi = float(values.max())
    else:
        values = pd.concat([x, y]).replace([np.inf, -np.inf], np.nan).dropna()
        lo = float(values.min())
        hi = float(values.max())
        lo = min(lo, 0.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        return
    ax.plot([lo, hi], [lo, hi], color="#222222", linestyle="--", linewidth=1.0, alpha=0.75, label="Equal losses")


def add_visible_parity_line(ax: plt.Axes, label: str = "Equal missed arrivals") -> None:
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    lo = max(min(x_lo, x_hi), min(y_lo, y_hi))
    hi = min(max(x_lo, x_hi), max(y_lo, y_hi))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        return
    ax.plot([lo, hi], [lo, hi], color="#222222", linestyle="--", linewidth=1.1, alpha=0.8, label=label, zorder=2)


def set_equal_scatter_limits(ax: plt.Axes, x: pd.Series, y: pd.Series, scale: str) -> None:
    if scale == "loglog":
        x_values = x[x > 0].replace([np.inf, -np.inf], np.nan).dropna()
        y_values = y[y > 0].replace([np.inf, -np.inf], np.nan).dropna()
        if x_values.empty or y_values.empty:
            return

        def log_limits(values: pd.Series) -> tuple[float, float]:
            lo = 10 ** math.floor(math.log10(float(values.min())))
            hi = 10 ** math.ceil(math.log10(float(values.max())))
            return lo, hi

        ax.set_xlim(*log_limits(x_values))
        ax.set_ylim(*log_limits(y_values))
    else:
        x_values = x.replace([np.inf, -np.inf], np.nan).dropna()
        y_values = y.replace([np.inf, -np.inf], np.nan).dropna()
        if x_values.empty or y_values.empty:
            return

        def padded_limits(values: pd.Series) -> tuple[float, float]:
            lo = min(float(values.min()), 0.0)
            hi = max(float(values.max()), 0.0)
            pad = max((hi - lo) * 0.08, 1e-9)
            return lo - pad, hi + pad

        ax.set_xlim(*padded_limits(x_values))
        y_hi = max(float(y_values.max()), 0.0)
        ax.set_ylim(0.0, y_hi * 1.08 if y_hi > 0 else 1.0)


def add_loglog_inset(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    marker_size: float,
    bounds: list[float] | None = None,
    min_log: float | None = None,
    title: str = "log-log",
) -> None:
    inset_df = plot_df[(plot_df[x_col] > 0) & (plot_df[y_col] > 0)].copy()
    if inset_df.empty:
        return

    inset = ax.inset_axes(bounds or [0.47, 0.43, 0.49, 0.43], zorder=7)
    inset.set_facecolor((1.0, 1.0, 1.0, 0.94))
    for spine in inset.spines.values():
        spine.set_edgecolor("#777777")
        spine.set_linewidth(0.7)

    static_larger = inset_df[y_col] >= inset_df[x_col]
    groups = [
        (static_larger, "#2166ac", "#174a7e"),
        (~static_larger, "#e08214", "#a85e0a"),
    ]
    for mask, face, edge in groups:
        if not mask.any():
            continue
        inset.scatter(
            inset_df.loc[mask, x_col],
            inset_df.loc[mask, y_col],
            s=marker_size,
            color=face,
            alpha=0.48,
            edgecolors=edge,
            linewidths=0.22,
            zorder=3,
        )

    inset.set_xscale("log")
    inset.set_yscale("log")
    set_equal_scatter_limits(inset, inset_df[x_col], inset_df[y_col], "loglog")
    if min_log is not None:
        x_lo, x_hi = inset.get_xlim()
        y_lo, y_hi = inset.get_ylim()
        inset.set_xlim(max(x_lo, min_log), x_hi)
        inset.set_ylim(max(y_lo, min_log), y_hi)
    add_visible_parity_line(inset, label="Equal loss")
    inset.grid(True, alpha=0.22, linewidth=0.55)
    inset.tick_params(axis="both", which="major", labelsize=fs_scatter_text(6.2), pad=1.5)
    inset.tick_params(axis="both", which="minor", length=2.0)
    inset.set_title(title, fontsize=fs_scatter_text(7.4), pad=2.0)


def set_linear_focus_limits(
    ax: plt.Axes,
    plot_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    scenario: str = "MALACCA",
) -> None:
    positive_df = loglog_scatter_subset(plot_df, x_col, y_col)
    low_static = positive_df.nsmallest(5, y_col)
    named = positive_df.loc[selected_scatter_point_indices(positive_df, x_col, y_col, scenario)]
    focus = pd.concat([named, low_static], ignore_index=True)
    if focus.empty:
        set_equal_scatter_limits(ax, plot_df[x_col], plot_df[y_col], "linear")
        return

    x_values = focus[x_col].replace([np.inf, -np.inf], np.nan).dropna()
    y_values = focus[y_col].replace([np.inf, -np.inf], np.nan).dropna()
    if x_values.empty or y_values.empty:
        set_equal_scatter_limits(ax, plot_df[x_col], plot_df[y_col], "linear")
        return

    x_lo = 0.0
    x_focus_hi = float(positive_df[x_col].quantile(0.95)) * 1.2
    x_hi = max(min(x_focus_hi, 12.0), 8.0)
    y_hi = max(float(y_values.max()) * 1.12, 1.0)
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(0.0, y_hi)


def plot_scatter(
    gdf: gpd.GeoDataFrame,
    out_dir: Path,
    dpi: int,
    duration: int,
    scenario: str,
    scale: str = "symlog",
) -> None:
    x_col = "dynamic_net_loss_days"
    y_col = "static_loss_days"
    x = gdf[x_col]
    y = gdf[y_col]
    plot_df = gdf.copy()
    if scale in {"linear", "loglog"}:
        plot_df = plot_df[(x > 0) & (y > 0)].copy()
    x = plot_df[x_col]
    y = plot_df[y_col]

    fig_height = 7.0 if scale == "linear" else 6.4
    fig, ax = plt.subplots(figsize=fig_size(9.4, fig_height))
    if scale == "loglog":
        static_larger = y >= x
        groups = [
            (static_larger, "Static loss larger", "#2166ac", "#174a7e"),
            (~static_larger, "Dynamic loss larger", "#e08214", "#a85e0a"),
        ]
    elif scale == "linear":
        static_larger = y >= x
        groups = [
            (static_larger, "Static loss larger", "#2166ac", "#174a7e"),
            (~static_larger, "Dynamic loss larger", "#e08214", "#a85e0a"),
        ]
    else:
        groups = [
            (pd.Series(True, index=x.index), "Dynamic loss/no change", "#4a6f91", "#1f2f3d"),
        ]
    for mask, label, face, edge in groups:
        if not mask.any():
            continue
        ax.scatter(
            x[mask],
            y[mask],
            s=28.0,
            color=face,
            alpha=0.52,
            edgecolors=edge,
            linewidths=0.3,
            label=label,
        )
    if scale == "loglog":
        add_parity_line(ax, x, y, scale)
        ax.set_xscale("log")
        ax.set_yscale("log")
    elif scale == "symlog":
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.axvline(0, color="#8f8f8f", linewidth=0.8)
        ax.axhline(0, color="#8f8f8f", linewidth=0.8)
    elif scale == "linear":
        ax.axvline(0, color="#8f8f8f", linewidth=0.8)
        ax.axhline(0, color="#8f8f8f", linewidth=0.8)
    else:
        raise ValueError(f"Unknown scatter scale: {scale}")
    if scale == "linear":
        set_linear_focus_limits(ax, plot_df, x_col, y_col, scenario)
        ax.margins(x=0, y=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: "" if math.isclose(value, 0.0) else f"{value:g}"))
    else:
        set_equal_scatter_limits(ax, x, y, scale)

    if scale == "loglog":
        xlabel = f"Dynamic net loss over {duration} days,\ndays of normal port traffic"
    else:
        xlabel = f"Dynamic net loss over {duration} days,\ndays of normal port traffic"
    ax.set_xlabel(xlabel, fontsize=fs_scatter_axis(10))
    ax.set_ylabel(f"Static loss over {duration} days,\ndays of normal port traffic", fontsize=fs_scatter_axis(10))
    ax.grid(True, alpha=0.25)
    selection_df = loglog_scatter_subset(plot_df, x_col, y_col) if scale == "linear" else None
    highlight_scatter_points(ax, plot_df, x_col, y_col, scale, scenario, selection_df=selection_df)
    if scale == "linear":
        inset_bounds = [0.70, 0.55, 0.22, 0.19] if str(scenario).upper().replace("-", "_") == "PANAMA" else None
        add_loglog_inset(ax, plot_df, x_col, y_col, marker_size=8.0 if inset_bounds else 20.0, bounds=inset_bounds)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#c7c7c7",
        fontsize=fs_scatter_legend(8),
        borderpad=0.6,
        handletextpad=0.5,
    )
    fig.tight_layout()
    stems = {
        "loglog": "dynamic_vs_static_sdl_loglog",
        "symlog": "dynamic_vs_static_sdl",
        "linear": "dynamic_vs_static_sdl_linear",
    }
    stem = stems[scale]
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def top_effect_ports(gdf: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return (
        gdf.assign(
            _max_abs_effect=gdf[
                ["dynamic_net_loss_missed_arrivals", "static_loss_missed_arrivals"]
            ]
            .abs()
            .max(axis=1)
        )
        .nlargest(n, "_max_abs_effect")
        .drop(columns="_max_abs_effect")
    )


def plot_all_arrival_scatter(
    gdf: pd.DataFrame,
    out_dir: Path,
    dpi: int,
    scenario: str,
    loglog: bool = False,
) -> None:
    x_col = "dynamic_net_loss_missed_arrivals"
    y_col = "static_loss_missed_arrivals"
    plot_df = gdf[(gdf[x_col] > 0) & (gdf[y_col] > 0)].copy()
    scenario_key = str(scenario).upper().replace("-", "_")
    panama_linear = scenario_key == "PANAMA" and not loglog
    x_plot_col = "_dynamic_arrivals_plot"
    y_plot_col = "_static_arrivals_plot"
    if panama_linear:
        plot_df[x_plot_col] = plot_df[x_col].clip(upper=100.0)
        plot_df[y_plot_col] = plot_df[y_col].clip(upper=100.0)
    else:
        x_plot_col = x_col
        y_plot_col = y_col

    fig, ax = plt.subplots(figsize=fig_size(9.4, 6.4))
    static_larger = plot_df[y_col] >= plot_df[x_col]
    groups = [
        (static_larger, "Higher loss in benchmark", "#2166ac", "#174a7e"),
        (~static_larger, "Higher loss in simulation", "#e08214", "#a85e0a"),
    ]
    for mask, label, face, edge in groups:
        if not mask.any():
            continue
        ax.scatter(
            plot_df.loc[mask, x_plot_col],
            plot_df.loc[mask, y_plot_col],
            s=28.0,
            color=face,
            alpha=0.52,
            edgecolors=edge,
            linewidths=0.3,
            label=label,
            zorder=3,
        )

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        set_equal_scatter_limits(ax, plot_df[x_plot_col], plot_df[y_plot_col], "loglog")
    else:
        ax.axvline(0, color="#8f8f8f", linewidth=0.8)
        ax.axhline(0, color="#8f8f8f", linewidth=0.8)
        if str(scenario).upper().replace("-", "_") == "PANAMA":
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(0.0, 100.0)
        else:
            x_hi = max(float(plot_df[x_plot_col].max()) * 1.03, 1.0)
            y_hi = max(float(plot_df[y_plot_col].max()) * 1.08, 1.0)
            ax.set_xlim(0.0, x_hi)
            ax.set_ylim(0.0, y_hi)
        ax.margins(x=0, y=0)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: "" if math.isclose(value, 0.0) else f"{value:g}"))
    add_visible_parity_line(ax, label="Equal losses")

    selected_indices = selected_scatter_point_indices(plot_df, x_col, y_col, scenario)
    if panama_linear:
        for idx in plot_df.nlargest(3, x_col).index:
            if idx not in selected_indices:
                selected_indices.append(idx)

    for idx in selected_indices:
        row = plot_df.loc[idx]
        port = str(row.get("portname") or "")
        if not port:
            continue
        highlight_edge = "#2166ac" if row[y_col] >= row[x_col] else "#e08214"
        ax.scatter(
            [row[x_plot_col]],
            [row[y_plot_col]],
            s=58,
            facecolors="none",
            edgecolors=highlight_edge,
            linewidths=1.1,
            zorder=4,
        )
        if panama_linear:
            offset = PANAMA_ARRIVAL_LABEL_OFFSETS.get(port, LABEL_OFFSETS.get(port, (8, -10, "left", "top")))
        else:
            offset = LABEL_OFFSETS.get(port, (8, -10, "left", "top"))
        ax.annotate(
            port_label(row),
            xy=(row[x_plot_col], row[y_plot_col]),
            xytext=offset[:2],
            textcoords="offset points",
            fontsize=fs_scatter_text(7.2),
            color="#1e1e1e",
            ha=offset[2],
            va=offset[3],
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.45, "alpha": 0.7},
            zorder=5,
        )

    ax.set_xlabel("Dynamic missed port calls", fontsize=fs_scatter_axis(10))
    ax.set_ylabel("Static missed port calls", fontsize=fs_scatter_axis(10))
    ax.grid(True, alpha=0.25)
    if not loglog:
        panama_inset = scenario_key == "PANAMA"
        add_loglog_inset(
            ax,
            plot_df,
            x_col,
            y_col,
            marker_size=14.0 if panama_inset else 20.0,
            bounds=[0.73, 0.62, 0.23, 0.25] if panama_inset else None,
            min_log=1e-1 if panama_inset else None,
            title="log-log",
        )
    fig.tight_layout()
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.15),
        ncol=3, frameon=False, fontsize=25, markerscale=2.3,
        handlelength=1.5, handletextpad=0.5, columnspacing=1.2,
        borderaxespad=0, labelspacing=0.35,
    )
    stem = "dynamic_vs_static_arrivals_all_loglog" if loglog else "dynamic_vs_static_arrivals_all"
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plot_h0_loss_scatter(
    gdf: pd.DataFrame,
    out_dir: Path,
    dpi: int,
    duration: int,
    scenario: str,
    kind: str,
) -> None:
    plot_df = gdf.loc[gdf["dynamic_net_loss_reject_h0"]].copy()
    if plot_df.empty:
        return

    if kind == "per_day":
        x_col = "_dynamic_loss_per_day"
        y_col = "_static_loss_per_day"
        plot_df[x_col] = plot_df["dynamic_net_loss_days"] / duration
        plot_df[y_col] = plot_df["static_loss_days"] / duration
        xlabel = "Dynamic Loss Per Day,\ndays of normal port traffic"
        ylabel = "Static Loss Per Day,\ndays of normal port traffic"
        stem = "dynamic_vs_static_loss_per_day_h0_dynamic"
    elif kind == "slope":
        x_col = "_dynamic_loss_slope"
        y_col = "_static_loss_slope"
        plot_df[x_col] = plot_df["slope_dynamic_pct"] / 100.0
        plot_df[y_col] = plot_df["slope_static_pct"] / 100.0
        xlabel = "Dynamic Loss Slope,\ndays of normal port traffic per day"
        ylabel = "Static Loss Slope,\ndays of normal port traffic per day"
        stem = "dynamic_vs_static_loss_slope_h0_dynamic"
    else:
        raise ValueError(f"Unknown H0 loss scatter kind: {kind}")

    fig, ax = plt.subplots(figsize=fig_size(9.4, 6.4))
    static_larger = plot_df[y_col] >= plot_df[x_col]
    groups = [
        (static_larger, "More static missed ships", "#2166ac", "#174a7e"),
        (~static_larger, "More dynamic missed ships", "#e08214", "#a85e0a"),
    ]
    for mask, label, face, edge in groups:
        if not mask.any():
            continue
        ax.scatter(
            plot_df.loc[mask, x_col],
            plot_df.loc[mask, y_col],
            s=32.0,
            color=face,
            alpha=0.55,
            edgecolors=edge,
            linewidths=0.3,
            label=label,
            zorder=3,
        )

    ax.axvline(0, color="#8f8f8f", linewidth=0.8)
    ax.axhline(0, color="#8f8f8f", linewidth=0.8)
    set_equal_scatter_limits(ax, plot_df[x_col], plot_df[y_col], "linear")
    add_visible_parity_line(ax, label="Equal loss")

    for idx in selected_scatter_point_indices(plot_df, x_col, y_col, scenario):
        row = plot_df.loc[idx]
        port = str(row.get("portname") or "")
        highlight_edge = "#2166ac" if row[y_col] >= row[x_col] else "#e08214"
        ax.scatter(
            [row[x_col]],
            [row[y_col]],
            s=64,
            facecolors="none",
            edgecolors=highlight_edge,
            linewidths=1.1,
            zorder=4,
        )
        offset = LABEL_OFFSETS.get(port, (8, -10, "left", "top"))
        ax.annotate(
            port_label(row),
            xy=(row[x_col], row[y_col]),
            xytext=offset[:2],
            textcoords="offset points",
            fontsize=fs_scatter_text(7.2),
            color="#1e1e1e",
            ha=offset[2],
            va=offset[3],
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.45, "alpha": 0.7},
            zorder=5,
        )

    ax.set_xlabel(xlabel, fontsize=fs_scatter_axis(10))
    ax.set_ylabel(ylabel, fontsize=fs_scatter_axis(10))
    ax.grid(True, alpha=0.25)
    add_loglog_inset(ax, plot_df, x_col, y_col, marker_size=22.0)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#c7c7c7",
        fontsize=fs_scatter_legend(8),
        borderpad=0.6,
        handletextpad=0.5,
    )
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plot_static_dynamic_aggregate_bars(gdf: pd.DataFrame, out_dir: Path, dpi: int, duration: int, scenario: str) -> None:
    groups = [
        ("All ports", gdf),
        ("Dynamic H0\nrejected", gdf.loc[gdf["dynamic_net_loss_reject_h0"]]),
        ("Top 100\nbaseline ports", gdf.nlargest(100, "model_avg_per_day")),
        ("Top 20\nstatic losses", gdf.nlargest(20, "static_loss_missed_arrivals")),
    ]
    labels = [label for label, _ in groups]
    dynamic = np.array([float(group["dynamic_net_loss_missed_arrivals"].sum()) for _, group in groups])
    static = np.array([float(group["static_loss_missed_arrivals"].sum()) for _, group in groups])

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=fig_size(10.4, 6.1))
    dynamic_bars = ax.bar(
        x - width / 2,
        dynamic,
        width,
        label="Dynamic rerouting loss",
        color="#2f7f7b",
        edgecolor="#17423f",
        linewidth=0.6,
    )
    static_bars = ax.bar(
        x + width / 2,
        static,
        width,
        label="Static no-rerouting loss",
        color="#b65f2a",
        edgecolor="#5c2b10",
        linewidth=0.6,
    )
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(f"Missed arrivals over {duration} days")
    ax.set_title(f"Static {scenario_display_name(scenario)} exposure compared with dynamic rerouting")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(frameon=True, facecolor="white", edgecolor="#c7c7c7")

    ymax = max(float(np.nanmax(static)), float(np.nanmax(dynamic)), 1.0)
    ax.set_ylim(bottom=min(0.0, float(np.nanmin(dynamic)) * 1.15), top=ymax * 1.18)
    for bars in (dynamic_bars, static_bars):
        for bar in bars:
            value = bar.get_height()
            va = "bottom" if value >= 0 else "top"
            offset = ymax * 0.015 if value >= 0 else -ymax * 0.015
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:,.0f}",
                ha="center",
                va=va,
                fontsize=fs(9),
            )

    for i, (dyn_value, stat_value) in enumerate(zip(dynamic, static, strict=False)):
        if dyn_value <= 0:
            continue
        ax.text(
            i,
            max(dyn_value, stat_value) + ymax * 0.08,
            f"{stat_value / dyn_value:.1f}x static",
            ha="center",
            va="bottom",
            fontsize=fs(9),
            color="#333333",
        )

    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"static_vs_dynamic_aggregate_missed_arrivals.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plot_top_static_ports_bars(
    gdf: pd.DataFrame,
    out_dir: Path,
    dpi: int,
    duration: int,
    scenario: str,
    n: int = 18,
) -> None:
    plot_df = gdf.nlargest(n, "static_loss_missed_arrivals").copy()
    plot_df = plot_df.sort_values("static_loss_missed_arrivals", ascending=True)
    labels = [port_label(row) for _, row in plot_df.iterrows()]
    y = np.arange(len(plot_df))
    dynamic = plot_df["dynamic_net_loss_missed_arrivals"].to_numpy(dtype=float)
    static = plot_df["static_loss_missed_arrivals"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=fig_size(10.8, 8.2))
    ax.barh(
        y - 0.18,
        dynamic,
        height=0.34,
        label="Dynamic rerouting loss",
        color="#2f7f7b",
        edgecolor="#17423f",
        linewidth=0.5,
    )
    ax.barh(
        y + 0.18,
        static,
        height=0.34,
        label="Static no-rerouting loss",
        color="#b65f2a",
        edgecolor="#5c2b10",
        linewidth=0.5,
    )
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=fs(8))
    ax.set_xlabel(f"Missed arrivals over {duration} days")
    ax.set_title(f"Largest static {scenario_display_name(scenario)} exposures")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#c7c7c7")
    x_min = min(float(np.nanmin(dynamic)), 0.0)
    x_max = max(float(np.nanmax(static)), float(np.nanmax(dynamic)), 1.0)
    ax.set_xlim(x_min * 1.15, x_max * 1.12)

    for yi, dyn_value, stat_value in zip(y, dynamic, static, strict=False):
        if stat_value <= 0 or dyn_value <= 0:
            continue
        ratio = stat_value / dyn_value
        if ratio < 1.25:
            continue
        ax.text(
            stat_value + x_max * 0.015,
            yi + 0.18,
            f"{ratio:.1f}x",
            va="center",
            ha="left",
            fontsize=fs(7.8),
            color="#5c2b10",
        )

    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"top_static_ports_dynamic_vs_static.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def plot_top_arrival_scatter(gdf: pd.DataFrame, out_dir: Path, dpi: int, loglog: bool) -> None:
    x_col = "dynamic_net_loss_missed_arrivals"
    y_col = "static_loss_missed_arrivals"
    plot_df = top_effect_ports(gdf, 20).copy()
    if loglog:
        plot_df = plot_df[(plot_df[x_col] > 0) & (plot_df[y_col] > 0)].copy()

    fig, ax = plt.subplots(figsize=fig_size(9.4, 6.4))
    static_larger = plot_df[y_col] >= plot_df[x_col]
    groups = [
        (static_larger, "More static missed ships", "#b65f2a", "#5c2b10"),
        (~static_larger, "More dynamic missed ships", "#2f7f7b", "#14423f"),
    ]
    for mask, label, face, edge in groups:
        if not mask.any():
            continue
        ax.scatter(
            plot_df.loc[mask, x_col],
            plot_df.loc[mask, y_col],
            s=48,
            color=face,
            alpha=0.68,
            edgecolors=edge,
            linewidths=0.35,
            label=label,
            zorder=3,
        )

    if loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        set_equal_scatter_limits(ax, plot_df[x_col], plot_df[y_col], "loglog")
    else:
        ax.axvline(0, color="#8f8f8f", linewidth=0.8)
        ax.axhline(0, color="#8f8f8f", linewidth=0.8)
        set_equal_scatter_limits(ax, plot_df[x_col], plot_df[y_col], "linear")
    add_visible_parity_line(ax)

    offsets = [(5, 4), (5, -8), (-5, 4), (-5, -8)]
    for i, row in enumerate(plot_df.itertuples(index=False)):
        offset = offsets[i % len(offsets)]
        ax.annotate(
            str(row.portname),
            xy=(getattr(row, x_col), getattr(row, y_col)),
            xytext=offset,
            textcoords="offset points",
            fontsize=fs_scatter_text(6.7),
            color="#1e1e1e",
            ha="left" if offset[0] > 0 else "right",
            va="bottom" if offset[1] > 0 else "top",
            zorder=4,
        )

    ax.set_xlabel("Dynamic missed arrivals (ships)", fontsize=fs_scatter_axis(10))
    ax.set_ylabel("Static missed arrivals (ships)", fontsize=fs_scatter_axis(10))
    ax.grid(True, alpha=0.25)
    if not loglog:
        add_loglog_inset(ax, plot_df, x_col, y_col, marker_size=28.0)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#c7c7c7",
        fontsize=fs_scatter_legend(8),
        borderpad=0.6,
        handletextpad=0.5,
    )
    fig.tight_layout()
    stem = "top20_dynamic_vs_static_arrivals_loglog" if loglog else "top20_dynamic_vs_static_arrivals"
    for suffix in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=dpi if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    gdf: gpd.GeoDataFrame,
    qa: dict[str, object],
    suspicious_edges: pd.DataFrame,
    out_dir: Path,
    scenario: str,
    duration: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_cols = [
        "PORT_NAME",
        "PORT_ID",
        "portname",
        "country",
        "ISO3",
        "lat",
        "lon",
        "model_avg_per_day",
        "slope_dynamic_pct",
        "slope_dynamic_missed_arrivals",
        "dynamic_net_loss_days",
        "dynamic_net_loss_std",
        "dynamic_net_loss_t",
        "dynamic_net_loss_reject_h0",
        "dynamic_net_loss_missed_arrivals",
        "slope_static_pct",
        "static_loss_pct",
        "static_loss_days",
        "static_loss_missed_arrivals",
    ]
    scenario_slug = str(scenario).lower().replace("_", "-")
    gdf.drop(columns=["geometry"]).to_csv(
        out_dir / f"{scenario_slug}_disruption_{duration}d_plot_data.csv",
        columns=csv_cols,
        index=False,
    )
    suspicious_edges.to_csv(out_dir / "suspicious_network_bridges.csv", index=False)

    qa_lines = [f"{key}: {value}" for key, value in qa.items()]
    for col in [
        "model_avg_per_day",
        "slope_dynamic_missed_arrivals",
        "dynamic_net_loss_missed_arrivals",
        "static_loss_missed_arrivals",
    ]:
        desc = gdf[col].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99])
        qa_lines.append("")
        qa_lines.append(f"[{col}]")
        qa_lines.extend(f"{idx}: {value:.6g}" for idx, value in desc.items())
    if not suspicious_edges.empty:
        qa_lines.append("")
        qa_lines.append("[suspicious_network_bridges_top10]")
        for row in suspicious_edges.head(10).itertuples(index=False):
            qa_lines.append(
                f"{row.PORT_ID}: {row.PORT_NAME} | {row.edge_from} -> {row.edge_to} | "
                f"distance={row.distance:.2f} | {row.reason}"
            )
    (out_dir / "qa_summary.txt").write_text("\n".join(qa_lines) + "\n", encoding="utf-8")


def exclude_removed_bridge_ports(
    gdf: gpd.GeoDataFrame,
    suspicious_edges: pd.DataFrame,
    qa: dict[str, object],
    path: Path,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, object]]:
    if not str(path) or path.is_dir() or not path.exists():
        qa["excluded_removed_bridge_ports"] = 0
        qa["excluded_removed_bridge_source"] = ""
        return gdf, suspicious_edges, qa

    removed = pd.read_csv(path)
    if "port" not in removed.columns:
        qa["excluded_removed_bridge_ports"] = 0
        qa["excluded_removed_bridge_source"] = str(path)
        return gdf, suspicious_edges, qa

    removed_port_names = set(removed["port"].dropna().astype(str))
    port_name_col = gdf["PORT_NAME"].fillna("").astype(str)
    port_display_col = gdf["portname"].fillna("").astype(str)
    port_id_col = "port" + gdf["PORT_ID"].astype(str)
    remove_mask = (
        port_name_col.isin(removed_port_names)
        | port_display_col.isin(removed_port_names)
        | port_id_col.map(lambda value: any(str(name).endswith(f"_{value}") for name in removed_port_names))
    )
    excluded_ids = set(gdf.loc[remove_mask, "PORT_ID"].astype(int))
    filtered = gdf.loc[~remove_mask].copy()
    filtered_edges = suspicious_edges.loc[~suspicious_edges["PORT_ID"].astype(int).isin(excluded_ids)].copy()
    qa["excluded_removed_bridge_ports"] = int(remove_mask.sum())
    qa["excluded_removed_bridge_source"] = str(path)
    qa["plot_rows_after_bridge_exclusion"] = len(filtered)
    return filtered, filtered_edges, qa


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    gdf, qa, suspicious_edges = build_plot_table(
        Path(args.metrics),
        Path(args.model_cache),
        Path(args.net_loss_metrics),
        Path(args.port_db),
        Path(args.network),
        args.scenario,
        args.duration,
        Path(args.model_avg_csv) if args.model_avg_csv else None,
    )
    gdf, suspicious_edges, qa = exclude_removed_bridge_ports(
        gdf,
        suspicious_edges,
        qa,
        Path(args.exclude_removed_bridges) if args.exclude_removed_bridges else Path(),
    )
    write_outputs(gdf, qa, suspicious_edges, out_dir, args.scenario, args.duration)

    map_specs = make_map_specs(args.scenario, args.duration)
    for spec in map_specs:
        plot_gdf = map_subset(gdf, spec, args.map_top_n)
        if plot_gdf.empty:
            continue
        cap_values = color_cap_values(gdf, spec, args.color_top_n)
        cmap = signed_loss_cmap() if has_both_signs(cap_values) else positive_loss_cmap()
        for projection in map_projection_values(args.map_projection):
            for size_mode in ("raw",):
                plot_map(
                    plot_gdf,
                    spec,
                    out_dir,
                    size_mode,
                    args.dpi,
                    args.tile_zoom,
                    basemap=not args.no_basemap,
                    color_norm=signed_capped_norm(plot_gdf[spec.color_col], cap_values),
                    size_scale_max=shared_size_max(plot_gdf, [spec], size_mode),
                    cmap=cmap,
                    scenario=args.scenario,
                    projection=projection,
                )

    plot_scatter(gdf, out_dir, args.dpi, args.duration, args.scenario, scale="symlog")
    plot_scatter(gdf, out_dir, args.dpi, args.duration, args.scenario, scale="linear")
    plot_scatter(gdf, out_dir, args.dpi, args.duration, args.scenario, scale="loglog")
    plot_all_arrival_scatter(gdf, out_dir, args.dpi, args.scenario, loglog=False)
    plot_all_arrival_scatter(gdf, out_dir, args.dpi, args.scenario, loglog=True)
    plot_h0_loss_scatter(gdf, out_dir, args.dpi, args.duration, args.scenario, kind="per_day")
    plot_h0_loss_scatter(gdf, out_dir, args.dpi, args.duration, args.scenario, kind="slope")
    plot_static_dynamic_aggregate_bars(gdf, out_dir, args.dpi, args.duration, args.scenario)
    plot_top_static_ports_bars(gdf, out_dir, args.dpi, args.duration, args.scenario)

    print(f"Wrote {args.scenario} disruption figures and QA outputs to {out_dir}")


if __name__ == "__main__":
    main()
