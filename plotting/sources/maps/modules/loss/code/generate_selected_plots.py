from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import shutil
from collections.abc import Callable
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from tqdm import tqdm


T0 = 800
RATIO_CMAP = LinearSegmentedColormap.from_list("blue_neutral_orange", ["#2166ac", "#f7f7f7", "#e08214"])
NORM_START_DAY = 800
NORM_END_DAY = 1100
SHOCK_DAY = 1200
MAX_DAY_LIMIT = 1480
AUC_MAX_DAY = 1300
SMOOTH_WINDOW_DAYS = 7
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20260508

OUTPUT_DIR = "selected_combined_region_plots"
CACHE_DIR = "fresh_cache"

SCENARIO_COLORS = {
    "SUEZ": "#4C78A8",
    "PANAMA": "#F58518",
    "MALACCA": "#54A24B",
    "SUEZ_PANAMA": "#B279A2",
    "SUEZ_MALACCA": "#E45756",
    "PANAMA_MALACCA": "#72B7B2",
    "SUEZ_PANAMA_MALACCA": "#9D755D",
}

SCENARIO_LABELS = {
    "SUEZ": "Suez",
    "PANAMA": "Panama",
    "MALACCA": "Malacca",
    "SUEZ_PANAMA": "Suez and Panama",
    "SUEZ_MALACCA": "Suez and Malacca",
    "PANAMA_MALACCA": "Panama and Malacca",
    "SUEZ_PANAMA_MALACCA": "Suez, Panama, and Malacca",
}

PREDICTABILITY_ORDER = [
    "predictability_none",
    "predictability_predictable-beginning",
    "predictability_predictable-end",
    "predictability_both",
]

PREDICTABILITY_LABELS = {
    "predictability_none": "No warning",
    "predictability_predictable-beginning": "Warning only",
    "predictability_predictable-end": "Reopening forecast only",
    "predictability_both": "Full-window information",
}

PREDICTABILITY_COLORS = {
    "predictability_none": "#4C78A8",
    "predictability_predictable-beginning": "#F58518",
    "predictability_predictable-end": "#54A24B",
    "predictability_both": "#B279A2",
}

EU_UK_ISO3 = {
    "AUT",
    "BEL",
    "BGR",
    "HRV",
    "CYP",
    "CZE",
    "DNK",
    "EST",
    "FIN",
    "FRA",
    "DEU",
    "GRC",
    "HUN",
    "IRL",
    "ITA",
    "LVA",
    "LTU",
    "LUX",
    "MLT",
    "NLD",
    "POL",
    "PRT",
    "ROU",
    "SVK",
    "SVN",
    "ESP",
    "SWE",
    "GBR",
}

MERGED_SUBREGIONS = {
    "AMERICAS_ATLANTIC": {
        "Northern America",
        "Latin America and the Caribbean",
    },
    "EUROPE_MEDITERRANEAN": {
        "Northern Europe",
        "Western Europe",
        "Eastern Europe",
        "Southern Europe",
    },
    "AFRICA_RED_SEA": {
        "Northern Africa",
        "Sub-Saharan Africa",
    },
    "WEST_CENTRAL_SOUTH_ASIA": {
        "Central Asia",
        "Southern Asia",
        "Western Asia",
    },
    "EAST_SOUTHEAST_ASIA": {
        "Eastern Asia",
        "South-eastern Asia",
    },
    "OCEANIA_PACIFIC": {
        "Australia and New Zealand",
        "Melanesia",
        "Micronesia",
        "Polynesia",
    },
}

REGION_LABELS = {
    "AMERICAS_ATLANTIC": "Americas Atlantic",
    "EUROPE_MEDITERRANEAN": "Europe and Mediterranean",
    "AFRICA_RED_SEA": "Africa and Red Sea",
    "WEST_CENTRAL_SOUTH_ASIA": "West, Central, and South Asia",
    "EAST_SOUTHEAST_ASIA": "East and Southeast Asia",
    "OCEANIA_PACIFIC": "Oceania and Pacific",
    "EU_UK": "European Union (with UK)",
    "USA": "USA",
    "CHN_HK_MAC": "Mainland China (+HK/Macau)",
    "Total": "Global",
}

REGION_ORDER = [
    "AMERICAS_ATLANTIC",
    "EUROPE_MEDITERRANEAN",
    "AFRICA_RED_SEA",
    "WEST_CENTRAL_SOUTH_ASIA",
    "EAST_SOUTHEAST_ASIA",
    "OCEANIA_PACIFIC",
    "EU_UK",
    "USA",
    "CHN_HK_MAC",
    "Total",
]

SLOPE_WINDOWS = {
    "fit20plus": [20, 25, 30, 40, 50],
    "fit30plus": [30, 40, 50],
}

NET_LOSS_THRESHOLDS = {
    "sigma_half": ("sigma/2", 0.5),
    "sigma": ("sigma", 1.0),
    "sigma_2": ("2*sigma", 2.0),
}


class RunLayout(str, Enum):
    LEGACY_LOGS = "legacy_logs"
    FLAT_CSV = "flat_csv"


@dataclass(frozen=True)
class RegionMetricSeries:
    values: dict[tuple[str, str], dict[int, tuple[float, float, float]]]
    bootstrap_values: dict[tuple[str, str], dict[int, np.ndarray]]


@dataclass(frozen=True)
class NetLossMethod:
    key: str
    output_prefix: tuple[str, ...]
    metadata_prefix: tuple[str, ...]
    value_field: str
    y_label: str
    description: str
    loss_function: Callable[[np.ndarray, float, float], float]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 130,
            "savefig.dpi": 320,
            "font.size": 24,
            "axes.labelsize": 25.5,
            "legend.fontsize": 19.5,
            "xtick.labelsize": 21,
            "ytick.labelsize": 21,
            "lines.linewidth": 2.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def heatmap_cmap(name: str):
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad("#F7F7F7")
    return cmap


def style_heatmap_axes(fig, ax, image, values: np.ndarray, groups: list[str], *, colorbar_extend: str):
    colorbar = fig.colorbar(image, ax=ax, extend=colorbar_extend, fraction=0.035, pad=0.045)
    if colorbar.solids is not None:
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
    colorbar.ax.tick_params(labelsize=18, length=4, width=0.8)
    colorbar.outline.set_linewidth(0.8)
    ax.set_xticks(np.arange(len(REGION_ORDER)))
    ax.set_yticks(np.arange(len(groups)))
    heatmap_labels = {
        **REGION_LABELS,
        "AMERICAS_ATLANTIC": "Americas",
        "EUROPE_MEDITERRANEAN": "Europe",
        "AFRICA_RED_SEA": "Africa",
    }
    ax.set_xticklabels(
        [wrap_label(heatmap_labels[region]) for region in REGION_ORDER],
        rotation=34,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_yticklabels([SCENARIO_LABELS.get(group, group) for group in groups])
    ax.tick_params(axis="x", labelsize=16.5, length=0, pad=2)
    ax.tick_params(axis="y", labelsize=18, length=0, pad=6)
    ax.set_xticks(np.arange(values.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(values.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlim(-0.5, values.shape[1] - 0.5)
    ax.set_ylim(values.shape[0] - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return colorbar


def heatmap_text_color(image, value: float) -> str:
    if not math.isfinite(value):
        return "#333333"
    rgba = image.cmap(image.norm(value))
    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "white" if luminance < 0.47 else "#111111"


def scenario_sort_key(name: str) -> tuple[int, str]:
    order = {name: index for index, name in enumerate(SCENARIO_LABELS)}
    return order.get(name, len(order)), name


def slug(label: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
    return text or "plot"


def region_filename(index: int, region: str) -> str:
    return f"{index:02d}_{slug(REGION_LABELS[region])}.png"


def wrap_label(label: str, width: int = 18) -> str:
    if len(label) <= width:
        return label
    words = label.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join([*current, word])
        if current and len(candidate) > width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def parse_run_config(path: Path) -> tuple[list[str], list[int]]:
    scenarios: list[str] = []
    durations: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("durations="):
                durations = [int(part) for part in line.split("=", 1)[1].split()]
            elif line.startswith("chokepoint_sets="):
                scenarios = [
                    part.split(":", 1)[0]
                    for part in line.split("=", 1)[1].split()
                    if ":" in part
                ]
    return sorted(scenarios, key=scenario_sort_key), durations


def flat_scenario_name(name: str) -> str:
    return name.lower().replace("_", "-")


def flat_predictability_name(name: str) -> str:
    return name.removeprefix("predictability_")


def load_run_definition(run_root: Path) -> tuple[RunLayout, list[str], list[int]]:
    manifest_path = run_root / "scenario_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        durations = [int(duration) for duration in manifest["durations"]]
        return RunLayout.FLAT_CSV, list(SCENARIO_LABELS), durations
    return (RunLayout.LEGACY_LOGS, *parse_run_config(run_root / "run_config.txt"))


def load_regions(path: Path) -> dict[str, set[str]]:
    subregion_to_group = {
        subregion: group
        for group, subregions in MERGED_SUBREGIONS.items()
        for subregion in subregions
    }
    regions: dict[str, set[str]] = {name: set() for name in MERGED_SUBREGIONS}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            iso3 = (row.get("iso3") or "").strip()
            sub_region = (row.get("sub_region_name") or "").strip()
            group = subregion_to_group.get(sub_region)
            if iso3 and group:
                regions[group].add(iso3)
    regions["EAST_SOUTHEAST_ASIA"].add("TWN")
    regions["EU_UK"] = set(EU_UK_ISO3)
    regions["USA"] = {"USA"}
    regions["CHN_HK_MAC"] = {"CHN", "HKG", "MAC"}
    return regions


def parse_port_id(text: str) -> int | None:
    match = re.search(r"(?:^|_port)(\d+)$", text)
    return int(match.group(1)) if match else None


def parse_iso3(text: str) -> str | None:
    match = re.search(r"_([A-Z]{3})_port\d+$", text)
    return match.group(1) if match else None


def parse_port_info(log_path: Path) -> dict[int, str]:
    port_iso3: dict[int, str] = {}
    in_section = False
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not in_section:
                if line == "--- Port Arrivals ---":
                    in_section = True
                continue
            if line.startswith("--- ") and line.endswith(" ---") and line != "--- Port Arrivals ---":
                break
            if not line.startswith("Port: "):
                continue
            name_part = line[len("Port: ") :]
            paren = name_part.find(" (ID:")
            if paren != -1:
                name_part = name_part[:paren]
            port_id = parse_port_id(name_part)
            iso3 = parse_iso3(name_part)
            if port_id is not None and iso3:
                port_iso3[port_id] = iso3
    return port_iso3


def parse_port_counts(log_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    port_counts: dict[int, dict[int, int]] = {}
    max_day = T0
    current_port_id: int | None = None
    in_section = False
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not in_section:
                if line == "--- Port Arrivals ---":
                    in_section = True
                continue
            if not line:
                continue
            if line.startswith("--- ") and line.endswith(" ---") and line != "--- Port Arrivals ---":
                break
            if line.startswith("Port: "):
                name_part = line[len("Port: ") :]
                paren = name_part.find(" (ID:")
                if paren != -1:
                    name_part = name_part[:paren]
                current_port_id = parse_port_id(name_part)
                if current_port_id is not None:
                    port_counts.setdefault(current_port_id, {})
                continue
            if current_port_id is None or not line.startswith("Day "):
                continue
            parts = line.split()
            try:
                day = int(parts[1])
            except (IndexError, ValueError):
                continue
            if day < T0:
                continue
            total = None
            for index, token in enumerate(parts):
                if token == "Total:" and index + 1 < len(parts):
                    try:
                        total = int(parts[index + 1])
                    except ValueError:
                        total = None
                    break
            if total is None:
                continue
            port_counts[current_port_id][day] = port_counts[current_port_id].get(day, 0) + total
            max_day = max(max_day, day)

    max_day = min(max_day, MAX_DAY_LIMIT)
    days = np.arange(T0, max_day + 1, dtype=np.int32)
    port_ids = np.array(sorted(port_counts), dtype=np.int32)
    counts = np.zeros((port_ids.size, days.size), dtype=np.float32)
    for row_index, port_id in enumerate(port_ids):
        for day, value in port_counts[port_id].items():
            if T0 <= day <= max_day:
                counts[row_index, day - T0] = value
    return port_ids, counts, max_day


def parse_region_counts(log_path: Path, memberships: dict[int, list[int]]) -> tuple[np.ndarray, int]:
    region_day_counts: list[dict[int, int]] = [defaultdict(int) for _ in REGION_ORDER]
    max_day = T0
    current_regions: list[int] = []
    in_section = False
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            line = raw.strip()
            if not in_section:
                if line == "--- Port Arrivals ---":
                    in_section = True
                continue
            if not line:
                continue
            if line.startswith("--- ") and line.endswith(" ---") and line != "--- Port Arrivals ---":
                break
            if line.startswith("Port: "):
                name_part = line[len("Port: ") :]
                paren = name_part.find(" (ID:")
                if paren != -1:
                    name_part = name_part[:paren]
                port_id = parse_port_id(name_part)
                current_regions = memberships.get(port_id, []) if port_id is not None else []
                continue
            if not current_regions or not line.startswith("Day "):
                continue
            parts = line.split()
            try:
                day = int(parts[1])
            except (IndexError, ValueError):
                continue
            if day < T0 or day > MAX_DAY_LIMIT:
                continue
            total = None
            for index, token in enumerate(parts):
                if token == "Total:" and index + 1 < len(parts):
                    try:
                        total = int(parts[index + 1])
                    except ValueError:
                        total = None
                    break
            if total is None:
                continue
            for region_index in current_regions:
                region_day_counts[region_index][day] += total
            max_day = max(max_day, day)

    days = np.arange(T0, max_day + 1, dtype=np.int32)
    counts = np.zeros((len(REGION_ORDER), days.size), dtype=np.float32)
    for region_index, values_by_day in enumerate(region_day_counts):
        for day, value in values_by_day.items():
            counts[region_index, day - T0] = value
    return counts, max_day


def open_flat_timeseries(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def parse_flat_port_info(csv_path: Path) -> dict[int, str]:
    names = pl.read_csv(csv_path, columns=["port_name"], schema_overrides={"port_name": pl.String})
    parsed = (
        names.unique()
        .with_columns(
            pl.col("port_name").str.extract(r"(?:^|_port)(\d+)$").cast(pl.Int32).alias("port_id"),
            pl.col("port_name").str.extract(r"_([A-Z]{3})_port\d+$").alias("iso3"),
        )
        .drop_nulls(["port_id", "iso3"])
    )
    return dict(zip(parsed["port_id"].to_list(), parsed["iso3"].to_list(), strict=False))


def parse_flat_region_counts(csv_path: Path, memberships: dict[int, list[int]]) -> tuple[np.ndarray, int]:
    df = pl.read_csv(
        csv_path,
        columns=["port_name", "day", "total"],
        schema_overrides={"port_name": pl.String, "day": pl.Int32, "total": pl.Float32},
    )
    if df.is_empty():
        return np.zeros((len(REGION_ORDER), 1), dtype=np.float32), T0
    df = df.filter((pl.col("day") >= T0) & (pl.col("day") <= MAX_DAY_LIMIT)).with_columns(
        pl.col("port_name").str.extract(r"(?:^|_port)(\d+)$").cast(pl.Int32).alias("parsed_port_id")
    ).drop_nulls("parsed_port_id")
    if df.is_empty():
        return np.zeros((len(REGION_ORDER), 1), dtype=np.float32), T0
    max_day = int(df["day"].max())
    days = np.arange(T0, max_day + 1, dtype=np.int32)
    counts = np.zeros((len(REGION_ORDER), days.size), dtype=np.float32)

    membership_rows = [
        {"parsed_port_id": int(port_id), "region_index": int(region_index)}
        for port_id, region_indices in memberships.items()
        for region_index in region_indices
    ]
    if not membership_rows:
        return counts, max_day
    membership_df = pl.DataFrame(
        membership_rows,
        schema={"parsed_port_id": pl.Int32, "region_index": pl.Int32},
        orient="row",
    )
    totals = (
        df.join(membership_df, on="parsed_port_id", how="inner")
        .group_by(["region_index", "day"])
        .agg(pl.col("total").sum())
    )
    if totals.is_empty():
        return counts, max_day
    region_indices = totals["region_index"].to_numpy()
    day_offsets = totals["day"].to_numpy() - T0
    values = totals["total"].to_numpy().astype(np.float32, copy=False)
    counts[region_indices, day_offsets] = values
    return counts, max_day


def region_memberships(port_iso3: dict[int, str], regions: dict[str, set[str]]) -> dict[int, list[int]]:
    idx = {region: index for index, region in enumerate(REGION_ORDER)}
    memberships: dict[int, list[int]] = {}
    for port_id, iso3 in port_iso3.items():
        region_indices = [idx["Total"]]
        for region in REGION_ORDER:
            if region == "Total":
                continue
            if iso3 in regions.get(region, set()):
                region_indices.append(idx[region])
        memberships[port_id] = region_indices
    return memberships


def seed_from_path(path: Path) -> int:
    match = re.search(r"seed[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else 0


def source_log_paths(run_root: Path, group: str, duration: int, *, predictability: bool) -> list[Path]:
    if predictability:
        base = run_root / "with_extra" / "SUEZ_PANAMA_MALACCA" / group / f"duration_{duration}"
    else:
        base = run_root / group / f"duration_{duration}"
    return sorted(base.glob("seed_*.log"), key=seed_from_path)


def source_data_paths(
    run_root: Path,
    group: str,
    duration: int,
    *,
    predictability: bool,
    layout: RunLayout,
    predictability_group: str | None = None,
) -> list[Path]:
    if layout == RunLayout.LEGACY_LOGS:
        lookup_group = predictability_group or group
        return source_log_paths(run_root, lookup_group, duration, predictability=predictability)

    scenario = "suez-panama-malacca" if predictability else flat_scenario_name(group)
    knowledge_group = predictability_group or group
    knowledge = flat_predictability_name(knowledge_group) if predictability else "none"
    pattern = f"seed*__{scenario}__dur{duration}__knowledge-{knowledge}"
    paths = []
    for run_dir in (run_root / "runs").glob(pattern):
        csv_path = run_dir / "port_timeseries.csv.gz"
        if (run_dir / "_SUCCESS").exists() and csv_path.exists():
            paths.append(csv_path)
    return sorted(paths, key=lambda path: seed_from_path(path.parent))


def cache_key(group: str, duration: int, predictability: bool) -> str:
    prefix = "predictability" if predictability else "tandem"
    safe_group = slug(group)
    return f"{prefix}_{safe_group}_d{duration}.npz"


def load_or_compute_seed_region_counts(
    run_root: Path,
    cache_root: Path,
    group: str,
    duration: int,
    memberships: dict[int, list[int]],
    *,
    predictability: bool,
    layout: RunLayout,
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = cache_root / cache_key(group, duration, predictability)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            return data["days"], data["seed_region_counts"]

    sources = source_data_paths(
        run_root,
        group,
        duration,
        predictability=predictability,
        layout=layout,
        predictability_group=group if predictability else None,
    )
    if not sources:
        raise FileNotFoundError(f"No data for {group} duration {duration}")

    parsed: list[tuple[np.ndarray, int]] = []
    max_day = T0
    source_iter = tqdm(
        sources,
        desc=f"{'predictability' if predictability else 'tandem'} {group} {duration}d seeds",
        unit="seed",
        leave=False,
    )
    for source_path in source_iter:
        if layout == RunLayout.FLAT_CSV:
            counts, seed_max_day = parse_flat_region_counts(source_path, memberships)
        else:
            counts, seed_max_day = parse_region_counts(source_path, memberships)
        parsed.append((counts, seed_max_day))
        max_day = max(max_day, seed_max_day)

    days = np.arange(T0, max_day + 1, dtype=np.int32)
    seed_region_counts = np.zeros((len(parsed), len(REGION_ORDER), days.size), dtype=np.float32)
    for seed_index, (counts, _) in enumerate(parsed):
        end = min(days.size, counts.shape[1])
        seed_region_counts[seed_index, :, :end] = counts[:, :end]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, days=days, seed_region_counts=seed_region_counts)
    return days, seed_region_counts


def rolling_mean_1d(values: np.ndarray, window: int, days: np.ndarray) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float32, copy=True)
    half_window = window // 2
    out = np.full(values.size, np.nan, dtype=np.float32)
    for index, day in enumerate(days):
        start = max(0, index - half_window)
        end = min(values.size, index + half_window + 1)
        if day < SHOCK_DAY:
            while end > start and days[end - 1] >= SHOCK_DAY:
                end -= 1
        else:
            while start < end and days[start] < SHOCK_DAY:
                start += 1
        window_values = values[start:end]
        valid = np.isfinite(window_values)
        if np.any(valid):
            out[index] = float(np.nanmean(window_values[valid]))
    return out.astype(np.float32, copy=False)


def smooth_regions(values: np.ndarray, days: np.ndarray) -> np.ndarray:
    return np.vstack([rolling_mean_1d(row, SMOOTH_WINDOW_DAYS, days) for row in values]).astype(np.float32)


def normalize_seed_region_counts(region_counts: np.ndarray, days: np.ndarray) -> np.ndarray:
    smoothed = smooth_regions(region_counts, days)
    baseline_mask = (days >= NORM_START_DAY) & (days <= NORM_END_DAY)
    if not np.any(baseline_mask):
        raise ValueError("No baseline days available for normalization")
    baseline = np.nanmean(smoothed[:, baseline_mask], axis=1)
    denom = baseline[:, None]
    out = np.divide(
        smoothed,
        denom,
        out=np.full_like(smoothed, np.nan, dtype=np.float32),
        where=denom > 0,
    )
    return out.astype(np.float32, copy=False)


def baseline_referenced_net_loss(window: np.ndarray, lower_threshold: float, upper_threshold: float) -> float:
    deficit = np.where(window < lower_threshold, 1.0 - window, 0.0)
    surplus = np.where(window > upper_threshold, window - 1.0, 0.0)
    return float(np.nansum(deficit) - np.nansum(surplus))


def threshold_excess_net_loss(window: np.ndarray, lower_threshold: float, upper_threshold: float) -> float:
    deficit = np.maximum(0.0, lower_threshold - window)
    surplus = np.maximum(0.0, window - upper_threshold)
    return float(np.nansum(deficit) - np.nansum(surplus))


NET_LOSS_METHODS = (
    NetLossMethod(
        key="baseline_referenced",
        output_prefix=(),
        metadata_prefix=(),
        value_field="net_shipping_days_lost",
        y_label="Net Shipping Days Lost",
        description="baseline-referenced gated net loss",
        loss_function=baseline_referenced_net_loss,
    ),
    NetLossMethod(
        key="threshold_excess",
        output_prefix=("thresholded_net_loss",),
        metadata_prefix=("thresholded_net_loss",),
        value_field="thresholded_net_shipping_days_lost",
        y_label="Thresholded Net Shipping Days Lost",
        description="threshold-excess net loss",
        loss_function=threshold_excess_net_loss,
    ),
)


def nested_threshold_path(root: Path, prefix: tuple[str, ...], threshold_key: str) -> Path:
    return root.joinpath(*prefix, threshold_key)


def seed_level_metrics(
    seed_counts: np.ndarray,
    days: np.ndarray,
    duration: int,
) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray]:
    seed_count = seed_counts.shape[0]
    net_by_method = {
        method.key: {
            threshold_key: np.full((seed_count, len(REGION_ORDER)), np.nan, dtype=np.float32)
            for threshold_key in NET_LOSS_THRESHOLDS
        }
        for method in NET_LOSS_METHODS
    }
    shortfall_by_seed = np.full((seed_count, len(REGION_ORDER)), np.nan, dtype=np.float32)
    for seed_index in range(seed_count):
        normalized = normalize_seed_region_counts(seed_counts[seed_index], days)
        for region_index in range(len(REGION_ORDER)):
            series = normalized[region_index]
            for method in NET_LOSS_METHODS:
                for threshold_key, (_, sigma_multiplier) in NET_LOSS_THRESHOLDS.items():
                    net_by_method[method.key][threshold_key][seed_index, region_index] = net_loss(
                        series,
                        days,
                        duration,
                        sigma_multiplier,
                        method.loss_function,
                    )
            shortfall_by_seed[seed_index, region_index] = max_shortfall(series, days)
    return net_by_method, shortfall_by_seed


def auc_max_day(duration: int, max_day: int) -> int:
    del duration
    return min(MAX_DAY_LIMIT, AUC_MAX_DAY, max_day)


def net_loss(
    series: np.ndarray,
    days: np.ndarray,
    duration: int,
    sigma_multiplier: float,
    loss_function: Callable[[np.ndarray, float, float], float],
) -> float:
    max_day = int(days[-1])
    shock_index = max(0, SHOCK_DAY - T0)
    max_index = min(series.size, max(0, auc_max_day(duration, max_day) - T0 + 1))
    if shock_index >= max_index:
        return float("nan")
    pre = series[:shock_index]
    pre_std = float(np.nanstd(pre)) if pre.size else 0.0
    neg_threshold = 1.0 - sigma_multiplier * pre_std
    pos_threshold = 1.0 + sigma_multiplier * pre_std
    window = series[shock_index:max_index]
    return loss_function(window, neg_threshold, pos_threshold)


def max_shortfall(series: np.ndarray, days: np.ndarray) -> float:
    del days
    shock_index = max(0, SHOCK_DAY - T0)
    if shock_index >= series.size:
        return float("nan")
    window = series[shock_index:]
    if window.size == 0 or np.all(np.isnan(window)):
        return float("nan")
    return float(abs(np.nanmin(window - 1.0)))


def compute_metrics_for_group(
    run_root: Path,
    cache_root: Path,
    groups: list[str],
    durations: list[int],
    memberships: dict[int, list[int]],
    *,
    predictability: bool,
    layout: RunLayout,
) -> tuple[dict[str, dict[str, RegionMetricSeries]], RegionMetricSeries]:
    net_values_by_method: dict[
        str,
        dict[str, dict[tuple[str, str], dict[int, tuple[float, float, float]]]],
    ] = {
        method.key: {threshold_key: defaultdict(dict) for threshold_key in NET_LOSS_THRESHOLDS}
        for method in NET_LOSS_METHODS
    }
    shortfall_values: dict[tuple[str, str], dict[int, tuple[float, float, float]]] = defaultdict(dict)
    net_bootstrap_by_method: dict[str, dict[str, dict[tuple[str, str], dict[int, np.ndarray]]]] = {
        method.key: {threshold_key: defaultdict(dict) for threshold_key in NET_LOSS_THRESHOLDS}
        for method in NET_LOSS_METHODS
    }
    shortfall_bootstrap: dict[tuple[str, str], dict[int, np.ndarray]] = defaultdict(dict)
    rng = np.random.default_rng(BOOTSTRAP_SEED + (10000 if predictability else 0))

    boot_indices_by_seed_count: dict[int, np.ndarray] = {}
    work_items = [(group, duration) for group in groups for duration in durations]
    work_iter = tqdm(
        work_items,
        desc=f"{'predictability' if predictability else 'tandem'} metric batches",
        unit="batch",
    )
    for group, duration in work_iter:
        work_iter.set_postfix_str(f"{group} {duration}d")
        try:
            days, seed_counts = load_or_compute_seed_region_counts(
                run_root,
                cache_root,
                group,
                duration,
                memberships,
                predictability=predictability,
                layout=layout,
            )
        except FileNotFoundError:
            tqdm.write(
                f"Skipping {'predictability' if predictability else 'tandem'} {group} {duration}d: no completed data"
            )
            continue
        if seed_counts.shape[0] == 0:
            tqdm.write(
                f"Skipping {'predictability' if predictability else 'tandem'} {group} {duration}d: no completed seeds"
            )
            continue
        seed_net_metrics_by_method, seed_shortfall_metrics = seed_level_metrics(seed_counts, days, duration)
        seed_count = seed_counts.shape[0]
        if seed_count not in boot_indices_by_seed_count:
            boot_indices_by_seed_count[seed_count] = rng.integers(
                0,
                seed_count,
                size=(BOOTSTRAP_SAMPLES, seed_count),
            )
        boot_indices = boot_indices_by_seed_count[seed_count]

        for region_index, region in enumerate(REGION_ORDER):
            shortfall_seed_values = seed_shortfall_metrics[:, region_index]
            central_shortfall = float(np.nanmean(shortfall_seed_values))
            boot_shortfall = np.nanmean(shortfall_seed_values[boot_indices], axis=1).astype(
                np.float32,
                copy=False,
            )

            short_low, short_high = np.nanpercentile(boot_shortfall, [5, 95])
            key = (region, group)
            shortfall_values[key][duration] = (central_shortfall, float(short_low), float(short_high))
            shortfall_bootstrap[key][duration] = boot_shortfall
            for method in NET_LOSS_METHODS:
                for threshold_key, seed_net_metrics in seed_net_metrics_by_method[method.key].items():
                    net_seed_values = seed_net_metrics[:, region_index]
                    central_net = float(np.nanmean(net_seed_values))
                    boot_net = np.nanmean(net_seed_values[boot_indices], axis=1).astype(np.float32, copy=False)
                    net_low, net_high = np.nanpercentile(boot_net, [5, 95])
                    net_values_by_method[method.key][threshold_key][key][duration] = (
                        central_net,
                        float(net_low),
                        float(net_high),
                    )
                    net_bootstrap_by_method[method.key][threshold_key][key][duration] = boot_net

    return (
        {
            method.key: {
                threshold_key: RegionMetricSeries(
                    dict(net_values_by_method[method.key][threshold_key]),
                    dict(net_bootstrap_by_method[method.key][threshold_key]),
                )
                for threshold_key in NET_LOSS_THRESHOLDS
            }
            for method in NET_LOSS_METHODS
        },
        RegionMetricSeries(dict(shortfall_values), dict(shortfall_bootstrap)),
    )


def write_metric_csv(path: Path, metric: RegionMetricSeries, group_field: str, value_field: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = sorted({group for _, group in metric.values}, key=lambda name: (scenario_sort_key(name) if group_field == "scenario" else (PREDICTABILITY_ORDER.index(name) if name in PREDICTABILITY_ORDER else len(PREDICTABILITY_ORDER), name)))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["region", group_field, "duration", value_field, f"{value_field}_p05", f"{value_field}_p95"],
        )
        writer.writeheader()
        for group in groups:
            for region in REGION_ORDER:
                duration_values = metric.values.get((region, group), {})
                for duration, (value, low, high) in sorted(duration_values.items()):
                    writer.writerow(
                        {
                            "region": region,
                            group_field: group,
                            "duration": duration,
                            value_field: f"{value:.9f}",
                            f"{value_field}_p05": f"{low:.9f}",
                            f"{value_field}_p95": f"{high:.9f}",
                        }
                    )


def plot_vs_duration(
    metric: RegionMetricSeries,
    out_dir: Path,
    groups: list[str],
    group_labels: dict[str, str],
    group_colors: dict[str, str],
    *,
    y_label: str,
    percent_axis: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, region in enumerate(REGION_ORDER, start=1):
        fig, ax = plt.subplots(figsize=(14.7, 9.3))
        for group in groups:
            values_by_duration = metric.values.get((region, group), {})
            if not values_by_duration:
                continue
            durations = sorted(values_by_duration)
            values = np.array([values_by_duration[d][0] for d in durations], dtype=float)
            lows = np.array([values_by_duration[d][1] for d in durations], dtype=float)
            highs = np.array([values_by_duration[d][2] for d in durations], dtype=float)
            durations = [0, *durations]
            values = np.concatenate(([0.0], values))
            lows = np.concatenate(([0.0], lows))
            highs = np.concatenate(([0.0], highs))
            if percent_axis:
                lows = np.maximum(lows, 0.0)
            color = group_colors.get(group, "#333333")
            ax.plot(durations, values, marker="o", markersize=5.5, color=color, label=group_labels.get(group, group))
            ax.fill_between(durations, lows, highs, color=color, alpha=0.14, linewidth=0)

        ax.axhline(0, color="#777777", linewidth=1.0, alpha=0.65)
        ax.set_xlabel("Disruption duration (days)")
        ax.set_ylabel(y_label)
        if percent_axis:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
        ax.set_xlim(left=0)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / region_filename(index, region), bbox_inches="tight")
        plt.close(fig)


def slope_distribution(metric: RegionMetricSeries, region: str, group: str, durations: list[int]) -> tuple[float, np.ndarray]:
    values_by_duration = metric.values.get((region, group), {})
    if any(duration not in values_by_duration for duration in durations):
        return math.nan, np.full(0, np.nan, dtype=np.float32)
    x = np.array(durations, dtype=float)
    y = np.array([values_by_duration[duration][0] for duration in durations], dtype=float)
    central = float(np.polyfit(x, y, 1)[0])
    boot_by_duration = metric.bootstrap_values.get((region, group), {})
    if any(duration not in boot_by_duration for duration in durations):
        return central, np.full(0, np.nan, dtype=np.float32)
    boot_matrix = np.vstack([boot_by_duration[duration] for duration in durations]).T
    boot_slopes = np.array([np.polyfit(x, row.astype(float), 1)[0] for row in boot_matrix], dtype=np.float32)
    return central, boot_slopes


def plot_slope_heatmap(
    metric: RegionMetricSeries,
    out_path: Path,
    groups: list[str],
    durations: list[int],
    *,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    value_format: str,
) -> None:
    values = np.full((len(groups), len(REGION_ORDER)), np.nan, dtype=float)
    significant = np.zeros_like(values, dtype=bool)
    for i, group in enumerate(groups):
        for j, region in enumerate(REGION_ORDER):
            slope, boot = slope_distribution(metric, region, group, durations)
            values[i, j] = slope
            if boot.size:
                low, high = np.nanpercentile(boot, [5, 95])
                significant[i, j] = not (low <= 0.0 <= high)
                if not significant[i, j]:
                    values[i, j] = 0.0

    masked_values = np.ma.masked_invalid(values)
    fig, ax = plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    image = ax.pcolormesh(np.arange(values.shape[1] + 1) - 0.5, np.arange(values.shape[0] + 1) - 0.5, masked_values, cmap=heatmap_cmap("YlOrRd"), vmin=vmin, vmax=vmax, shading="flat", rasterized=False)
    style_heatmap_axes(fig, ax, image, values, groups, colorbar_extend="max")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            label = "NA" if not math.isfinite(value) else ("0" if value == 0.0 else value_format.format(value))
            ax.text(j, i, label, ha="center", va="center", fontsize=15.5, color=heatmap_text_color(image, value))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_max_shortfall_30_heatmap(metric: RegionMetricSeries, out_path: Path, groups: list[str]) -> None:
    values = np.full((len(groups), len(REGION_ORDER)), np.nan, dtype=float)
    significant = np.zeros_like(values, dtype=bool)
    for i, group in enumerate(groups):
        for j, region in enumerate(REGION_ORDER):
            duration_values = metric.values.get((region, group), {})
            if 30 not in duration_values:
                continue
            value, _, _ = duration_values[30]
            values[i, j] = value
            boot = metric.bootstrap_values.get((region, group), {}).get(30)
            if boot is not None:
                low, high = np.nanpercentile(boot, [5, 95])
                significant[i, j] = not (low <= 0.0 <= high)
                if not significant[i, j]:
                    values[i, j] = 0.0

    masked_values = np.ma.masked_invalid(values)
    fig, ax = plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    image = ax.pcolormesh(np.arange(values.shape[1] + 1) - 0.5, np.arange(values.shape[0] + 1) - 0.5, masked_values, cmap=heatmap_cmap("Oranges"), vmin=0.0, vmax=0.3, shading="flat", rasterized=False)
    colorbar = style_heatmap_axes(fig, ax, image, values, groups, colorbar_extend="max")
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            label = "NA" if not math.isfinite(value) else ("0" if value == 0.0 else f"{value:.0%}")
            ax.text(j, i, label, ha="center", va="center", fontsize=15.5, color=heatmap_text_color(image, value))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def static_slopes(
    static_csv: Path,
    memberships: dict[int, list[int]],
    scenarios: list[str],
    *,
    order: str,
) -> dict[tuple[str, str], float]:
    chokepoint_columns = {
        "SUEZ": ("suez_flow", ["suez_flow"]),
        "PANAMA": ("panama_flow", ["panama_flow"]),
        "MALACCA": ("malacca_flow", ["malacca_flow"]),
        "SUEZ_PANAMA": ("suez_panama_flow", ["suez_flow", "panama_flow"]),
        "SUEZ_MALACCA": ("suez_malacca_flow", ["suez_flow", "malacca_flow"]),
        "PANAMA_MALACCA": ("panama_malacca_flow", ["panama_flow", "malacca_flow"]),
        "SUEZ_PANAMA_MALACCA": (
            "suez_panama_malacca_flow",
            ["suez_flow", "panama_flow", "malacca_flow"],
        ),
    }
    port_data: dict[int, dict[str, float]] = {}
    with static_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        flow_fields = {"denominator_flow"}
        for exact_column, fallback_columns in chokepoint_columns.values():
            if exact_column in fieldnames:
                flow_fields.add(exact_column)
            flow_fields.update(column for column in fallback_columns if column in fieldnames)
        for row in reader:
            if row["order"] != order or row["vessel_class"] != "total":
                continue
            port_id = parse_port_id(row["port_name"])
            if port_id is None:
                continue
            data = port_data.setdefault(port_id, {field: 0.0 for field in flow_fields})
            for field in data:
                data[field] += float(row[field])

    accum: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for port_id, data in port_data.items():
        denominator = data["denominator_flow"]
        if denominator <= 0:
            continue
        for scenario in scenarios:
            exact_column, fallback_columns = chokepoint_columns[scenario]
            if exact_column in data:
                loss_flow = data[exact_column]
            else:
                loss_flow = sum(data.get(column, 0.0) for column in fallback_columns)
            loss_flow = min(denominator, loss_flow)
            for region_index in memberships.get(port_id, []):
                region = REGION_ORDER[region_index]
                accum[(scenario, region)][0] += loss_flow
                accum[(scenario, region)][1] += denominator

    return {
        key: loss / denominator if denominator > 0 else math.nan
        for key, (loss, denominator) in accum.items()
    }


def plot_static_ratio_heatmap(
    metric: RegionMetricSeries,
    static_by_cell: dict[tuple[str, str], float],
    out_path: Path,
    groups: list[str],
    durations: list[int],
) -> None:
    values = np.full((len(groups), len(REGION_ORDER)), np.nan, dtype=float)
    for i, group in enumerate(groups):
        for j, region in enumerate(REGION_ORDER):
            dynamic_slope, boot = slope_distribution(metric, region, group, durations)
            static = static_by_cell.get((group, region), math.nan)
            if math.isfinite(dynamic_slope) and math.isfinite(static) and static > 0:
                ratio = dynamic_slope / static
                plotted = ratio
                if boot.size:
                    dynamic_low, dynamic_high = np.nanpercentile(boot, [5, 95])
                    ratio_low, ratio_high = np.nanpercentile(boot / static, [5, 95])
                    if dynamic_low <= 0.0 <= dynamic_high:
                        plotted = 1.0
                    elif ratio_low <= 1.0 <= ratio_high:
                        plotted = 1.0
                values[i, j] = plotted

    finite = values[np.isfinite(values)]
    vmin = min(-1.0, float(np.nanpercentile(finite, 5))) if finite.size else -1.0
    vmax = max(3.0, float(np.nanpercentile(finite, 95))) if finite.size else 3.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    masked_values = np.ma.masked_invalid(values)
    fig, ax = plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    image = ax.pcolormesh(np.arange(values.shape[1] + 1) - 0.5, np.arange(values.shape[0] + 1) - 0.5, masked_values, cmap=RATIO_CMAP, norm=norm, shading="flat", rasterized=False)
    style_heatmap_axes(fig, ax, image, values, groups, colorbar_extend="both")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if not math.isfinite(value):
                label = "NA"
            elif value == 0.0:
                label = "0"
            elif value == 1.0:
                label = "1"
            else:
                label = f"{value:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=15.5, color=heatmap_text_color(image, value))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_static_net_loss_ratio_heatmap(
    metric: RegionMetricSeries,
    static_by_cell: dict[tuple[str, str], float],
    out_path: Path,
    groups: list[str],
    duration: int,
) -> None:
    values = np.full((len(groups), len(REGION_ORDER)), np.nan, dtype=float)
    for i, group in enumerate(groups):
        for j, region in enumerate(REGION_ORDER):
            duration_values = metric.values.get((region, group), {})
            if duration not in duration_values:
                continue
            dynamic_net_loss = duration_values[duration][0]
            static = static_by_cell.get((group, region), math.nan)
            static_net_loss = static * duration if math.isfinite(static) else math.nan
            if math.isfinite(dynamic_net_loss) and math.isfinite(static_net_loss) and static_net_loss > 0:
                ratio = dynamic_net_loss / static_net_loss
                plotted = ratio
                boot = metric.bootstrap_values.get((region, group), {}).get(duration)
                if boot is not None:
                    dynamic_low, dynamic_high = np.nanpercentile(boot, [5, 95])
                    ratio_low, ratio_high = np.nanpercentile(boot / static_net_loss, [5, 95])
                    if dynamic_low <= 0.0 <= dynamic_high:
                        plotted = 1.0
                    elif ratio_low <= 1.0 <= ratio_high:
                        plotted = 1.0
                values[i, j] = plotted

    finite = values[np.isfinite(values)]
    vmin = min(-1.0, float(np.nanpercentile(finite, 5))) if finite.size else -1.0
    vmax = max(3.0, float(np.nanpercentile(finite, 95))) if finite.size else 3.0
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)
    masked_values = np.ma.masked_invalid(values)
    fig, ax = plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    image = ax.pcolormesh(np.arange(values.shape[1] + 1) - 0.5, np.arange(values.shape[0] + 1) - 0.5, masked_values, cmap=RATIO_CMAP, norm=norm, shading="flat", rasterized=False)
    style_heatmap_axes(fig, ax, image, values, groups, colorbar_extend="both")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if not math.isfinite(value):
                label = "NA"
            elif value == 0.0:
                label = "0"
            elif value == 1.0:
                label = "1"
            else:
                label = f"{value:.2f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=15.5, color=heatmap_text_color(image, value))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_run_readme(output_root: Path) -> None:
    (output_root / "README.md").write_text(
        "\n".join(
            [
                "# Selected Combined Region Plots",
                "",
                "Generated by `fresh_pipeline/generate_selected_plots.py`.",
                "",
                "Method:",
                "1. Sum raw port counts into region/global time series for each seed.",
                "2. Smooth each seed-level regional/global time series with a centered 7-day moving average.",
                "3. Truncate smoothing windows at the day-1200 shock boundary so no smoothed value mixes pre- and post-shock days.",
                "4. Normalize each smoothed seed-level series using its own mean over days 800-1100.",
                "5. Compute maximum shortfall and net shipping days lost for each seed, then average seed-level metrics.",
                "6. Net shipping days lost is reported under `sigma_half`, `sigma`, and `sigma_2` thresholds.",
                "7. Fit slopes with `np.polyfit(duration, metric, 1)[0]`.",
                "8. Compare dynamic/static slopes as dynamic net-loss slope divided by static total-vessel loss fraction.",
                "9. Compare dynamic/static net loss as dynamic net loss divided by static loss fraction times duration.",
                "",
                "The `sigma_half` threshold matches the original sigma/2 method.",
                "Baseline-referenced net-loss plots and CSVs are written under threshold-specific subfolders.",
                "Threshold-excess follow-up net-loss plots and CSVs are written under `thresholded_net_loss/<threshold>`.",
                "Bootstrap bands resample seed-level metrics with replacement and report 5th-95th percentiles.",
                "Heatmap cells use 0 when the dynamic loss/slope interval includes zero.",
                "Dynamic/static ratio heatmap cells use 1 when the dynamic estimate includes zero or when the ratio interval includes parity.",
            ]
        ),
        encoding="utf-8",
    )


def representative_source_path(run_root: Path, layout: RunLayout) -> Path:
    if layout == RunLayout.FLAT_CSV:
        return next((run_root / "runs").glob("*/port_timeseries.csv.gz"))
    return next(run_root.glob("*/duration_*/seed_*.log"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=Path("run_20260306_222820"))
    parser.add_argument("--static-root", type=Path, default=Path("static_results"))
    parser.add_argument("--static-order", choices=("first", "second"), default="second")
    parser.add_argument("--output-root", type=Path, default=Path(OUTPUT_DIR))
    parser.add_argument("--metadata-root", type=Path, default=Path("fresh_pipeline/generated_metrics"))
    parser.add_argument("--cache-root", type=Path, default=Path(CACHE_DIR))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    setup_style()
    layout, scenarios, durations = load_run_definition(args.run_root)
    if layout == RunLayout.FLAT_CSV and args.cache_root == Path(CACHE_DIR):
        args.cache_root = args.cache_root / args.run_root.name
    if args.output_root.exists():
        if not args.force:
            raise RuntimeError(f"Output directory exists: {args.output_root}")
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    regions = load_regions(Path(__file__).resolve().parent / "data" / "unsd_m49_regions.csv")
    representative_source = representative_source_path(args.run_root, layout)
    if layout == RunLayout.FLAT_CSV:
        memberships = region_memberships(parse_flat_port_info(representative_source), regions)
    else:
        memberships = region_memberships(parse_port_info(representative_source), regions)

    tandem_net_by_method, tandem_shortfall = compute_metrics_for_group(
        args.run_root,
        args.cache_root,
        scenarios,
        durations,
        memberships,
        predictability=False,
        layout=layout,
    )
    predictability_net_by_method, predictability_shortfall = compute_metrics_for_group(
        args.run_root,
        args.cache_root,
        PREDICTABILITY_ORDER,
        durations,
        memberships,
        predictability=True,
        layout=layout,
    )

    if args.metadata_root.exists() and args.force:
        shutil.rmtree(args.metadata_root)
    args.metadata_root.mkdir(parents=True, exist_ok=True)
    write_metric_csv(args.metadata_root / "tandem_maximum_shortfall.csv", tandem_shortfall, "scenario", "maximum_shortfall")
    write_metric_csv(args.metadata_root / "predictability_maximum_shortfall.csv", predictability_shortfall, "predictability_type", "maximum_shortfall")
    for method in NET_LOSS_METHODS:
        for threshold_key, (threshold_label, _) in NET_LOSS_THRESHOLDS.items():
            threshold_metadata = nested_threshold_path(args.metadata_root, method.metadata_prefix, threshold_key)
            threshold_metadata.mkdir(parents=True, exist_ok=True)
            write_metric_csv(
                threshold_metadata / "tandem_net_shipping_days_lost.csv",
                tandem_net_by_method[method.key][threshold_key],
                "scenario",
                method.value_field,
            )
            write_metric_csv(
                threshold_metadata / "predictability_net_shipping_days_lost.csv",
                predictability_net_by_method[method.key][threshold_key],
                "predictability_type",
                method.value_field,
            )
            (threshold_metadata / "threshold.txt").write_text(
                f"net_loss_metric={method.key}\n"
                f"net_loss_metric_description={method.description}\n"
                f"net_loss_threshold={threshold_label}\n",
                encoding="utf-8",
            )

    plot_vs_duration(
        tandem_shortfall,
        args.output_root / "tandem" / "maximum_shortfall_vs_duration",
        scenarios,
        SCENARIO_LABELS,
        SCENARIO_COLORS,
        y_label="Maximum Arrival Shortfall",
        percent_axis=True,
    )
    static_by_cell = static_slopes(
        args.static_root / "static_chokepoint_ports.csv",
        memberships,
        scenarios,
        order=args.static_order,
    )
    plot_max_shortfall_30_heatmap(
        tandem_shortfall,
        args.output_root / "tandem" / "heatmaps" / "maximum_shortfall_30d_heatmap.png",
        scenarios,
    )

    plot_vs_duration(
        predictability_shortfall,
        args.output_root / "predictability" / "maximum_shortfall_vs_duration",
        PREDICTABILITY_ORDER,
        PREDICTABILITY_LABELS,
        PREDICTABILITY_COLORS,
        y_label="Maximum Arrival Shortfall",
        percent_axis=True,
    )

    for method in NET_LOSS_METHODS:
        for threshold_key, (threshold_label, _) in NET_LOSS_THRESHOLDS.items():
            threshold_root = nested_threshold_path(args.output_root, method.output_prefix, threshold_key)
            tandem_net = tandem_net_by_method[method.key][threshold_key]
            predictability_net = predictability_net_by_method[method.key][threshold_key]
            plot_vs_duration(
                tandem_net,
                threshold_root / "tandem" / "net_shipping_days_lost_vs_duration",
                scenarios,
                SCENARIO_LABELS,
                SCENARIO_COLORS,
                y_label=method.y_label,
            )
            for label, slope_durations in SLOPE_WINDOWS.items():
                plot_slope_heatmap(
                    tandem_net,
                    threshold_root / "tandem" / "heatmaps" / f"net_shipping_duration_slope_{label}_heatmap.png",
                    scenarios,
                    slope_durations,
                    colorbar_label=f"Slope ({threshold_label})",
                    vmin=0.0,
                    vmax=0.15,
                    value_format="{:.3f}",
                )
            plot_vs_duration(
                predictability_net,
                threshold_root / "predictability" / "net_shipping_days_lost_vs_duration",
                PREDICTABILITY_ORDER,
                PREDICTABILITY_LABELS,
                PREDICTABILITY_COLORS,
                y_label=method.y_label,
            )
            for duration in durations:
                plot_static_net_loss_ratio_heatmap(
                    tandem_net,
                    static_by_cell,
                    threshold_root
                    / "static"
                    / f"dynamic_static_net_loss_ratio_{args.static_order}_order_total_{duration}d_heatmap.png",
                    scenarios,
                    duration,
                )
            for label, slope_durations in SLOPE_WINDOWS.items():
                plot_static_ratio_heatmap(
                    tandem_net,
                    static_by_cell,
                    threshold_root
                    / "static"
                    / f"dynamic_static_ratio_{args.static_order}_order_total_{label}_heatmap.png",
                    scenarios,
                    slope_durations,
                )

    write_run_readme(args.metadata_root)
    png_count = sum(1 for _ in args.output_root.rglob("*.png"))
    print(f"Wrote {png_count} PNG files to {args.output_root}")


if __name__ == "__main__":
    main()
