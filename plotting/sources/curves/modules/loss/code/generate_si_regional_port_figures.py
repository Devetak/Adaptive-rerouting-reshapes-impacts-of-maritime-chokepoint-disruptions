from __future__ import annotations

import argparse
import csv
import gzip
import math
import shutil
import textwrap
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import generate_selected_plots as base


REGIONAL_SETS = [
    (
        "regional_tandem_maximum_shortfall",
        Path("tandem/maximum_shortfall_vs_duration"),
        "Regional maximum arrival shortfall across closure durations.",
    ),
    (
        "regional_tandem_net_shipping_days_lost",
        Path("sigma/tandem/net_shipping_days_lost_vs_duration"),
        "Regional net shipping-days lost across closure durations.",
    ),
    (
        "regional_predictability_maximum_shortfall",
        Path("predictability/maximum_shortfall_vs_duration"),
        "Regional maximum arrival shortfall across information regimes.",
    ),
    (
        "regional_predictability_net_shipping_days_lost",
        Path("sigma/predictability/net_shipping_days_lost_vs_duration"),
        "Regional net shipping-days lost across information regimes.",
    ),
]

PORT_PLOT_SETS = [
    ("top_ports_tandem_maximum_shortfall", "Maximum arrival shortfall"),
    ("top_ports_tandem_net_shipping_days_lost", "Net shipping-days lost"),
    ("top_ports_predictability_maximum_shortfall", "Maximum arrival shortfall"),
    ("top_ports_predictability_net_shipping_days_lost", "Net shipping-days lost"),
]


def port_display_name(raw: str) -> str:
    name = raw.split(" (ID:", 1)[0]
    if "_port" in name:
        name = name.rsplit("_port", 1)[0]
    parts = name.split("_")
    if len(parts) >= 2 and len(parts[-1]) == 3 and parts[-1].isupper():
        parts = parts[:-1]
    return " ".join(parts).replace("Yangshan (Shangai)", "Shanghai (Yangshan)")


def parse_port_names(log_path: Path) -> dict[int, str]:
    names: dict[int, str] = {}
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
            raw_name = line[len("Port: ") :]
            port_id = base.parse_port_id(raw_name.split(" (ID:", 1)[0])
            if port_id is not None:
                names[port_id] = port_display_name(raw_name)
    return names


def parse_flat_port_names(csv_path: Path) -> dict[int, str]:
    names: dict[int, str] = {}
    opener = gzip.open if csv_path.suffix == ".gz" else open
    with opener(csv_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_name = row.get("port_name") or ""
            port_id = base.parse_port_id(raw_name)
            if port_id is not None and port_id not in names:
                names[port_id] = port_display_name(raw_name)
    return names


def parse_flat_port_counts(csv_path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    counts_by_port_day: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    max_day = base.T0
    opener = gzip.open if csv_path.suffix == ".gz" else open
    with opener(csv_path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            port_id = base.parse_port_id(row.get("port_name") or "")
            if port_id is None:
                continue
            try:
                day = int(float(row["day"]))
                total = float(row["total"])
            except (KeyError, ValueError):
                continue
            if day < base.T0 or day > base.MAX_DAY_LIMIT:
                continue
            counts_by_port_day[port_id][day] += total
            max_day = max(max_day, day)
    days = np.arange(base.T0, max_day + 1, dtype=np.int32)
    port_ids = np.asarray(sorted(counts_by_port_day), dtype=np.int32)
    counts = np.zeros((port_ids.size, days.size), dtype=np.float32)
    for port_index, port_id in enumerate(port_ids):
        for day, value in counts_by_port_day[int(port_id)].items():
            counts[port_index, day - base.T0] = value
    return port_ids, counts, max_day


def top_ports_from_baseline(sources: list[Path], top_n: int, *, layout: base.RunLayout) -> list[int]:
    totals: dict[int, float] = defaultdict(float)
    seen = 0
    for source_path in sources:
        if layout == base.RunLayout.FLAT_CSV:
            port_ids, counts, _ = parse_flat_port_counts(source_path)
        else:
            port_ids, counts, _ = base.parse_port_counts(source_path)
        days = np.arange(base.T0, base.T0 + counts.shape[1], dtype=np.int32)
        mask = (days >= base.NORM_START_DAY) & (days <= base.NORM_END_DAY)
        if not np.any(mask):
            continue
        baseline = np.nanmean(counts[:, mask], axis=1)
        for port_id, value in zip(port_ids, baseline):
            totals[int(port_id)] += float(value)
        seen += 1
    if seen == 0:
        raise RuntimeError("No baseline logs were available for top-port selection")
    ranked = sorted(totals, key=lambda port_id: totals[port_id], reverse=True)
    return ranked[:top_n]


def normalize_counts(series: np.ndarray, days: np.ndarray) -> np.ndarray:
    smoothed = base.rolling_mean_1d(series.astype(np.float32), base.SMOOTH_WINDOW_DAYS, days)
    baseline_mask = (days >= base.NORM_START_DAY) & (days <= base.NORM_END_DAY)
    baseline = float(np.nanmean(smoothed[baseline_mask]))
    if not math.isfinite(baseline) or baseline <= 0:
        return np.full_like(smoothed, np.nan, dtype=np.float32)
    return (smoothed / baseline).astype(np.float32)


def seed_port_metrics(source_path: Path, selected_ports: list[int], duration: int, layout: base.RunLayout) -> tuple[dict[int, float], dict[int, float]]:
    if layout == base.RunLayout.FLAT_CSV:
        port_ids, counts, _ = parse_flat_port_counts(source_path)
    else:
        port_ids, counts, _ = base.parse_port_counts(source_path)
    days = np.arange(base.T0, base.T0 + counts.shape[1], dtype=np.int32)
    row_by_port = {int(port_id): index for index, port_id in enumerate(port_ids)}
    shortfall: dict[int, float] = {}
    net_loss: dict[int, float] = {}
    for port_id in selected_ports:
        row = row_by_port.get(port_id)
        if row is None:
            shortfall[port_id] = math.nan
            net_loss[port_id] = math.nan
            continue
        normalized = normalize_counts(counts[row], days)
        shortfall[port_id] = base.max_shortfall(normalized, days)
        net_loss[port_id] = base.net_loss(
            normalized,
            days,
            duration,
            1.0,
            base.baseline_referenced_net_loss,
        )
    return shortfall, net_loss


def seed_port_metrics_job(args: tuple[Path, list[int], int, base.RunLayout]) -> tuple[dict[int, float], dict[int, float]]:
    return seed_port_metrics(*args)


def summarize(values: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return math.nan, math.nan, math.nan
    return (
        float(np.nanmean(arr)),
        float(np.nanpercentile(arr, 5)),
        float(np.nanpercentile(arr, 95)),
    )


def collect_port_metric(
    run_root: Path,
    selected_ports: list[int],
    groups: list[str],
    durations: list[int],
    *,
    predictability: bool,
    layout: base.RunLayout,
    workers: int,
) -> tuple[dict[tuple[int, str], dict[int, tuple[float, float, float]]], dict[tuple[int, str], dict[int, tuple[float, float, float]]]]:
    shortfall_values: dict[tuple[int, str], dict[int, tuple[float, float, float]]] = defaultdict(dict)
    net_values: dict[tuple[int, str], dict[int, tuple[float, float, float]]] = defaultdict(dict)
    for group in groups:
        for duration in durations:
            sources = base.source_data_paths(
                run_root,
                group,
                duration,
                predictability=predictability,
                layout=layout,
                predictability_group=group if predictability else None,
            )
            if not sources:
                continue
            by_port_shortfall: dict[int, list[float]] = {port_id: [] for port_id in selected_ports}
            by_port_net: dict[int, list[float]] = {port_id: [] for port_id in selected_ports}
            jobs = [(source_path, selected_ports, duration, layout) for source_path in sources]
            if workers > 1 and len(jobs) > 1:
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    results = list(executor.map(seed_port_metrics_job, jobs))
            else:
                results = [seed_port_metrics_job(job) for job in jobs]
            for shortfall, net_loss in results:
                for port_id in selected_ports:
                    by_port_shortfall[port_id].append(shortfall[port_id])
                    by_port_net[port_id].append(net_loss[port_id])
            for port_id in selected_ports:
                shortfall_values[(port_id, group)][duration] = summarize(by_port_shortfall[port_id])
                net_values[(port_id, group)][duration] = summarize(by_port_net[port_id])
            print(f"Computed port metrics for {'predictability' if predictability else 'tandem'} {group} {duration}d", flush=True)
    return shortfall_values, net_values


def plot_port_duration_series(
    values: dict[tuple[int, str], dict[int, tuple[float, float, float]]],
    selected_ports: list[int],
    port_names: dict[int, str],
    groups: list[str],
    labels: dict[str, str],
    colors: dict[str, str],
    out_dir: Path,
    *,
    y_label: str,
    percent_axis: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, port_id in enumerate(selected_ports, start=1):
        fig, ax = plt.subplots(figsize=(9.8, 6.2))
        for group in groups:
            duration_values = values.get((port_id, group), {})
            if not duration_values:
                continue
            durations = sorted(duration_values)
            central = np.asarray([duration_values[d][0] for d in durations], dtype=float)
            lows = np.asarray([duration_values[d][1] for d in durations], dtype=float)
            highs = np.asarray([duration_values[d][2] for d in durations], dtype=float)
            durations_with_zero = [0, *durations]
            central = np.concatenate(([0.0], central))
            lows = np.concatenate(([0.0], lows))
            highs = np.concatenate(([0.0], highs))
            color = colors.get(group, "#333333")
            ax.plot(
                durations_with_zero,
                central,
                marker="o",
                markersize=5.5,
                color=color,
                label=labels.get(group, group),
            )
            ax.fill_between(durations_with_zero, lows, highs, color=color, alpha=0.14, linewidth=0)
        ax.axhline(0, color="#777777", linewidth=1.0, alpha=0.65)
        ax.set_xlabel("Disruption duration (days)")
        ax.set_ylabel(y_label)
        if percent_axis:
            ax.yaxis.set_major_formatter(base.PercentFormatter(xmax=1.0, decimals=0))
            ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
        ax.set_xlim(left=0)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"{rank:02d}_{base.slug(port_names.get(port_id, str(port_id)))}.png", bbox_inches="tight")
        plt.close(fig)


def copy_regional_plots(selected_root: Path, out_root: Path) -> list[tuple[str, str, list[str]]]:
    copied: list[tuple[str, str, list[str]]] = []
    for target_name, source_rel, caption in REGIONAL_SETS:
        source_dir = selected_root / source_rel
        target_dir = out_root / target_name
        target_dir.mkdir(parents=True, exist_ok=True)
        files: list[str] = []
        for source in sorted(source_dir.glob("*.png")):
            if "Global" in source.stem:
                continue
            target = target_dir / source.name
            shutil.copy2(source, target)
            files.append(str(target.relative_to(out_root.parent)))
        copied.append((target_name, caption, files))
    return copied


def write_port_summary(path: Path, selected_ports: list[int], port_names: dict[int, str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "port_id", "port_name"])
        writer.writeheader()
        for rank, port_id in enumerate(selected_ports, start=1):
            writer.writerow({"rank": rank, "port_id": port_id, "port_name": port_names.get(port_id, str(port_id))})


def image_blocks(files: list[str], caption: str, label_prefix: str) -> str:
    blocks: list[str] = []
    for start in range(0, len(files), 4):
        chunk = files[start : start + 4]
        rows: list[str] = []
        for first in range(0, len(chunk), 2):
            pair = chunk[first : first + 2]
            cells = []
            for file_name in pair:
                title = Path(file_name).stem
                title = title[3:] if len(title) > 3 and title[:2].isdigit() and title[2] == "_" else title
                title = title.replace("_", " ")
                cells.append(
                    "\\begin{minipage}[t]{0.47\\linewidth}\n"
                    "\\centering\n"
                    f"\\includegraphics[width=0.96\\linewidth,trim=8 8 8 8,clip]{{{file_name}}}\n"
                    f"\\scriptsize {title}\n"
                    "\\end{minipage}"
                )
            if len(cells) == 1:
                cells.append(
                    "\\begin{minipage}[t]{0.47\\linewidth}\n"
                    "\\vspace{0pt}\n"
                    "\\end{minipage}"
                )
            rows.append(" & ".join(cells))
        body = " \\\\\n".join(rows)
        blocks.append(
            "\\begin{figure}[p]\n"
            "\\centering\n"
            "\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular}{cc}\n"
            f"{body}\n"
            "\\end{tabular}\n"
            f"\\caption{{{caption}}}\n"
            f"\\label{{fig:{label_prefix}-{start // 4 + 1}}}\n"
            "\\end{figure}\n"
            "\\FloatBarrier\n"
        )
    return "\n".join(blocks)


def write_snippets(out_root: Path, regional: list[tuple[str, str, list[str]]]) -> None:
    regional_tex: list[str] = []
    for target_name, caption, files in regional:
        regional_tex.append(image_blocks(files, caption, target_name))
    (out_root / "regional_results_figures.tex").write_text("\n".join(regional_tex), encoding="utf-8")

    port_tex: list[str] = []
    for target_name, ylabel in PORT_PLOT_SETS:
        files = sorted(str(path.relative_to(out_root.parent)) for path in (out_root / target_name).glob("*.png"))
        caption = f"Top-20 port-level {ylabel.lower()} across closure durations."
        port_tex.append(image_blocks(files, caption, target_name))
    (out_root / "port_level_results_figures.tex").write_text("\n".join(port_tex), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-root", type=Path, default=Path("selected_combined_region_plots"))
    parser.add_argument("--run-root", type=Path, default=Path("run_20260306_222820"))
    parser.add_argument("--latex-root", type=Path, default=Path("si"))
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    base.setup_style()
    out_root = args.latex_root / "regional_port_level_figures"
    if out_root.exists() and args.force:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    regional = copy_regional_plots(args.selected_root, out_root)

    layout, scenarios, durations = base.load_run_definition(args.run_root)
    representative_sources = base.source_data_paths(
        args.run_root,
        scenarios[0],
        durations[0],
        predictability=False,
        layout=layout,
    )
    if layout == base.RunLayout.FLAT_CSV:
        port_names = parse_flat_port_names(representative_sources[0])
    else:
        port_names = parse_port_names(representative_sources[0])
    selected_ports = top_ports_from_baseline(representative_sources, args.top_n, layout=layout)
    write_port_summary(out_root / "top_20_ports.csv", selected_ports, port_names)

    tandem_shortfall, tandem_net = collect_port_metric(
        args.run_root,
        selected_ports,
        scenarios,
        durations,
        predictability=False,
        layout=layout,
        workers=max(1, args.workers),
    )
    predictability_shortfall, predictability_net = collect_port_metric(
        args.run_root,
        selected_ports,
        base.PREDICTABILITY_ORDER,
        durations,
        predictability=True,
        layout=layout,
        workers=max(1, args.workers),
    )

    plot_port_duration_series(
        tandem_shortfall,
        selected_ports,
        port_names,
        scenarios,
        base.SCENARIO_LABELS,
        base.SCENARIO_COLORS,
        out_root / "top_ports_tandem_maximum_shortfall",
        y_label="Maximum Arrival Shortfall",
        percent_axis=True,
    )
    plot_port_duration_series(
        tandem_net,
        selected_ports,
        port_names,
        scenarios,
        base.SCENARIO_LABELS,
        base.SCENARIO_COLORS,
        out_root / "top_ports_tandem_net_shipping_days_lost",
        y_label="Net Shipping Days Lost",
    )
    plot_port_duration_series(
        predictability_shortfall,
        selected_ports,
        port_names,
        base.PREDICTABILITY_ORDER,
        base.PREDICTABILITY_LABELS,
        base.PREDICTABILITY_COLORS,
        out_root / "top_ports_predictability_maximum_shortfall",
        y_label="Maximum Arrival Shortfall",
        percent_axis=True,
    )
    plot_port_duration_series(
        predictability_net,
        selected_ports,
        port_names,
        base.PREDICTABILITY_ORDER,
        base.PREDICTABILITY_LABELS,
        base.PREDICTABILITY_COLORS,
        out_root / "top_ports_predictability_net_shipping_days_lost",
        y_label="Net Shipping Days Lost",
    )

    write_snippets(out_root, regional)
    png_count = sum(1 for _ in out_root.rglob("*.png"))
    print(textwrap.dedent(
        f"""\
        Wrote {png_count} PNG files to {out_root}
        Wrote {out_root / 'regional_results_figures.tex'}
        Wrote {out_root / 'port_level_results_figures.tex'}
        """
    ).strip())


if __name__ == "__main__":
    main()
