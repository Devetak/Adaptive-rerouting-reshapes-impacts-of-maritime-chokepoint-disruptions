#!/usr/bin/env python3

from __future__ import annotations
MODULE_DESCRIPTION = 'Rebuild the main and supplementary figures from the bundled data.'

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"


def copy_code(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for path in src.rglob("*.py"):
        target = dest / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def link_data(link: Path, source: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"Missing bundled input directory: {source}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(source.resolve(), target_is_directory=True)


def preflight(data: Path) -> None:
    required = [
        data / "modules/loss/data" / name for name in (
            "peak_seed_summary.csv", "peak_port_summary.csv", "aggregate_loss.csv",
            "port_loss.csv.gz", "duration_slopes_static_ratios.csv", "port_metadata.csv",
            "static_ports.csv")]
    required += [data / "modules/operations/data/figure2_series.csv.gz"]
    required += [data / "modules/chokepoint_map" / name for name in (
        "ports.csv", "edges.csv", "coastline.csv")]
    required += [data / "modules/validation/data" / name for name in (
        "ever_given_port_map_changes.csv", "ever_given_event_group_map.csv",
        "calibration_points_five_types.csv", "mean_median_waiting_time.csv",
        "ever_given_geographic_dynamics.csv", "ever_given_global_region_series.csv",
        "ever_given_weekly_port_recovery.csv", "markov_validation_summary.csv",
        "markov_pairwise_kl.csv")]
    required += [data / "modules/operations/data/figure24_global_wait_profiles.csv",
                 data / "modules/operations/data/port_wait_profiles.csv.gz"]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing bundled plotting inputs:\n  " + "\n  ".join(missing))
    for name in ("globe.pdf", "markov.pdf"):
        if not (ROOT / "assets" / name).is_file():
            raise FileNotFoundError(f"Missing vector schematic: assets/{name}")


def run(script: Path, output: Path, env: dict[str, str]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    print("+", script.name, output, flush=True)
    subprocess.run([sys.executable, str(script), str(output)], check=True, env=env)


def copy_selected(source_root: Path, output: Path, family: str) -> None:
    allocation = json.loads((ROOT / "allocation.json").read_text())
    for rel, item in allocation.items():
        if item["family"] != family:
            continue
        path = Path(rel)
        source_rel = Path(item["source"])
        src = source_root / (source_rel.with_suffix(".pdf") if source_rel.suffix.lower() == ".png" else source_rel)
        if not src.is_file():
            raise FileNotFoundError(f"Plot output was not rendered: {src}")
        target = output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)


def stage_loss_overlay(root: Path, family: str, data: Path) -> Path:
    module_root = root / "modules"
    code = module_root / "loss/code"
    copy_code(SOURCES / family / "modules/loss/code", code)

    if family == "maps":
        shutil.copy2(SOURCES / "curves/modules/loss/code/generate_si_regional_port_figures.py",
                     code / "generate_si_regional_port_figures.py")
    link_data(module_root / "loss/data", data / "modules/loss/data")
    return code


def stage_map_extras(root: Path, data: Path) -> None:
    dest = root / "modules/chokepoint_map"
    copy_code(SOURCES / "maps/modules/chokepoint_map", dest)
    for name in ("ports.csv", "edges.csv", "coastline.csv"):
        (dest / name).symlink_to((data / "modules/chokepoint_map" / name).resolve())


def stage_validation(root: Path, family: str, data: Path) -> Path:
    dest = root / "modules/validation"
    copy_code(SOURCES / family / "modules/validation", dest)
    link_data(dest / "data", data / "modules/validation/data")
    return dest / "plot.py"


def run_queue_figures(root: Path, data: Path, output: Path, env: dict[str, str]) -> None:
    operations = root / "modules/operations"
    copy_code(SOURCES / "other/modules/operations", operations)
    link_data(operations / "data", data / "modules/operations/data")
    run(operations / "plot.py", output, env)


def main() -> None:
    parser = argparse.ArgumentParser(description=MODULE_DESCRIPTION)
    parser.add_argument("--output", type=Path, default=ROOT / "rendered",
                        help="directory for numbered PDFs (default: rendered/)")
    args = parser.parse_args()
    data = ROOT / "data"
    preflight(data)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")
    with tempfile.TemporaryDirectory(prefix="tides-plot-rebuild-") as temp_name:
        work = Path(temp_name)
        env["MPLCONFIGDIR"] = str(work / "mplconfig")
        Path(env["MPLCONFIGDIR"]).mkdir()
        roots = {name: work / f"paper_{name}" for name in ("curves", "maps", "other")}
        for root in roots.values():
            root.mkdir()

        curve_root = work / "curve_overlay"
        code = stage_loss_overlay(curve_root, "curves", data)
        ops = curve_root / "modules/operations/code"
        copy_code(SOURCES / "curves/modules/operations/code", ops)
        link_data(curve_root / "modules/operations/data", data / "modules/operations/data")
        run(ops / "render_arrival_matrix.py", roots["curves"], env)
        run(code / "render_peak_shortfall_100d.py", roots["curves"], env)
        run(code / "render_wald_curves_heatmaps.py", roots["curves"], env)

        map_root = work / "map_overlay"
        code = stage_loss_overlay(map_root, "maps", data)
        stage_map_extras(map_root, data)
        run(code / "render_maps_scatter.py", roots["maps"], env)
        run(code / "render_peak_shortfall_100d.py", roots["maps"], env)
        run(code / "render_wald_curves_heatmaps.py", roots["maps"], env)
        run(map_root / "modules/chokepoint_map/plot.py", roots["maps"], env)

        map_validation_root = work / "map_validation_overlay"
        map_validation = stage_validation(map_validation_root, "maps", data)
        map_validation_out = work / "map_validation"
        run(map_validation, map_validation_out, env)
        for name in ("03_portwatch_and_tides_maps.pdf", "05_event_groups_world_map.pdf"):
            target = roots["maps"] / "si/figure_validation" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(map_validation_out / "si/figure_validation" / name, target)

        other_root = work / "other_overlay"
        validation = stage_validation(other_root, "other", data)
        run(validation, roots["other"], env)
        run_queue_figures(other_root, data, roots["other"], env)

        copied = work / "panels"
        copied.mkdir()
        copy_selected(roots["curves"], copied, "curves")
        copy_selected(roots["maps"], copied, "maps")
        copy_selected(roots["other"], copied, "other")
        (copied / "figures/figure_1").mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "assets/globe.pdf", copied / "figures/figure_1/globe.pdf")
        shutil.copy2(ROOT / "assets/markov.pdf", copied / "figures/figure_1/markov.pdf")
        subprocess.run([sys.executable, str(ROOT / "information_figures.py"),
                        str(data / "modules/loss/data"), str(copied)], check=True, env=env)
        print_panels = work / "print_panels"
        subprocess.run([sys.executable, str(ROOT / "print_labels.py"),
                        str(copied), str(print_panels)], check=True, env=env)
        shutil.copytree(print_panels, copied, dirs_exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "assemble.py"),
                        "--panels", str(copied), "--output", str(output)], check=True,
                       env=env)


if __name__ == "__main__":
    main()
