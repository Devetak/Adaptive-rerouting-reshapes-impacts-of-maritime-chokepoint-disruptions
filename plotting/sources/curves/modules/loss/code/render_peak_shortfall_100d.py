#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from statistics import NormalDist
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

PAPER = Path(sys.argv[1]).resolve()
DATA = Path(__file__).resolve().parents[1] / "data"
OUT = PAPER
LEG = Path(__file__).resolve().parent
Z99 = NormalDist().inv_cdf(0.995)

sys.path.insert(0, str(LEG))
spec = importlib.util.spec_from_file_location("legacy_peak_plot_style", LEG / "generate_selected_plots.py")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
assert spec.loader is not None
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("legacy_peak_si_style", LEG / "generate_si_regional_port_figures.py")
si = importlib.util.module_from_spec(spec2)
sys.modules[spec2.name] = si
assert spec2.loader is not None
spec2.loader.exec_module(si)

region_map = {
    "World": "Total", "Americas": "AMERICAS_ATLANTIC", "Europe": "EUROPE_MEDITERRANEAN",
    "Africa": "AFRICA_RED_SEA", "West Central and South Asia": "WEST_CENTRAL_SOUTH_ASIA",
    "East and Southeast Asia": "EAST_SOUTHEAST_ASIA", "Oceania and Pacific": "OCEANIA_PACIFIC",
    "EU27 and United Kingdom": "EU_UK", "USA": "USA", "Mainland China (+HK/Macau)": "CHN_HK_MAC",
}
scenario_map = {
    "suez": "SUEZ", "panama": "PANAMA", "malacca": "MALACCA", "suez_panama": "SUEZ_PANAMA",
    "suez_malacca": "SUEZ_MALACCA", "panama_malacca": "PANAMA_MALACCA",
    "suez_panama_malacca": "SUEZ_PANAMA_MALACCA",
}
info_map = {
    "none": "predictability_none", "predictable-beginning": "predictability_predictable-beginning",
    "predictable-end": "predictability_predictable-end", "both": "predictability_both",
}
scenarios = list(base.SCENARIO_LABELS)
regions = [x for x in base.REGION_ORDER if x != "Total"]
ports = {37330: "Singapore", 36217: "Rotterdam", 37079: "Houston"}

def normal_summary(values):
    y = np.asarray(values, dtype=float)
    if y.size != 50:
        raise ValueError(f"Expected 50 per-seed estimates, got {y.size}")
    mean = float(y.mean())
    sem = float(y.std(ddof=1) / np.sqrt(y.size))
    half = Z99 * sem
    return mean, mean - half, mean + half

def normal_metrics(frame: pd.DataFrame, group_cols: list[str], value_col: str):
    vals = {}
    for key, sub in frame.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        if {"mean", "CI99_low", "CI99_high"}.issubset(sub.columns):
            row = sub.iloc[0]
            vals[key] = (float(row["mean"]), float(row["CI99_low"]), float(row["CI99_high"]))
            continue
        y = sub.sort_values("seed")[value_col].to_numpy(float)
        vals[key] = normal_summary(y)
    return vals

def regional_metric(frame: pd.DataFrame, group_col: str):
    vals, intervals = {}, {}
    for (region, group, duration), sub in frame.groupby(["plot_region", group_col, "duration"], sort=False):
        summary = normal_metrics(sub, ["plot_region", group_col, "duration"], "max_shortfall")[(region, group, duration)]
        key = (region, group)
        vals.setdefault(key, {})[int(duration)] = summary
        intervals[(region, group, int(duration))] = summary[1:]
    return base.RegionMetricSeries(vals, {}), intervals

def port_metric(frame: pd.DataFrame, group_col: str):
    vals = {}
    for (pid, group, duration), sub in frame.groupby(["port_id", group_col, "duration"], sort=False):
        summary = normal_metrics(sub, ["port_id", group_col, "duration"], "max_shortfall")[(pid, group, duration)]
        vals.setdefault((int(pid), group), {})[int(duration)] = summary
    return vals

def plot_max_shortfall_30_heatmap(metric, intervals, out_path, groups):
    values = np.full((len(groups), len(base.REGION_ORDER)), np.nan, dtype=float)
    for i, group in enumerate(groups):
        for j, region in enumerate(base.REGION_ORDER):
            item = metric.values.get((region, group), {}).get(30)
            if item is None:
                continue
            point = item[0]
            low, high = intervals[(region, group, 30)]
            values[i, j] = 0.0 if low <= 0.0 <= high else point
    masked = np.ma.masked_invalid(values)
    fig, ax = base.plt.subplots(figsize=(17.2, 9.0), constrained_layout=True)
    image = ax.imshow(masked, cmap=base.heatmap_cmap("YlOrRd"), vmin=0.0, vmax=0.3, aspect="auto")
    colorbar = base.style_heatmap_axes(fig, ax, image, values, groups, colorbar_extend="max")
    colorbar.ax.yaxis.set_major_formatter(base.PercentFormatter(xmax=1.0, decimals=0))
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            label = "NA" if not np.isfinite(value) else ("0" if value == 0.0 else f"{value:.0%}")
            ax.text(j, i, label, ha="center", va="center", fontsize=15.5,
                    color=base.heatmap_text_color(image, value))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    base.plt.close(fig)

def plot_port_duration_curves(values, outdir, groups, labels, colors):
    outdir.mkdir(parents=True, exist_ok=True)
    for rank, port_id in enumerate(ports, start=1):

        fig, ax = base.plt.subplots(figsize=(9.8, 6.2))
        for group in groups:
            vd = values.get((port_id, group), {})
            if not vd:
                continue
            ds = sorted(vd)
            y = np.array([vd[d][0] for d in ds], float)
            lo = np.array([vd[d][1] for d in ds], float)
            hi = np.array([vd[d][2] for d in ds], float)
            color = colors[group]

            linestyle, marker = base.curve_style(group)
            ax.plot(np.r_[0.0, ds], np.r_[0.0, y], color=color, linestyle=linestyle, marker=marker, markersize=3.5, label=labels[group])
            ax.plot(ds, y, linestyle="None", marker=marker, markersize=5.5, color=color)
            ax.fill_between(ds, lo, hi, color=color, alpha=0.14, linewidth=0)
        ax.scatter([0.0], [0.0], s=22, marker="o", color="#777777", edgecolors="white",
                   linewidths=0.6, zorder=5, clip_on=False)
        ax.axhline(0, color="#777777", linewidth=1.0, alpha=0.65)
        ax.set_xlabel("Disruption duration (days)")
        ax.set_ylabel("Maximum Arrival Shortfall")
        ax.yaxis.set_major_formatter(base.PercentFormatter(xmax=1.0, decimals=0))
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
        max_duration = max((max(vd) for (pid, _), vd in values.items() if pid == port_id and vd), default=50)
        ax.set_xlim(-0.5, max(50.5, float(max_duration) + 0.5))
        ax.set_xticks(np.arange(0, max(50, int(max_duration)) + 1, 10))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                  frameon=False, fontsize="small", handlelength=1.7,
                  columnspacing=1.2, labelspacing=0.22)
        fig.tight_layout()
        fig.savefig(outdir / f"{rank:02d}_{base.slug(ports[port_id])}.pdf", bbox_inches="tight")
        base.plt.close(fig)

def plot_duration_curves(metric, outdir, groups, labels, colors):
    outdir.mkdir(parents=True, exist_ok=True)
    for index, region in enumerate(base.REGION_ORDER, start=1):
        fig, ax = base.plt.subplots(figsize=(14.7, 9.3))
        for group in groups:
            vd = metric.values.get((region, group), {})
            if not vd:
                continue
            ds = sorted(vd)
            y = np.array([vd[d][0] for d in ds], float)
            lo = np.array([vd[d][1] for d in ds], float)
            hi = np.array([vd[d][2] for d in ds], float)
            color = colors[group]

            linestyle, marker = base.curve_style(group)
            ax.plot(np.r_[0.0, ds], np.r_[0.0, y], color=color, linestyle=linestyle, marker=marker, markersize=3.5, label=labels[group])
            ax.plot(ds, y, linestyle="None", marker=marker, markersize=5.5, color=color)
            ax.fill_between(ds, lo, hi, color=color, alpha=0.14, linewidth=0)
        ax.scatter([0.0], [0.0], s=22, marker="o", color="#777777", edgecolors="white",
                   linewidths=0.6, zorder=5, clip_on=False)
        ax.axhline(0, color="#777777", linewidth=1.0, alpha=0.65)
        ax.set_xlabel("Disruption duration (days)")
        ax.set_ylabel("Maximum Arrival Shortfall")
        ax.yaxis.set_major_formatter(base.PercentFormatter(xmax=1.0, decimals=0))
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.8)
        ax.set_xlim(left=0)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(outdir / Path(base.region_filename(index, region)).with_suffix(".pdf"), bbox_inches="tight")
        base.plt.close(fig)

seed = pd.read_csv(DATA / "peak_seed_summary.csv")
tandem = seed[seed.plot_group.isin(scenarios)].copy()
info = seed[seed.plot_group.isin(base.PREDICTABILITY_ORDER)].copy()
max_t, max_t_intervals = regional_metric(tandem, "plot_group")
max_i, max_i_intervals = regional_metric(info, "plot_group")


checks = []
for scenario, expected, metric in [
    ("SUEZ", (0.0534924, 0.0512026, 0.0557821), max_t),
    ("SUEZ_PANAMA_MALACCA", (0.1152713, 0.1130267, 0.1175159), max_t),
]:
    got = metric.values[("Total", scenario)][50]
    if not np.allclose(got, expected, atol=0.00006, rtol=0):
        raise ValueError(f"Per-seed normal 99% check {scenario}/50d: {got} vs {expected}")
    checks.append({"scenario": scenario, "duration": 50, "mean": got[0], "CI99_low": got[1], "CI99_high": got[2]})

base.setup_style()
base.plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

for metric, groups, labels, colors, folder, main_target in [
    (max_t, scenarios, base.SCENARIO_LABELS, base.SCENARIO_COLORS, "fig3", PAPER / "figures/figure_3/10_Global_max.pdf"),
    (max_i, base.PREDICTABILITY_ORDER, base.PREDICTABILITY_LABELS, base.PREDICTABILITY_COLORS, "fig4", PAPER / "figures/figure_4/10_Global_max.pdf"),
]:
    out = OUT / folder / "all_regions/maximum_shortfall"
    plot_duration_curves(metric, out, groups, labels, colors)
    main_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "10_Global.pdf", main_target)

plot_max_shortfall_30_heatmap(max_t, max_t_intervals,
                              PAPER / "figures/figure_3/maximum_shortfall_30d_heatmap.png", scenarios)


for metric, groups, labels, colors, slug in [
    (max_t, scenarios, base.SCENARIO_LABELS, base.SCENARIO_COLORS, "regional_tandem_maximum_shortfall"),
    (max_i, base.PREDICTABILITY_ORDER, base.PREDICTABILITY_LABELS, base.PREDICTABILITY_COLORS, "regional_predictability_maximum_shortfall"),
]:
    out = OUT / "si" / slug
    plot_duration_curves(metric, out, groups, labels, colors)
    target = PAPER / "si/regional_port_level_figures" / slug
    target.mkdir(parents=True, exist_ok=True)
    for name in [Path(base.region_filename(i, region)).with_suffix(".pdf") for i, region in enumerate(regions, 1)]:
        shutil.copy2(out / name, target / name)


ports_frame = pd.read_csv(DATA / "peak_port_summary.csv")
ports_frame = ports_frame[ports_frame.port_id.isin(ports)].copy()
for predictability, groups, labels, colors, slug in [
    (False, scenarios, base.SCENARIO_LABELS, base.SCENARIO_COLORS, "selected_ports_tandem_maximum_shortfall"),
    (True, base.PREDICTABILITY_ORDER, base.PREDICTABILITY_LABELS, base.PREDICTABILITY_COLORS, "selected_ports_predictability_maximum_shortfall"),
]:
    q = ports_frame[ports_frame.plot_group.isin(base.PREDICTABILITY_ORDER)].copy() if predictability else ports_frame[ports_frame.plot_group.isin(scenarios)].copy()
    vals = port_metric(q, "plot_group")
    out = OUT / "si" / slug
    plot_port_duration_curves(vals, out, groups, labels, colors)
    target = PAPER / "si/regional_port_level_figures" / slug
    target.mkdir(parents=True, exist_ok=True)
    for i, pid in enumerate(ports, 1):
        name = f"{i:02d}_{base.slug(ports[pid])}.pdf"
        shutil.copy2(out / name, target / name)

print(f"Rendered mean ± {Z99:.6f} SEM peak shortfall curves and 99% CI heatmap gate from compact seed and port summaries")
print("Global 50-day checks:", checks)
