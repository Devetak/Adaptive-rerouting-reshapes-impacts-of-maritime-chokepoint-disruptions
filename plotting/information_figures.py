"""Render the print layouts for Figure 4 and Supplementary Figures 13–17."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys

import fitz
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "sources/curves/modules/loss/code"))
import render_wald_curves_heatmaps as curves

# Machine-readable region and port IDs in the compact plotting tables.
REGION_FILES = [
    "01_Americas_Atlantic", "02_Europe_and_Mediterranean", "03_Africa_and_Red_Sea",
    "04_West_Central_and_South_Asia", "05_East_and_Southeast_Asia", "06_Oceania_and_Pacific",
    "07_European_Union_with_UK", "08_USA", "09_Mainland_China_HK_Macau",
]
PORT_FILES = {37330: "01_Singapore", 36217: "02_Rotterdam", 37079: "03_Houston"}
NUMBER = rb"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
LABEL = re.compile(rb"(?<![.\w+-])((?:" + NUMBER + rb"\s+){6})cm(\s+BT\b)(.*?\bET\b)", re.S)
FONT = re.compile(rb"(/[^\s]+\s+)(" + NUMBER + rb")(\s+Tf\b)")


def print_lettering(path, *, main_layout=None, selected_port=False):
    """Apply the publication's point offsets to native vector text."""
    with fitz.open(path) as doc:
        page = doc[0]
        xref, = page.get_contents()
        stream = doc.xref_stream(xref)
        spans = page.get_texttrace()
        if len(list(LABEL.finditer(stream))) != len(spans):
            raise ValueError(f"{path}: unexpected Matplotlib label structure")
        if main_layout is not None and len(main_layout) != len(spans):
            raise ValueError(f"{path}: main figure label layout needs updating")
        ordered = iter(enumerate(spans))

        def transform(match):
            index, span = next(ordered)
            label = "".join(chr(c[0]) for c in span["chars"])
            a, b, c, d, x, y = map(float, match[1].split())
            start, text = match[2], match[3]
            if main_layout is not None:
                width, height, dx, dy = main_layout[index]
                a, b, c, d = a * width, b * width, c * height, d * height
                x, y = x + dx, y + dy
            else:
                vertical = label in ("Maximum Arrival Shortfall", "Net Shipping-Days Lost")
                horizontal = label == "Disruption duration (days)"
                if not (selected_port or horizontal or vertical):
                    return match[0]
                scale = 1.067 if selected_port else 1.30
                horizontal_percent = 100 / 1.067 if selected_port else 100 * 1.22 / 1.30
                if vertical:
                    y -= 14 if selected_port else 60
                if horizontal and not selected_port:
                    x -= 0.22 * (span["bbox"][2] - span["bbox"][0]) / 2
                def scale_font(font_match):
                    return font_match[1] + f"{float(font_match[2]) * scale:.6f}".encode() + font_match[3]
                text = FONT.sub(scale_font, text)
                start += f"\n{horizontal_percent:.8f} Tz\n".encode()
                text = text[:-2] + b"100 Tz\nET"
            matrix = " ".join(f"{n:.12g}" for n in (a, b, c, d, x, y)).encode()
            return matrix + b" cm" + start + text

        stream = LABEL.sub(transform, stream)
        if main_layout is None and not selected_port:
            size = page.rect
            stream = b"q\n1 0 0 1 20 20 cm\n" + stream + b"\nQ\n"
            page.set_mediabox(fitz.Rect(0, 0, size.width + 40, size.height + 40))
        doc.update_stream(xref, stream)
        target = path.with_suffix(".styled.pdf")
        doc.save(target, garbage=4, deflate=True)
    target.replace(path)


def render_panel(frame, keys, path, *, peak, selected_port):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 36 if selected_port else 22,
        "axes.labelsize": 43 if selected_port else 26,
        "xtick.labelsize": 36 if selected_port else 22, "ytick.labelsize": 36 if selected_port else 22,
        "axes.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(9.8, 9.5 if selected_port else 6.2))
    values = ["mean", "CI99_low", "CI99_high"] if peak else ["L_days", "CI99_low_days", "CI99_high_days"]
    for key in keys:
        series = frame.loc[frame["plot_group"].eq(key)].sort_values("duration")
        if len(series) != 13 or not series.duration.is_unique:
            raise ValueError(f"{path}: expected thirteen durations for {key}")
        duration = series.duration.to_numpy(float)
        y, lo, hi = series[values].to_numpy(float).T
        color = (curves.INFO_COLORS if key in curves.INFO else curves.SCENARIO_COLORS)[key]
        style, marker = curves.curve_style(key)
        ax.plot(np.r_[0, duration], np.r_[0, y], color=color, linestyle=style, marker=marker,
                markersize=3.5, linewidth=2.4, zorder=3)
        ax.plot(duration, y, linestyle="None", marker=marker, markersize=5.5, color=color, zorder=4)
        ax.fill_between(duration, lo, hi, color=color, alpha=.14, linewidth=0, zorder=1)
    ax.axhline(0, color="#777777", linewidth=1.1, alpha=.65, zorder=0)
    ax.grid(True, axis="y", color="#D9D9D9", linewidth=.9, alpha=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Disruption duration (days)")
    ax.set_ylabel("Maximum Arrival Shortfall" if peak else "Net Shipping-Days Lost")
    if peak:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
        ax.set_ylim(bottom=0)
    ax.set_xlim(-.5, 50.5)
    ax.set_xticks(np.arange(0, 51, 10))
    ax.tick_params(length=4, width=1)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.18, right=.98, bottom=.2, top=.96)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print_lettering(path, selected_port=selected_port)


def render_information_figures(data, panels):
    for name, labels in json.loads((ROOT / "figure4_lettering.json").read_text()).items():
        print_lettering(panels / "figures/figure_4" / name, main_layout=labels)

    output = panels / "si/regional_port_level_figures"
    shutil.copytree(ROOT / "assets/legends", output / "legends", dirs_exist_ok=True)
    for selected_port in (False, True):
        peakfile = "peak_port_summary.csv" if selected_port else "peak_seed_summary.csv"
        lossfile = "port_loss.csv.gz" if selected_port else "aggregate_loss.csv"
        peaks = pd.read_csv(data / peakfile)
        losses = pd.read_csv(data / lossfile)
        losses = losses.loc[losses.ship_class.eq("Total") & losses.speed_variant.eq("speedtype")]
        groups = [("predictability", curves.INFO), ("tandem", curves.SCENARIOS)]
        for kind, keys in groups:
            if kind == "predictability":
                loss = losses.loc[losses.scenario.eq("suez_panama_malacca")].copy()
                loss["plot_group"] = "predictability_" + loss.knowledge
            else:
                loss = losses.loc[losses.knowledge.eq("none")].copy()
                loss["plot_group"] = loss.scenario.str.upper()
            for peak, metric, frame in [(True, "maximum_shortfall", peaks), (False, "net_shipping_days_lost", loss)]:
                if selected_port:
                    locations = PORT_FILES
                    location_field = "port_id"
                else:
                    locations = dict(zip(curves.REGIONS[:-1], REGION_FILES))
                    location_field = "plot_region" if peak else "region"
                    if peak:
                        locations = {curves.REGION_TO_LEGACY[k]: filename for k, filename in locations.items()}
                level = "selected_ports" if selected_port else "regional"
                for location, filename in locations.items():
                    path = output / f"{level}_{kind}_{metric}" / f"{filename}.pdf"
                    render_panel(frame.loc[frame[location_field].eq(location)], keys, path,
                                 peak=peak, selected_port=selected_port)


if __name__ == "__main__":
    render_information_figures(Path(sys.argv[1]), Path(sys.argv[2]))
