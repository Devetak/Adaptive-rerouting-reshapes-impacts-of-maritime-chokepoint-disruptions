MODULE_DESCRIPTION = 'Plot the Suez, Panama and Malacca closures from the three local CSVs.'

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

VIEWS = {
    "Suez": (32.47, 30.47, 3.35),
    "Panama": (-79.77, 9.15, 1.43),
    "Malacca": (103.41, 1.30, 1.65),
}
LABELS = {
    "Suez": {"Port Said": (.43, .89), "Suez": (.66, .35), "Adabiyah": (.41, .23), "Sokhna": (.42, .12)},
    "Panama": {"Colón": (.42, .88), "Manzanillo": (.55, .76), "Cristóbal": (.30, .62), "Balboa": (.74, .20)},
    "Malacca": {"Tanjung Pelepas": (.41, .68), "Johor": (.88, .77), "Singapore": (.84, .38), "Karimun": (.35, .20)},
}
LAND, WATER, SHORE, RED = "#f5f1e8", "#e6eff1", "#99a8a4", "#e08214"
SELECTED = {"Suez": "Port Said", "Panama": "Balboa", "Malacca": "Singapore"}


def bounds(panel):
    cx, cy, height = VIEWS[panel]
    width = 1.25 * height / np.cos(np.deg2rad(cy))
    return cx - width / 2, cx + width / 2, cy - height / 2, cy + height / 2


def render(output_root, panel):
    nodes = pd.read_csv(HERE / "ports.csv")
    links = pd.read_csv(HERE / "edges.csv")
    coast = pd.read_csv(HERE / "coastline.csv")
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(2.55, 2.35))
    fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.985)
    if True:
        west, east, south, north = bounds(panel)
        ax.set(xlim=(west, east), ylim=(south, north), xticks=[], yticks=[], facecolor=WATER)
        ax.set_box_aspect(.80)
        for _, ring in coast[coast.panel == panel].groupby("ring", sort=False):
            fill = LAND if ring.kind.iloc[0] % 2 else WATER
            ax.fill(ring.lon, ring.lat, facecolor=fill, edgecolor=SHORE, linewidth=.45)
        lookup = nodes[nodes.panel == panel].set_index("node")

        ax.scatter(lookup.lon, lookup.lat, s=8, color="#687674", edgecolor="white",
                   linewidth=.25, zorder=2.5, clip_on=True)
        for edge in links[links.panel == panel].itertuples():
            if edge.source not in lookup.index or edge.target not in lookup.index:
                continue
            ends = lookup.loc[[edge.source, edge.target]]
            ax.plot(ends.lon, ends.lat, color=RED if edge.closed else "#aeb9b7",
                    linewidth=1.9 if edge.closed else .34,
                    alpha=1 if edge.closed else .65, solid_capstyle="round",
                    zorder=3 if edge.closed else 1)
        for port in lookup[lookup.name.fillna("") == SELECTED[panel]].itertuples():
            ax.scatter(port.lon, port.lat, s=12, color="#263333", edgecolor="white",
                       linewidth=.35, zorder=4, clip_on=True)
            lab = ax.annotate(port.name, (port.lon, port.lat), xytext=LABELS[panel][port.name],
                              textcoords="axes fraction", ha="center", va="center", fontsize=7.6,
                              color="#192926", zorder=6,
                              arrowprops=dict(arrowstyle="-", shrinkA=1.4, shrinkB=2.1, lw=.48, color="#586765"))
            lab.set_path_effects([patheffects.Stroke(linewidth=2.2, foreground="#fffdf8")])

            ax.text(*LABELS[panel][port.name], port.name, transform=ax.transAxes,
                    ha="center", va="center", fontsize=7.6, color="#192926", zorder=6.1)
        for spine in ax.spines.values():
            spine.set(color="#b1bfbb", linewidth=.50)
    dest = output_root / f"si/chokepoint_{panel.lower()}.pdf"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MODULE_DESCRIPTION)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("panel", nargs="?", choices=tuple(VIEWS))
    args = parser.parse_args()
    for selected in ([args.panel] if args.panel else VIEWS):
        render(args.output_root, selected)
