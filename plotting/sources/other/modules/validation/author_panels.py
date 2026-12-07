#!/usr/bin/env python3


from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
TYPES = ["GeneralCargo", "Container", "RoRo", "DryBulk", "Tanker"]
LABELS = {
    "Pooled": "Pooled",
    "GeneralCargo": "General cargo",
    "Container": "Container",
    "RoRo": "Ro-Ro",
    "DryBulk": "Dry bulk",
    "Tanker": "Tanker",
}
COLORS = {
    "Pooled": "#777777",
    "GeneralCargo": "#0072B2",
    "Container": "#E69F00",
    "RoRo": "#56B4E9",
    "DryBulk": "#D55E00",
    "Tanker": "#193956",
}
HATCH_EDGE = "#414141"
HATCHES = {"Pooled": "", "GeneralCargo": "", "Container": "//", "RoRo": "..",
           "DryBulk": "xx", "Tanker": "\\"}
SCENARIOS = [
    ("through2023_to_2024", "2024 forward validation"),
    ("cv_through2023", "20-fold cross-validation"),
]
PANELS = [
    {
        "key": "markov_order_top50",
        "letter": "A",
        "title": "Order gains: top 50 ports",
        "scope": "top50",
        "metric": "order_gain",
        "types": ["Pooled", *TYPES],
        "orders": [1, 2, 3],
        "order_labels": ["0 to 1", "1 to 2", "2 to 3"],
        "ylabel": "Log-likelihood gain (nats/call)",
    },
    {
        "key": "markov_order_all_ports",
        "letter": "B",
        "title": "Order gains: all ports",
        "scope": "all",
        "metric": "order_gain",
        "types": ["Pooled", *TYPES],
        "orders": [1, 2, 3],
        "order_labels": ["0 to 1", "1 to 2", "2 to 3"],
        "ylabel": "Log-likelihood gain (nats/call)",
    },
    {
        "key": "markov_perplexity",
        "letter": "C",
        "title": "Perplexity: top 50 ports",
        "scope": "top50",
        "metric": "perplexity",
        "types": TYPES,
        "orders": [0, 1, 2, 3],
        "order_labels": ["0", "1", "2", "3"],
        "ylabel": "Perplexity (lower is better)",
    },
    {
        "key": "markov_type_specific_gain",
        "letter": "D",
        "title": "Type-specific gain: all ports",
        "scope": "all",
        "metric": "type_gain",
        "types": TYPES,
        "orders": [0, 1, 2, 3],
        "order_labels": ["0", "1", "2", "3"],
        "ylabel": "Type-specific gain (nats/call)",
    },
]


def select(data: pd.DataFrame, panel: dict, scenario: str) -> pd.DataFrame:
    subset = data[
        (data["mapping"] == "five")
        & (data["loops"] == "with_loops")
        & (data["scenario"] == scenario)
        & (data["scope"] == panel["scope"])
        & (data["type"].isin(panel["types"]))
        & (data["metric"] == panel["metric"])
    ]
    rows = []
    for name in panel["types"]:
        for order in panel["orders"]:
            match = subset[(subset["type"] == name) & (subset["k"] == order)]
            if len(match) != 1:
                raise ValueError(
                    f"Expected one row for {panel['key']}/{scenario}/{name}/k={order}; found {len(match)}"
                )
            rows.append(match.iloc[0])
    result = pd.DataFrame(rows).reset_index(drop=True)
    if not np.isfinite(result[["estimate", "ci_low", "ci_high"]].to_numpy()).all():
        raise ValueError(f"Nonfinite values in {panel['key']}/{scenario}")
    if panel["metric"] == "perplexity" and (result[["estimate", "ci_low", "ci_high"]] <= 0).any().any():
        raise ValueError("Perplexity and its confidence limits must be positive")
    return result


def draw_axis(ax: plt.Axes, data: pd.DataFrame, panel: dict, title: str,
              *, compact: bool = False, show_title: bool = True) -> None:
    categories = panel["types"]
    orders = panel["orders"]
    centers = np.arange(len(orders), dtype=float)
    width = 0.78 / len(categories)
    cap = width * 0.27
    for i, name in enumerate(categories):
        rows = data[data["type"] == name].set_index("k").loc[orders]
        x = centers + (i - (len(categories) - 1) / 2) * width
        estimates = rows["estimate"].to_numpy(dtype=float)
        low = rows["ci_low"].to_numpy(dtype=float)
        high = rows["ci_high"].to_numpy(dtype=float)
        ax.bar(x, estimates, width=width * 0.92, color=COLORS[name], hatch=HATCHES[name],
               edgecolor=HATCH_EDGE, linewidth=0.55, zorder=2)
        ax.vlines(x, low, high, color="#202020", linewidth=1.0, zorder=4)
        ax.hlines(low, x - cap, x + cap, color="#202020", linewidth=1.0, zorder=4)
        ax.hlines(high, x - cap, x + cap, color="#202020", linewidth=1.0, zorder=4)
    if show_title:
        ax.set_title(title, fontsize=13, pad=7)
    ax.set_xticks(centers, panel["order_labels"])
    ax.set_xlabel("History-order comparison" if panel["metric"] == "order_gain" else "Markov order",
                  fontsize=11.5)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.65, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#888888")
    ax.tick_params(axis="both", labelsize=11, length=3.5, color="#777777")
    if panel["metric"] != "perplexity":
        ax.axhline(0, color="#555555", linewidth=0.9, zorder=1)


def panel_rows(data: pd.DataFrame, panel: dict) -> pd.DataFrame:
    selected = []
    for scenario, _ in SCENARIOS:
        frame = select(data, panel, scenario).copy()
        frame.insert(0, "panel", panel["key"])
        selected.append(frame)
    return pd.concat(selected, ignore_index=True)


def draw_component(fig: plt.Figure, axes, data: pd.DataFrame, panel: dict,
                   *, combined: bool = False, show_titles: bool = True) -> None:
    axes = list(axes)
    axes[1].sharey(axes[0])
    selected = panel_rows(data, panel)
    for index, (ax, (scenario, title)) in enumerate(zip(axes, SCENARIOS)):
        frame = selected[selected["scenario"] == scenario]
        draw_axis(ax, frame, panel, title, compact=combined, show_title=show_titles)
        if ax is axes[0]:
            ax.set_ylabel(panel["ylabel"], fontsize=9 if combined else 10)
        else:
            ax.set_ylabel("")
    if combined:
        axes[1].tick_params(axis="y", labelleft=False)
    both = pd.concat([select(data, panel, scenario) for scenario, _ in SCENARIOS])
    low = float(min(0.0, both["ci_low"].min()))
    high = float(max(0.0, both["ci_high"].max()))
    padding = 0.06 * (high - low)
    axes[0].set_ylim(0 if panel["metric"] == "perplexity" else low - padding,
                     high + padding)


def save_upload_component(data: pd.DataFrame, panel: dict, upload: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.4), sharey=True)
    selected = {scenario: select(data, panel, scenario) for scenario, _ in SCENARIOS}
    for ax, (scenario, title) in zip(axes, SCENARIOS):
        draw_axis(ax, selected[scenario], panel, title)
    axes[0].set_ylabel(panel["ylabel"], fontsize=10.5)
    low = float(min(0.0, min(values.ci_low.min() for values in selected.values())))
    high = float(max(0.0, max(values.ci_high.max() for values in selected.values())))
    padding = 0.07 * (high - low)
    axes[0].set_ylim(0 if panel["metric"] == "perplexity" else low - padding,
                     high + padding)
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", labelleft=False)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.82, bottom=0.23, wspace=0.08)
    fig.savefig(upload / f"{panel['key']}.pdf", facecolor="white")
    plt.close(fig)


def legend_handles(categories: list[str]):
    return [Patch(facecolor=COLORS[name], edgecolor=HATCH_EDGE, linewidth=0.55,
                  hatch=HATCHES[name], label=LABELS[name])
            for name in categories]


MODELS = ["Pooled", "GeneralCargo", "Container", "RoRo", "DryBulk", "Tanker"]
KL_LABELS = ["Pooled", "General cargo", "Container", "Ro-Ro", "Dry bulk", "Tanker"]


def draw_matrix(ax, values, norm, cmap):
    edges = np.arange(7, dtype=float) - 0.5
    im = ax.pcolormesh(edges, edges, values, cmap=cmap, norm=norm,
                       shading="flat", rasterized=False, snap=True)
    im.set_rasterized(False)
    ax.invert_yaxis()
    ax.set_xticks(range(6), KL_LABELS, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(6), KL_LABELS)
    ax.tick_params(length=0, pad=6, labelsize=9.5)
    ax.set_xticks(np.arange(-.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 6, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines[:].set_visible(False)
    for i in range(6):
        for j in range(6):
            val = values[i, j]
            label = "0" if i == j else ("<0.01" if 0 < val < .005 else f"{val:.2f}")
            rgb = cmap(norm(val))[:3]
            luminance = .2126 * rgb[0] + .7152 * rgb[1] + .0722 * rgb[2]
            ax.text(j, i, label, ha="center", va="center", fontsize=10,
                    color="white" if luminance < .52 else "#17212b")
    return im


def render_markov(out: Path):
    directory = out / "si/markov_validation"
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"hatch.linewidth":0.65})
    data = pd.read_csv(DATA / "markov_validation_summary.csv")
    for panel in PANELS:
        save_upload_component(data, panel, directory)
    panel = PANELS[0]
    fig = plt.figure(figsize=(6.45, 0.42))
    handles = legend_handles(panel["types"])
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False,
               fontsize=10.5, columnspacing=1.1, handlelength=1.2, handletextpad=0.5)
    fig.savefig(directory / "markov_type_legend.pdf", facecolor="white",
                bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    data = pd.read_csv(DATA / "markov_pairwise_kl.csv")
    required = {"scope", "k", "model_x", "model_y", "kl_nats"}
    if required - set(data.columns):
        raise ValueError("Pairwise KL data have missing columns")
    if len(data) != 288 or data.duplicated(["scope", "k", "model_x", "model_y"]).any():
        raise ValueError("Expected one complete 6 by 6 matrix per scope and history length")
    if not np.isfinite(data.kl_nats).all() or (data.kl_nats < 0).any():
        raise ValueError("KL values must be finite and nonnegative")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.titlesize": 13, "axes.labelsize": 11,
    })

    vmax = np.ceil(float(data.kl_nats.max()))
    norm = Normalize(vmin=0, vmax=vmax)
    cmap = plt.get_cmap("Blues")
    for scope in ("all", "top50"):
        for k in range(4):
            chosen = data.loc[data.scope.eq(scope) & data.k.eq(k)]
            values = chosen.pivot(index="model_x", columns="model_y", values="kl_nats").loc[MODELS, MODELS].to_numpy()
            single = plt.figure(figsize=(5.3, 4.6))
            single_ax = single.add_axes([.19, .22, .62, .71])
            single_im = draw_matrix(single_ax, values, norm, cmap)
            colour_ax = single.add_axes([.85, .22, .025, .71])
            colour_bar = single.colorbar(single_im, cax=colour_ax, ticks=np.arange(vmax + 1))
            colour_bar.set_label("KL divergence (nats)", fontsize=10, labelpad=9)
            colour_bar.ax.tick_params(labelsize=9)
            colour_bar.outline.set_visible(False)
            if colour_bar.solids is not None:
                colour_bar.solids.set_rasterized(False)
            single.savefig(directory / f"markov_kl_{scope}_k{k}.pdf", dpi=300, facecolor="white",
                           bbox_inches="tight", pad_inches=.025)
            plt.close(single)


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .8, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def render_recovery(out: Path):
    OUT = out / "si/figure_validation"
    OUT.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(DATA / "ever_given_weekly_port_recovery.csv")
    selected = ["Jeddah", "Aqaba", "King Abdullah Port"]
    weeks = np.arange(-2, 3)
    BLUE, BLACK = "#2878B5", "#111111"
    plt.rcdefaults()
    style()
    fig, axes = plt.subplots(1,3,figsize=(10.2,3.5),sharey=True)
    fig.subplots_adjust(left=.075,right=.99,top=.85,bottom=.31,wspace=.14)
    mid = 7*weeks+3
    for ax, port in zip(axes, selected):
        r = df[df.portwatch_name.eq(port)]
        ax.axvspan(0,6.5,color='#EAEAEA',zorder=0)
        ax.axvline(0,color='.65',lw=.65,zorder=0)
        ax.axhline(0,color='.5',lw=.65,zorder=1)
        for source,color,marker,ls,lw in [
            ('PortWatch',BLACK,'o','-',1.6),
            ('Model with closure',BLUE,None,'-',1.7),
            ('Model open control','#B76517',None,(0,(3,2)),1.25),
        ]:
            vals=r[r.source.eq(source)].set_index('week_index').loc[weeks]
            ax.plot(mid,vals.deviation_percent,color=color,marker=marker,ms=3,ls=ls,lw=lw,zorder=3)
        ax.set_title(port,loc='left',fontsize=10.5,pad=10)
        ax.set_xlim(-13,19)
        ax.set_xticks([-11,3,17],['12 Mar','26 Mar','9 Apr'],fontsize=7.7)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.17,lw=.55)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel('Weekly calls vs. fitted expectation (%)',fontsize=9)
    fig.supxlabel('Date in 2021',fontsize=9,y=.16)
    handles=[Line2D([],[],color=BLACK,lw=1.6,marker='o',ms=3,label='Observed arrivals'),
             Line2D([],[],color=BLUE,lw=1.7,label='Model with shock'),
             Line2D([],[],color='#B76517',lw=1.25,ls=(0,(3,2)),label='Model without shock'),
             plt.Rectangle((0,0),1,1,facecolor='#EAEAEA',label='Ever Given incident')]
    fig.legend(handles=handles,ncol=4,loc='lower center',bbox_to_anchor=(.53,.045),frameon=False,fontsize=8,handlelength=1.7,columnspacing=1.3)
    fig.savefig(OUT/'06_port_recovery.pdf')
    plt.close(fig)
