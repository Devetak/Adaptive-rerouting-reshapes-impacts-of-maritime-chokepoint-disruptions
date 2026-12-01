from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SHIP_TYPES = ("GeneralCargo", "Container", "RoRo", "DryBulk", "Tanker", "CapacityWeightedTotal")
SHOCK_DAY = 1200


def render_malacca_30d_saved(summary_path: Path, out: Path):

    from matplotlib.patches import Patch

    plt.rcdefaults()
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    values = pd.read_csv(summary_path)
    days = np.arange(1150, 1301)
    titles = ("General cargo", "Container", "Ro-Ro", "Dry bulk", "Tanker", "All vessels")
    color = "#0072B2"
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.6), sharex=True, sharey=True)
    for ax, ship_type, title in zip(axes.flat, SHIP_TYPES, titles):
        profiles = {}
        for scenario in ("control", "malacca30"):
            q = values[(values.scenario == scenario) & (values.ship_type == ship_type)].sort_values("day")
            if len(q) != len(days) or not np.array_equal(q.day.to_numpy(), days) or (q.n_seeds != 50).any():
                raise ValueError(f"Incomplete saved Figure 24 profile: {scenario}/{ship_type}")
            profiles[scenario] = q
        ax.axvspan(0, 30, facecolor="#e6e6e6", zorder=0)
        for scenario, shade, label, linestyle, width, alpha in (
            ("control", "#525252", "Open strait", "--", 1.25, .10),
            ("malacca30", color, "Malacca closure", "-", 1.7, .16),
        ):
            q = profiles[scenario]
            x = days - SHOCK_DAY
            ax.fill_between(x, q.q10.to_numpy(float), q.q90.to_numpy(float),
                            color=shade, alpha=alpha, linewidth=0)
            ax.plot(x, q["mean"].to_numpy(float), color=shade, linewidth=width,
                    linestyle=linestyle, label=label)
        ax.set_title(title, fontsize=11, pad=4)
        ax.set_xlim(days[0] - SHOCK_DAY, days[-1] - SHOCK_DAY)
        ax.set_xticks([-30, 0, 30, 60, 90])
        ax.tick_params(axis="both", labelsize=9, length=3)
        ax.grid(axis="y", linestyle=":", linewidth=.55, color="#a9a9a9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    upper = 60 * np.ceil(max(ax.dataLim.ymax for ax in axes.flat) / 60)
    axes[0, 0].set_yticks(np.arange(0, upper + 1, 60))
    axes[0, 0].set_ylim(0, upper)
    fig.supylabel("Mean wait for service (minutes)", x=.012, y=.55, fontsize=11)
    fig.supxlabel("Days from the start of the closure", y=.107, fontsize=11)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#e6e6e6", label="Strait closed (days 0–30)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.52, .002),
               ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.085, right=.985, top=.94, bottom=.22, wspace=.12, hspace=.28)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "malacca_30d_global_wait.pdf", bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)
