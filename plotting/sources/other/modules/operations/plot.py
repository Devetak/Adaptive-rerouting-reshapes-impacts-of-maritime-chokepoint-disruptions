import argparse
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
                raise ValueError(f"Incomplete global waiting-time profile: {scenario}/{ship_type}")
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


def render_port_wait_grid(data, path):
    ports = ("Singapore", "Rotterdam", "Houston")
    scenarios = (
        ("Malacca", "malacca30", "#3B86A8", ":"),
        ("Suez", "suez30", "#1769AA", "-"),
        ("Panama", "panama30", "#183A5A", "--"),
    )
    days = np.arange(-30, 130)
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 5.8), sharex=True)
    for row, port in enumerate(ports):
        port_data = data[data.port == port]
        upper = max(port_data.wait_hours.max() * 1.08, 0.05)
        for column, (label, scenario, color, linestyle) in enumerate(scenarios):
            profile = port_data[port_data.scenario == scenario].sort_values("day_since_closure")
            if not np.array_equal(profile.day_since_closure.to_numpy(), days):
                raise ValueError(f"Incomplete port waiting-time profile for {port}/{scenario}: {path.name}")
            ax = axes[row, column]
            ax.axvspan(0, 30, color="#d9d9d9", alpha=.75, linewidth=0, zorder=0)
            ax.plot(days, profile.wait_hours, color=color, linewidth=2.0, linestyle=linestyle, zorder=2)
            ax.set_xlim(-30, 129)
            ax.set_ylim(0, upper)
            ax.grid(True, linestyle="--", linewidth=.55, alpha=.35, zorder=1)
            ax.set_xticks([-30, 0, 30, 60, 90, 120])
            if row == 0:
                ax.set_title(label, fontsize=16, pad=7)
            if column == 0:
                ax.set_ylabel(port, fontsize=16, rotation=90, labelpad=20)
                if row < 2:
                    ax.get_yticklabels()[-1].set_visible(False)
            if row < 2:
                ax.tick_params(labelbottom=False)
            if column > 0:
                ax.tick_params(labelleft=False)
    fig.supylabel("Mean waiting time (hours)", fontsize=13, x=.018)
    fig.supxlabel("Days relative to closure start", fontsize=14, y=.035)
    fig.subplots_adjust(left=.14, right=.985, top=.90, bottom=.14, wspace=.02, hspace=.12)
    for column, hidden in enumerate(((-1,), (0, -1), (0,))):
        labels = axes[-1, column].get_xticklabels()
        for index in hidden:
            labels[index].set_visible(False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output / "si/queues"
    data = Path(__file__).parent / "data"
    render_malacca_30d_saved(data / "figure24_global_wait_profiles.csv", output)
    profiles = pd.read_csv(data / "port_wait_profiles.csv.gz")
    vessel_groups = (
        ("AllVessels", "all_vessels"), ("Tanker", "tanker"),
        ("GeneralCargo", "general_cargo"), ("Container", "container"),
        ("RoRo", "ro_ro"), ("DryBulk", "dry_bulk"),
    )
    for ship_type, slug in vessel_groups:
        render_port_wait_grid(profiles[profiles.ship_type == ship_type], output / f"{slug}_waiting_time_3x3.pdf")


if __name__ == "__main__":
    main()
