from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PORTS = [("Singapore", "Singapore_SGP_port1201"), ("Rotterdam", "Rotterdam_NLD_port1114"), ("Houston", "Houston_USA_port481")]

SCENARIOS = [("Malacca", "malacca", "#3B86A8", ":", "^"), ("Suez", "suez", "#1769AA", "-", "o"), ("Panama", "panama", "#183A5A", "--", "s")]
SHOCK_DAY = 1200

def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: render_arrival_matrix.py OUTPUT_DIR")
    out = Path(sys.argv[1]).resolve() / "figures/figure_2/port_scenario_matrix.pdf"
    d = pd.read_csv(HERE / "data/figure2_series.csv.gz")
    d = d[d.day.between(1150, 1300)]
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 5.8), sharex=True, sharey=True)
    for ri, (port, _) in enumerate(PORTS):
        for ci, (label, scenario, color, linestyle, marker) in enumerate(SCENARIOS):
            ax = axes[ri, ci]
            s = d[(d.port == port) & (d.scenario == scenario)]
            values = s.pivot(index="seed", columns="day", values="normalized_calls").sort_index()
            values = values.reindex(columns=list(range(1150, 1301))).to_numpy(float)
            if values.shape != (50, 151):
                raise ValueError(f"Expected 50 seeds by 151 days for {port}/{scenario}, got {values.shape}")
            x = np.arange(1150, 1301)
            ax.fill_between(x, np.nanpercentile(values, 10, axis=0), np.nanpercentile(values, 90, axis=0), color=color, alpha=.18, linewidth=0)
            ax.plot(x, np.nanmean(values, axis=0), color=color, linestyle=linestyle, linewidth=2.1, marker=marker, markevery=15, markersize=3)
            ax.axhline(1, color="#777777", linewidth=.8, linestyle="--", alpha=.8)
            ax.axvspan(SHOCK_DAY, SHOCK_DAY+20, color="#d9d9d9", alpha=.75, linewidth=0)
            ax.text(SHOCK_DAY+10, 1.27, "Closure", ha="center", va="top", rotation=90, fontsize=9, color="#666666")
            ax.set_xlim(1150, 1300); ax.set_ylim(.65, 1.30); ax.set_yticks(np.arange(.7, 1.31, .1))
            ax.grid(True, linestyle="--", linewidth=.55, alpha=.35)
            if ri == 0: ax.set_title(label, fontsize=20, pad=8)
            if ci == 0: ax.set_ylabel(port, fontsize=19, rotation=90, labelpad=24)
            if ri < 2: ax.tick_params(labelbottom=False)
            if ci > 0: ax.tick_params(labelleft=False)
    fig.supxlabel("Simulation day", fontsize=20, y=.04)
    fig.subplots_adjust(left=.12, right=.985, top=.90, bottom=.14, wspace=.02, hspace=.03)
    bottom_axes = axes[-1, :]
    edge_hidden = {0: {-1}, 1: {0, -1}, 2: {0}}
    for col, hide in edge_hidden.items():
        labels = bottom_axes[col].get_xticklabels()
        for index in hide:
            if labels: labels[index].set_visible(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out); plt.close(fig)

if __name__ == "__main__":
    main()
