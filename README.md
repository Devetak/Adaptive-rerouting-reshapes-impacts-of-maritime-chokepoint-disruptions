# Adaptive rerouting reshapes impacts of maritime chokepoint disruptions

This replication package contains the TIDES model, its input data, and the scripts and data used to reproduce the manuscript figures.

| Folder | Contents |
| --- | --- |
| `model/` | C++ simulation engine and Python interface. |
| `model/data/` | Eight files for the standard run, including the network, port legend, five vessel-type Markov tables and model settings. |
| `plotting/` | Figure scripts, layouts and the two model illustrations. The scripts read the saved figure inputs in `plotting/data/`. |

## How to run

Run the commands below from this folder on macOS or Linux. Use Python 3.11 for the model and figures. Building the model requires CMake 3.20 or later, a C/C++ compiler with C++20 support, and Boost headers.

### Run the model

Create a Python environment and install the model into it.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install ./model
```

This example starts the full fleet and counts completed port calls over seven model days. The preset schedules the Suez closure for day 1200, so this short run shows traffic before the closure.

```sh
python - <<'PY'
import tides

config = tides.load_preset()
config.seed = 17
config.endtime = 7
result = tides.run(config, report="port", cutoff_time=0)
calls = sum(day.total for port in result.port_report.ports for day in port.days)
print(f"Completed port calls: {calls}")
PY
```

### Generate the figures

Install pdfLaTeX with the `a4wide`, `graphicx`, `subcaption` and `preview` packages. Run these commands in the same Python environment.

```sh
python -m pip install -r plotting/requirements.txt
python plotting/rebuild.py --output figures
```

This command reproduces the 24 figures for *Adaptive rerouting reshapes impacts of maritime chokepoint disruptions*. It writes `Figure_01.pdf` through `Figure_24.pdf` to `figures/`. Figures 1–5 appear in the main text and Figures 6–24 in the supplementary information.
