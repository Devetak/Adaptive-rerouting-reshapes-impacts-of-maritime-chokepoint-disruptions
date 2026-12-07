# Adaptive rerouting reshapes impacts of maritime chokepoint disruptions

This replication package contains the TIDES model, its input data, and the scripts and data used to reproduce the manuscript figures.

| Folder | Contents |
| --- | --- |
| `model/` | C++ simulation engine and Python interface. |
| `model/data/` | Eight files for the standard run, including the network, port legend, five vessel-type Markov tables and model settings. |
| [`figures/`](figures/) | The 27 submission figures as individual vector PDFs, in manuscript order. |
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

Install pdfLaTeX with the `a4wide`, `graphicx`, `overpic`, `subcaption` and `preview` packages. Run these commands in the same Python environment.

```sh
python -m pip install -r plotting/requirements.txt
python plotting/rebuild.py --output figures
```

This command reproduces all 27 figures in *Adaptive rerouting reshapes impacts of maritime chokepoint disruptions*. In `figures/`, files `Figure_01.pdf`–`Figure_05.pdf` are main Figures 1–5. Files `Figure_06.pdf`–`Figure_27.pdf` are Supplementary Figures 1–22, in manuscript order.

Supplementary Figures 20–22 (`Figure_25.pdf`–`Figure_27.pdf`) show mean waiting time before port service at Singapore, Rotterdam and Houston during and after the 30-day Malacca, Suez and Panama closures. The scripts read the saved waiting times in hours from `plotting/data/modules/operations/data/port_wait_profiles.csv.gz`.
