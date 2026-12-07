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
python plotting/rebuild.py --output rebuilt_figures
```

This command renders 27 figure PDFs from the bundled data in `rebuilt_figures/`. The [submission PDFs](figures/) preserve the final manuscript lettering and spacing. In both folders, files `Figure_01.pdf`–`Figure_05.pdf` are main Figures 1–5. Files `Figure_06.pdf`–`Figure_27.pdf` are Supplementary Figures 1–22, in manuscript order.

Supplementary Figures 20–22 (`Figure_25.pdf`–`Figure_27.pdf`) show mean waiting time before port service at Singapore, Rotterdam and Houston during and after the 30-day Malacca, Suez and Panama closures. The scripts read the saved waiting times in hours from `plotting/data/modules/operations/data/port_wait_profiles.csv.gz`.

Figure 4 and Supplementary Figures 15–17 use the corrected warning-only simulations. Ships know the closure start and plan for an indefinite closure until they observe reopening. The standard-speed runs cover 13 closure durations with 50 seeds each. The 20% higher-speed runs use the same 50 seeds for closures of 2, 10 and 30 days.

The inputs for Supplementary Tables 7 and 10 are in `plotting/data/modules/loss/data/`. For the global 50-day information comparison in Table 7, use `peak_seed_summary.csv` (`plot_region=Total`, peak shortfall as a fraction) and `aggregate_loss.csv` (`region=World`, net loss in shipping-days). For Table 10, select `scenario=suez_panama_malacca`, `region=World` and `ship_class=Total` in `aggregate_loss.csv` and subtract the standard-speed loss from the higher-speed loss for each regime and duration. The corrected warning-only rows in this file have `knowledge=predictable-beginning` and `dataset=warning_only_v12`.
