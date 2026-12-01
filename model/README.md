# TIDES model

TIDES is the shipping model used in the manuscript *Adaptive rerouting reshapes impacts of maritime chokepoint disruptions*.

## Requirements

- Python 3.10 or later
- CMake 3.20 or later
- C11 and C++20 compilers
- Boost headers

## Build and install

Run these commands from the `model/` folder.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
```

## Smoke run

This example uses the manuscript settings with one ship of each of the five vessel types and runs for 0.1 model days. The example prints `Smoke run passed` on success.

```sh
python -I - <<'PYCODE'
from dataclasses import replace
import tides

config = tides.load_preset()
config.seed = 1
config.endtime = 0.1
config.ship_type_configs = [replace(ship, count=1) for ship in config.ship_type_configs]
result = tides.run(config, report="ship", cutoff_time=0.1)
assert result.exit_code == 0
print("Smoke run passed")
PYCODE
```
