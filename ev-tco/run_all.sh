#!/usr/bin/env bash
set -e

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" -m ev_tco.fetch_vehicles
"$PYTHON" -m ev_tco.explore_vehicles
"$PYTHON" -m ev_tco.clean_vehicles --year 2026
"$PYTHON" -m ev_tco.fetch_electricity
"$PYTHON" -m ev_tco.fetch_gasoline
"$PYTHON" -m ev_tco.state_energy
"$PYTHON" -m ev_tco.eda_plots
"$PYTHON" -m ev_tco.fuel_cost
"$PYTHON" -m ev_tco.check_inputs
"$PYTHON" -m ev_tco.breakeven --miles 12000
"$PYTHON" -m ev_tco.tco --miles 12000
"$PYTHON" -m ev_tco.sensitivity --miles 12000
"$PYTHON" -m ev_tco.models
"$PYTHON" -m unittest discover -s tests
