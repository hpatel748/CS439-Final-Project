cd ev-tco
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m ev_tco.fetch_vehicles

python -m src/ev-tco/src/ev_tco/fetch_vehicles

python -m src/ev-tco/src/ev_tco/explore_vehicles

python3
//then paste:
from ev_tco import config
from ev_tco.fetch_vehicles import ZIP_NAME, load_vehicles
df = load_vehicles(config.DATA_RAW / ZIP_NAME)
print(list(df.columns))
print(df[(df.make == "Tesla") & (df.year == 2025)][["model", "baseModel", "VClass", "comb08"]].to_string())

python -m src/ev-tco/src/ev_tco/clean_vehicles

python -m src/ev-tco/src/ev_tco/list_gas_models

python -m fetch_electricity

python -m fetch_gasoline

python -m eda_plots

python -m state_energy

python -m fuel_cost