# EV vs. Gas Total Cost of Ownership

CS 439 project comparing electric vehicles with matched gasoline vehicles.
The analysis estimates fuel-only break-even and five-year total cost of
ownership (TCO), with an eight-year resale sensitivity.

Harshit Patel and Siya Goyal, CS 439.

## Key results (12,000 mi/year, 49 states, 17 pairs)

- Fuel only: EV fuel cost is lower in all 833 pair-state comparisons. Median
  price-and-fuel break-even is 3.7–16.0 years among the 16 pairs with an EV
  price premium; the Prologue has no premium and a 0-year break-even.
- Five-year TCO: gas is cheaper at the median in all 17 pairs. The median
  pair-level EV-minus-gas gap is +$9,809. The Prologue is cheaper than the
  Pilot in Washington only.
- Sensitivity: no tested case changes the positive overall median gap.
  Among sourced assumption changes, insurance parity and equal resale reduce
  it most; the $7,500 credit case is hypothetical. Some pairs change sign.
- Eight-year TCO: gas is cheaper at the median in all pairs under both
  explicitly assumed resale scenarios; these are sensitivities, not sourced
  forecasts.

## Setup

From the repository root, create the local EIA key file:

```bash
cp ev-tco/.env.example ev-tco/.env
# Windows PowerShell: Copy-Item ev-tco/.env.example ev-tco/.env
```

Replace `your_key_here` in `ev-tco/.env` with a free key from
[EIA Open Data](https://www.eia.gov/opendata/). Keep `.env` private; it is
ignored by Git. Environment variables also work.

Then install the project from `ev-tco/`:

```bash
cd ev-tco
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e .
```

If `import ev_tco` fails after `pip install -e .`, make the source package
available to Python from this directory:

```bash
export PYTHONPATH=src             # macOS/Linux
# Windows PowerShell: $env:PYTHONPATH = "src"
```

## Run

Run commands from `ev-tco/`. To download and rebuild the source data:

```bash
python -m ev_tco.fetch_vehicles
python -m ev_tco.explore_vehicles
python -m ev_tco.clean_vehicles --year 2026
python -m ev_tco.fetch_electricity
python -m ev_tco.fetch_gasoline
python -m ev_tco.state_energy
python -m ev_tco.eda_plots
python -m ev_tco.fuel_cost
```

Then run the ownership analyses and tests:

```bash
python -m ev_tco.check_inputs
python -m ev_tco.breakeven --miles 12000
python -m ev_tco.tco --miles 12000
python -m ev_tco.sensitivity --miles 12000
python -m ev_tco.models
python -m unittest discover -s tests
```

The first data run requires internet access and an EIA key. Fetch commands
reuse files already cached in `ev-tco/data/raw/` on later runs.

## Data and outputs

Vehicle matches, sourced MSRP values, and cost assumptions are in
`ev-tco/data/manual/`. MSRP and assumption rows include source URLs and notes.
Pair 9 (Genesis Electrified G80) is excluded because Genesis discontinued it
in the U.S. after model year 2024, so no 2026 MSRP exists. Alaska and Hawaii
are flagged low-confidence and excluded from headline summaries. Headline
TCO and break-even tables use 12,000 miles/year; the descriptive regression
also evaluates five mileage levels from 6,000 to 18,000 miles/year.

The five-year TCO is the headline. Insurance and maintenance use national
powertrain averages; five-year resale uses broad EV/gas retention estimates.
The eight-year results are labeled sensitivities, not sourced forecasts. See
`ev-tco/data/manual/cost_assumptions.csv` for source details and limitations.
The analysis assumes home charging and fixed energy prices, and excludes
financing, taxes, and discounting.

The model comparison predicts the five-year EV-minus-gas TCO gap across the
same five mileage levels from energy prices, annual mileage, purchase premium,
vehicle class, and efficiency. It compares intercept-only, mileage-only OLS,
full OLS, ridge, and random forest using five-fold cross-validation grouped
separately by vehicle pair and state. The results CSV reports RMSE, MAE, and
R²; a second CSV reports errors by pair.

Small result CSVs for the headline analyses:

- [Fuel-only state results](ev-tco/data/clean/breakeven_price_fuel_only_pairs_states_12000mi.csv)
- [Five-year TCO sensitivity by pair](ev-tco/data/clean/tco_5yr_sensitivity_pairs_12000mi.csv)
- [Five-year TCO sensitivity summary](ev-tco/data/clean/tco_5yr_sensitivity_summary_12000mi.csv)

Model comparison outputs:

- [Cross-validation metrics](ev-tco/data/clean/tco_model_comparison_results.csv)
- [Errors by pair](ev-tco/data/clean/tco_model_errors_by_pair.csv)
- [Model comparison figure](ev-tco/figures/06_tco_model_comparison.png)

Other raw downloads and generated outputs remain git-ignored and can be
regenerated with the commands above. Figures are saved in `ev-tco/figures/`.

## Sources

- [FuelEconomy.gov](https://www.fueleconomy.gov/) — vehicle specifications
  and efficiency.
- [EIA Open Data](https://www.eia.gov/opendata/) — state electricity and
  gasoline prices.
- Consumer Reports, Insurify, and the University of Michigan study — cost
  assumptions; individual references are recorded in
  `ev-tco/data/manual/cost_assumptions.csv`.
- Manufacturer and FuelEconomy.gov vehicle pages — MSRP sources recorded per
  vehicle in `ev-tco/data/manual/msrp_manual.csv`.
