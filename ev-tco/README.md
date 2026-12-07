# EV vs Gas: Total Cost of Ownership

CS 439 project (Siya Goyal, Harshit Patel). Question: when do electric vehicles
cost less to own than comparable gas cars, and which factors decide it?

## Setup

```bash
git clone <your-repo-url> && cd ev-tco
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Requires Python 3.10 or newer.

## Run

Step 1: download and summarize the FuelEconomy.gov vehicles data.

```bash
python -m ev_tco.fetch_vehicles
```

Raw downloads are saved to `data/raw/` (git-ignored; rerun the scripts to regenerate).

## Project layout

```
src/ev_tco/       package code (one module per pipeline stage)
data/raw/         downloaded source files (not committed)
data/clean/       cleaned tables (not committed)
notebooks/        exploratory analysis
```

## Data sources

| Source | Used for | Access |
|---|---|---|
| FuelEconomy.gov vehicles (DOE/EPA) | vehicle specs, MPG/MPGe, kWh per 100 mi | public CSV |
| EIA Open Data API | state electricity prices, regional gas prices | free API key |

API keys are read from environment variables (never commit them).
