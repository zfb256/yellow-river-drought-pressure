# Drought pressures and responses in the Yellow River Basin

Code for the manuscript "Evaporative demand and seasonal controls on drought propagation in the
Yellow River Basin". Running it from the raw data reproduces the result tables in `data/processed` and Figs. 1-6 in `paper/figures`.

## Data

Download these datasets and place them under `data/` with the folder names below. The data
are not redistributed here.

| Folder | Dataset |
|---|---|
| `data/cmfd/raw` | CMFD v2.0 monthly 0.1 degree forcing, 1951-2024 (TPDC) |
| `data/hydromlyr` | HydroMLYR catchment boundaries, attributes, meteorology and streamflow (TPDC) |
| `data/gleam/SMrz` | GLEAM v4.3a monthly root-zone soil moisture |
| `data/grun` | G-RUN ENSEMBLE, `G-RUN_ENSEMBLE_MMM.nc` |
| `data/era5land/monthly` | ERA5-Land monthly fields, including snow depth water equivalent (precipitation and snow comparisons only) |
| `data/cpc` | CPC global unified gauge precipitation (homogeneity check) |

## Environment

Python 3.12 with `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Other package versions should give closely matching but not necessarily identical results.

## Running

```powershell
.\run_release.ps1 -Python .venv\Scripts\python.exe
```

or `python scripts/run_all.py`. `-From N` resumes at step N. A full run takes about 45 minutes on a laptop CPU.

| Step | Script | Output |
|---|---|---|
| Catchment means | aggregate_products.py, aggregate_basins.py, aggregate_grun.py | data/processed/*_basin_monthly.csv |
| Data checks | drought_indices.py, check_homogeneity.py, pet_check.py, validation.py | comparison tables and logs |
| Indices and ABCD | drought_indices_v2.py | drought_indices_v2.csv, abcd_params.csv |
| Catchment overlap | nested_basins.py | nonnested_basins.csv |
| Pressures and responses | mechanism_analysis.py, mechanism_robustness.py, mechanism_undammed.py | mechanism_*.csv, response_*.csv |
| Trend removal | counterfactual.py (also with --snow-shift=-1 and 1) | counterfactual_*.csv |
| Trend checks and PET drivers | demand_checks.py, pet_drivers.py | demand_share_*.csv, pet_*.csv |
| Reviewer checks | revision_checks.py, revision_forcing.py, revision_snow_lowflow.py | revision_*.csv (calibration, prospective check, station forcing, PET interventions, elevation split, snow and gauged drought months) |
| Figures | study_figures.py, make_mechanism_figures.py | paper/figures |
| Checks | check_mechanisms.py | consistency report |

