# Drought pressures and responses in the Yellow River Basin

Code for the manuscript "Evaporative demand and seasonal controls on drought propagation in the
Yellow River Basin". Running it from the raw data reproduces the result tables in `data/processed` and Figs. 1-6 in `paper/figures`.

## Data

Download these datasets and place them under `data/` with the folder and file names below. The
data are not redistributed here. Regional subsets cover 32-42 N, 95-120 E.

| Folder | Files | Dataset |
|---|---|---|
| `data/cmfd/raw` | `{prec,temp,shum,pres,srad,lrad,wind}_CMFD_V0200_B-01_01mo_010deg_195101-202412.nc` | CMFD v2.0 monthly 0.1 degree forcing, 1951-2024 (TPDC) |
| `data/hydromlyr` | `0_basin_boundary/*.shp`, `1_data/<basin>/`, `natural_basins.txt` | HydroMLYR catchment boundaries, meteorology, streamflow and the GRanD-based list of 54 catchments without dams, all as distributed (TPDC) |
| `data/gleam/SMrz` | `SMrz_<year>_yrb.nc`, 1980-2024 | GLEAM v4.3a monthly root-zone soil moisture, regional subset of `SMrz_<year>_GLEAM_v4.3a_MO.nc` |
| `data/grun` | `G-RUN_ENSEMBLE_MMM.nc` | G-RUN ENSEMBLE |
| `data/era5land/monthly` | `era5land_monthly_<year>.nc`, 1950-2025 | ERA5-Land monthly means: total precipitation, 2 m temperature and dewpoint, total and potential evaporation, runoff (total, surface, subsurface), soil water layers 1-3, snow depth water equivalent, surface net solar radiation, 10 m wind components |
| `data/era5land/monthly_extra` | `era5land_monthly_<year>.nc`, 1950-2025 | ERA5-Land surface net thermal radiation (`str`) |
| `data/cpc/monthly` | `cpc_precip_<year>.nc`, 1979-2025 | CPC Global Unified gauge precipitation, monthly totals of the daily fields (homogeneity check) |

ERA5-Land and CPC are used only for evaluation and data checks, not to drive the analysis.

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

or `python scripts/run_all.py`. To resume, use `-From N` (step number) with `run_release.ps1` or `--from STAGE` (stage name, e.g. `revision`) with `run_all.py`. A full run takes about 45 minutes on a laptop CPU.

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

