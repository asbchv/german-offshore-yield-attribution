# german-offshore-yield-attribution

**Why German offshore wind farms lose yield: wakes, grid or the wind?**
An attribution study on open data, 2016–2025, with hourly data to October 2026.

This repository contains the code, result tables and figures for the independent working paper by Aleksei Subachev. The paper has not undergone peer review.

## How to cite

- **Working paper (v1.0)** — Subachev, A. (2026). *Attribution of offshore wind yield losses in the German Bight on open data: wind variability, grid curtailment and inter-farm wakes, 2016–2026*. Zenodo. [10.5281/zenodo.25425028](https://doi.org/10.5281/zenodo.25425028)
- **Software (v1.0.0, 19 December 2026)** — Subachev, A. (2026). *German Bight offshore wind yield attribution on open data, 2016–2026*. Zenodo. [10.5281/zenodo.25424859](https://doi.org/10.5281/zenodo.25424859)

## Scope
Annual EEG feed-in covers 2016–2025. The hourly baseline covers 2017–2021; the hourly after-periods are
January 2023 – October 2024 and 1 January – 20 October 2026 (UTC). November 2024 – December 2025 is excluded from
the hourly comparison. Annual losses weight the hourly estimates by the wind climate of the after-periods; they are
not observations of a complete 2026. The headline numbers of the paper are in
`data/processed/wake/publication_results.csv`; the main intervals hold the screening of hours fixed across the
bootstrap draws and are conditional on it and on the sector definitions.

The MIT licence covers the code. The data come from providers with their own terms of use (see Data); this
repository holds only derived tables and a few values typed from official reports, and the scripts download the
rest.

## Question
Can open data show how much of the yield decline of German offshore wind farms comes from the wind year,
from curtailment ordered by the grid operator, and from wakes of newly built neighbouring farms?

## Main results
| Question | Finding | Confidence |
|---|---|---|
| Wind resource | ERA5 wind index is 1.00 in 2023 against 1.00–1.05 in 2018–2020; the wind year explains at most a few percent of the 2023 drop | High |
| Curtailment | After adding curtailed energy back, the wind-normalised capacity factor at the Dörpen-West node stays at 38% in 2022–2025; Diele and Emden-Ost decline by 1.5 and 2.0 points | High / medium |
| Residual at Büttel (Helgoland and Sylt farms) | Potential capacity factor (feed-in plus curtailment, operator capacities) falls by 12.9% from 2018–2020 to 2024–2025 for all farms and by 9.5–10.3% for a fixed cohort without Kaskasi | Conditional on capacity and curtailment allocation |
| Wake of Kaskasi on Amrumbank West | 5.5% of annual yield (95% interval 3.0–8.0%: week-block bootstrap that refits all power curves and resamples the cell weights, conditional on the screening of clean hours), about 62 GWh (34–90) and €4.8 million (2.6–6.9) a year at offshore market values; 6.3% in January 2023 – October 2024 and 3.4% (−1.5 to 8.0%) in January–October 2026, difference −2.9 points (−8.3 to +1.7), not significant; core wake sectors 3.4%; 4.4–6.3% across specifications, 5.3–5.5% across treatments of long zero-output runs | Medium to high (flat baseline, joint pre-trend test p = 0.67; short after-period) |
| Wake of Kaskasi on Nordsee Ost | 1.0% (0.3–1.9%), below engineering-model values | Low to medium |
| Engineering wake models (PyWake) | Amrumbank West 3.0–5.7% over all after-period hours; over the final clean hours TurbOPark 8.8%, the Gaussian and Jensen models 4.9–5.4% | Medium |
| Not assigned | The annual and hourly windows differ, limiting attribution of the remaining Büttel decline. Nordsee Ost loses a further 16% against the reference farms in all wind directions; availability, ageing and negative-price shutdowns are not separated | Open |
| Wake at Borkum Riffgrund 1 | Output falls 11–13% against Gode Wind after Borkum Riffgrund 2 and Merkur, most for wind from the new neighbours, but other sectors lose as well | Low to medium |

Turbine-level difference-in-differences (annual EEG data, 2016–2023): turbines nearest to the new neighbour
lose about 5% more than the farthest ones (Borkum Riffgrund 1: −5.7%, p = 0.007; Trianel Borkum 1: −5.3%,
p = 0.04; Amrumbank West: −4.6%, p = 0.08).

## Data
| Source | Content | Location |
|---|---|---|
| EEG-Bewegungsdaten (TenneT, 50Hertz), netztransparenz.de and Wayback Machine | Annual feed-in per EEG unit, 2016–2025 (per turbine to 2023) | `data/raw/eeg/<year>/` |
| Marktstammdatenregister via `open-mastr` | Turbine coordinates, capacity, commissioning, farm | `data/raw/mastr/` |
| ERA5 point time series (Copernicus CDS) | Hourly 100 m wind at 54.5N 7.75E, 54.0N 6.5E, 55.25N 7.25E and 55.25N 6.75E; 2 m and sea-surface temperature at 54.5N 7.75E; 2016 – Oct 2026 | `data/raw/era5/` |
| netztransparenz.de redispatch export | Curtailed energy per offshore grid node, 2022–2025; Büttel measures 2026 | `data/raw/redispatch/` |
| TenneT, information with market relevance – offshore (CSV export 01.01.2016–01.11.2026) | Planned and unplanned outages of offshore cables, HVDC links and platforms | `data/raw/tennet/` |
| State of Schleswig-Holstein, congestion report | Annual offshore curtailment at Büttel, 2016–2025 | `data/external/curtailment_official.csv` |
| TenneT archive "Engpassmanagement mit EE" | Curtailment intervals per farm, Oct 2021 – Feb 2022 | `data/external/` |
| Energy-Charts (Fraunhofer ISE, source EEX), CC BY 4.0 | Output per farm, hourly to 2018, 15-minute from 2019 | `data/raw/energy_charts/` |

Raw and intermediate data are not tracked; the download scripts and the manual steps below rebuild them.
ENTSO-E per-unit generation was checked and contains no wind units for Germany.

## Method
1. **Wind.** A generic power curve on hourly ERA5 wind gives a wind-year index; capacity factors are divided by it.
2. **Curtailment.** Curtailed energy is added back per grid node (potential capacity factor).
3. **Wake by wind direction.** Hourly output of a farm next to a new neighbour divided by the output of reference
   farms on the same grid node, before and after the neighbour, by 30° sector.
4. **Wake as lost expected output (main Kaskasi estimate).** For each farm a power curve by 30° sector and
   0.5 m/s bin is fitted on the ERA5 wind of its own grid cell, 2017–2021, on clean hours: no official redispatch
   at Büttel, no joint shortfall of the node's farms, no negative prices, no farm outage and no TenneT outage on a
   connection of the four farms. Wake sectors minus other sectors, after minus before, minus the same at DanTysk
   and Sandbank, per sector × 2 m/s cell; the annual loss weights the cells by their share of expected energy.
   Intervals from a week-block bootstrap. Tests: wind-speed profile, placebo dates, half-year event study,
   Kaskasi's own output state, leave-one-year-out and joint pre-trend test.
5. **Wake inside the farm.** Difference-in-differences of turbines near to and far from the new neighbour.

## Reproduce
```bash
conda env create -f environment.yml
conda activate german-offshore-yield
cp .env.example .env                              # add CDSAPI_KEY (and ENTSOE_API_KEY for the coverage check)

# downloads
python scripts/download_mastr.py                  # MaStR wind units
python scripts/download_eeg_archive.py            # EEG files 2016-2024 (2025 files: download from netztransparenz.de)
python scripts/download_era5.py                   # ERA5 100 m wind at two points
python scripts/download_era5_reference_points.py  # ERA5 at the DanTysk and Sandbank cells
python scripts/download_era5_stability.py         # ERA5 t2m and SST for the stability split
python scripts/download_energy_charts_units.py    # hourly per-farm output
# manual: redispatch exports from netztransparenz.de into data/raw/redispatch/ (incl. Redispatch_Daten_2026.csv)
# manual: TenneT outage CSV from netztransparenz.tennet.eu (Offshore, 01.01.2016-01.11.2026) into data/raw/tennet/

# annual and node level
python scripts/build_farm_panel.py                # farm x year and turbine x year tables
python scripts/wind_normalise.py                  # wind index, normalised CF
python scripts/redispatch_offshore.py             # curtailment per node
python scripts/node_potential.py                  # potential CF per node (Figure 2)
python scripts/node_sensitivity.py                # sensitivity of the node results
python scripts/node_cohort.py                     # Buettel node: fixed cohort, capacity and curtailment-source variants
python scripts/analyze_neighbour_did.py           # turbine-level DiD
python scripts/analyze_direction.py               # wind-direction test (Figures 3 and 7)
python scripts/direction_sensitivity.py           # annual wake size by direction ratio, references, 2026 check

# Kaskasi wake
python scripts/wake_panel.py                      # hourly panel, flags, expected output -> data/interim/
python scripts/wake_pywake.py                     # PyWake models (needs py_wake)
python scripts/wake_pywake_sensitivity.py         # PyWake turbulence-intensity sensitivity
python scripts/wake_main.py                       # main estimate, intervals, tests, diagnostics -> data/processed/wake/
python scripts/wake_checks.py                     # refit bootstrap, 2026 vs 2023-24, Kaskasi state, cells, PyWake on clean hours
python scripts/check_zero_runs.py                 # sensitivity to the treatment of long zero-output runs
python scripts/data_checks.py                     # input data checks -> data/processed/data_checks/
python scripts/sector_sensitivity.py             # section 4.4 sector definitions and sensitivity
python scripts/sector_sensitivity_extended.py     # section 4.4 extended check incl. all zero-exposure sectors
python scripts/publication_results.py             # headline table: estimates, refit intervals, GWh and value
python scripts/make_figures.py                    # Figures 1, 4, 5, 6
python scripts/make_manifest.py                   # SHA-256 manifest of the raw and intermediate files
```
`python scripts/run_all.py` runs the analysis steps in this order (`--download` adds the downloads).
With only the data package of the hourly analysis (no EEG archives or MaStR database), the Kaskasi wake runs from
`wake_main.py` on: `python scripts/run_all.py --from wake_main.py`.
`python -m pytest tests` runs unit tests of the estimator on hand-made inputs with known answers (no data needed).
`wake_main.py` runs `wake_estimate.py` (estimator and tests) and `wake_outages.py` (TenneT outages and
diagnostics) under the final specification; those two modules are not run on their own.
Runtimes on a laptop: `wake_main.py` about 25 minutes, `wake_checks.py` about 40 minutes. The result tables were
computed with Python 3.13, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 and py_wake 2.6.20 (`environment.yml`).

## Result tables (`data/processed/wake/`)
| File | Content |
|---|---|
| `sector_sensitivity.csv` | Main, core, strict 75% and nonadjacent control point estimates |
| `publication_results.csv` | The headline results of the paper: loss, refit interval, GWh and value per farm, sectors and after-period |
| `wake_main_estimate.csv` | Annual loss, main and core sectors, by after-period, with fixed-curve intervals |
| `cell_estimates_final.csv` | The main estimate cell by cell: weight, actual and expected output and hours per farm, period and class, triple difference, contribution; the contributions add up to the annual loss |
| `check_refit_bootstrap.csv`, `check_bootstrap_draws.csv` | Intervals with all power curves refitted and the cell weights resampled in each draw (main interval of the paper), and every draw |
| `robustness.csv`, `robustness_forest_data.csv` | Alternative specifications (Figure 6) |
| `robustness_pretrends.csv`, `diag_pretrend_joint.csv`, `diag_loyo.csv`, `diag_year.csv` | Baseline and pre-trend tests |
| `wake_by_windspeed.csv`, `wake_event_study.csv`, `wake_tests.csv` | Speed profile, half-year event study, placebo |
| `wake_neighbour_state.csv`, `check_kaskasi_state.csv` | Dependence on Kaskasi's own output |
| `check_pywake_final_clean_hours.csv`, `check_pywake_by_windspeed_final.csv` | PyWake over the final clean hours |
| `era5_cell_variants.csv` | Reference farms on the common or on their own ERA5 cells |
| `tennet_outage_hours_by_year.csv` | Share of hours with an outage per connection and year |
| `wake_valuation.csv` | Value at offshore market values (fixed-curve interval) |
| `check_zero_runs.csv` | Main estimate with long zero-output runs kept, dropped from 72 h (main) or 168 h, or kept when TenneT reports an outage |
| `check_coverage.csv` | Clean hours without expected output (none) |

Input data checks are in `data/processed/data_checks/`: `eex_data_quality.csv` (Energy-Charts series per year:
unit ids, missing steps, zero runs, partly reported hours), `redispatch_coverage.csv` (Büttel curtailment in the
netztransparenz.de export against the state report; the export is complete only from October 2023),
`tennet_notice_check.csv` (one row per outage event, its latest version) and `farm_inventory.csv`.
`data/data_manifest.csv` lists every raw and intermediate file with size and SHA-256.

## Structure
```
data/raw/           raw inputs (not tracked)
data/interim/       intermediate tables (not tracked)
data/external/      small reference tables typed from official reports
data/processed/     result tables; wake/ for the Kaskasi wake, data_checks/ for the input checks
tests/              unit tests of the estimator
scripts/            download and analysis steps
src/offshore_loss/  reusable code (eeg, eex, wind, did)
reports/figures/    figures
```

## Limitations
No SCADA or availability data. Curtailment is published per grid node, not per farm. ERA5 at 0.25° gives wind
direction with errors of 20–30°. Per-turbine EEG values end in 2023. The hourly series of Amrumbank West, Kaskasi
and Nordsee Ost are unusable from November 2024 to December 2025.

## References
- Vallana, G. S. and Linnemann, T. (2026): Offshore-Windenergienutzung in Deutschland – Status quo, Herausforderungen und Zukunftsperspektiven. VL Analytix report VL-AX-2026-001, final report of vgbe project 468.
- Porchetta, S. et al.: Annual wake impacts in and between wind farm clusters – Part 1, Wind Energ. Sci., 11, 3273–3294, 2026, https://doi.org/10.5194/wes-11-3273-2026
- Lampert, A. et al.: Airborne measurements for investigating offshore wind farm wakes and modifications of sea state, Wind Energ. Sci., 11, 3057–3075, 2026, https://doi.org/10.5194/wes-11-3057-2026

## License
Code: MIT (see `LICENSE`). Derived tables follow the terms of their sources (Energy-Charts data CC BY 4.0).
