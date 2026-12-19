# Changelog

## 1.0.0 (2026-12-19)

First public release, accompanying the working paper *Attribution of offshore wind yield losses in the German Bight
on open data, 2016–2026* (Subachev, December 2026).

- Kaskasi wake on Amrumbank West: 5.5% of annual yield (95% interval 3.0–8.0%, conditional on the selected hours
  and sector definitions); Nordsee Ost 1.0% (0.3–1.9%).
- Headline table `data/processed/wake/publication_results.csv`; cell-by-cell decomposition
  `cell_estimates_final.csv`; all bootstrap draws `check_bootstrap_draws.csv`.
- Sector definitions and their sensitivity: `scripts/sector_sensitivity.py`, `scripts/sector_sensitivity_extended.py`.
- Relative changes of annual capacity factors are computed before rounding.
- Input checks in `data/processed/data_checks/`, SHA-256 manifest `data/data_manifest.csv`, unit tests in `tests/`.
- The full pipeline (`scripts/run_all.py`, without downloads) reproduces every result table on Windows and Linux.
