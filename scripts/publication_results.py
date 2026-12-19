"""The headline results of the paper in one table: point estimates with the main (refit) intervals and their value.

Reads data/processed/wake/wake_main_estimate.csv and check_refit_bootstrap.csv; energy and value intervals scale the
refit interval of the loss with the expected annual energy and the mean 2023-2025 offshore market value.
Output: data/processed/wake/publication_results.csv
Run:  python scripts/publication_results.py
"""
from pathlib import Path

import pandas as pd

W = Path(__file__).resolve().parents[1] / "data" / "processed" / "wake"
CT_KWH = (8.187 + 6.777 + 8.059) / 3          # offshore market value 2023-2025, as in wake_estimate.py


def main() -> None:
    m = pd.read_csv(W / "wake_main_estimate.csv", dtype={"after": str})
    b = pd.read_csv(W / "check_refit_bootstrap.csv", dtype={"after": str})
    b["after"] = b["after"].replace({"pooled": "2023-24 + 2026"})
    d = m.merge(b[["farm", "sectors", "after", "ci_low", "ci_high"]], on=["farm", "sectors", "after"],
                suffixes=("_fixed_curves", ""), validate="one_to_one")
    if len(d) != len(m):
        raise ValueError("Missing refit interval for one or more estimates")
    out = pd.DataFrame({"farm": d.farm, "sectors": d.sectors, "after": d.after, "loss_pct": d.loss_pct,
                        "ci_low_pct": d.ci_low, "ci_high_pct": d.ci_high, "expected_gwh_per_year": d.expected_gwh})
    for c in ("loss", "ci_low", "ci_high"):
        src = out.loss_pct if c == "loss" else out[f"{c}_pct"]
        out[f"{c}_gwh"] = d.gwh if c == "loss" else src / 100 * out.expected_gwh_per_year
        out[f"{c}_eur_m"] = out[f"{c}_gwh"] * CT_KWH / 100
    out["interval"] = "week-block bootstrap, curves refitted and cell weights resampled, conditional on clean-hour screening"
    out.round(4).to_csv(W / "publication_results.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
