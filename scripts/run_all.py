"""Run the analysis steps in order (README, Reproduce). Downloads are skipped unless --download is given.

Run:  python scripts/run_all.py [--download] [--from STEP]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOWNLOAD = ["download_mastr.py", "download_eeg_archive.py", "download_era5.py", "download_era5_reference_points.py",
            "download_era5_stability.py", "download_energy_charts_units.py"]
STEPS = ["build_farm_panel.py", "wind_normalise.py", "redispatch_offshore.py", "node_potential.py",
         "node_sensitivity.py", "node_cohort.py", "analyze_neighbour_did.py", "analyze_direction.py",
         "direction_sensitivity.py", "wake_panel.py", "wake_pywake.py", "wake_pywake_sensitivity.py",
         "wake_main.py", "wake_checks.py", "check_zero_runs.py", "data_checks.py", "sector_sensitivity.py", "sector_sensitivity_extended.py", "publication_results.py", "make_figures.py"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="run the download scripts first")
    ap.add_argument("--from", dest="start", help="start at this step (script name)")
    args = ap.parse_args()
    steps = (DOWNLOAD if args.download else []) + STEPS
    if args.start:
        steps = steps[steps.index(args.start):]
    for s in steps:
        t = time.time()
        print(f"== {s}", flush=True)
        subprocess.run([sys.executable, str(HERE / s)], check=True)
        print(f"== {s} done in {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
