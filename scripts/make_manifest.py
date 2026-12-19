"""Manifest of the raw and intermediate input files: path, size, modification date and SHA-256.

Output: data/data_manifest.csv (the files themselves are not tracked; the manifest lets others check their copies)
Run:  python scripts/make_manifest.py
"""
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"eeg": "EEG-Bewegungsdaten, netztransparenz.de / Wayback Machine",
           "mastr": "Marktstammdatenregister via open-mastr",
           "era5": "ERA5 hourly single levels, Copernicus Climate Data Store",
           "energy_charts": "Energy-Charts (Fraunhofer ISE), source EEX Transparency, CC BY 4.0",
           "redispatch": "netztransparenz.de redispatch export",
           "tennet": "TenneT, information with market relevance - offshore (netztransparenz.tennet.eu)",
           "interim": "derived by the scripts of this repository"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    for top in ("raw", "interim"):
        for p in sorted((ROOT / "data" / top).rglob("*")):
            if not p.is_file() or p.name == ".gitkeep":
                continue
            rel = p.relative_to(ROOT).as_posix()
            key = p.relative_to(ROOT / "data" / "raw").parts[0] if top == "raw" else "interim"
            rows.append(dict(path=rel, source=SOURCES.get(key, ""), bytes=p.stat().st_size,
                             modified_utc=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M"),
                             sha256=sha256(p)))
    pd.DataFrame(rows).to_csv(ROOT / "data" / "data_manifest.csv", index=False)
    print(len(rows), "files")


if __name__ == "__main__":
    main()
