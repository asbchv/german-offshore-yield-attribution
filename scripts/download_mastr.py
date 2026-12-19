"""Download the wind part of the Marktstammdatenregister (MaStR) into data/raw/mastr/.

Run from anywhere:  python scripts/download_mastr.py
Re-run the same command later to refresh the database in place.

open-mastr creates:
    data/raw/mastr/data/sqlite/open-mastr.db   <- the database we work with
    data/raw/mastr/data/xml_download/          <- bulk XML export (several GB, can be deleted after the build)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "mastr"

# Older open-mastr versions read the output folder only from OUTPUT_PATH,
# newer ones also accept Mastr(output_dir=...). Set the variable before import
# so both work.
os.environ["OUTPUT_PATH"] = str(OUT)

from open_mastr import Mastr  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"MaStR output dir: {OUT}")
    db = Mastr()
    db.download(data=["wind"])
    print("Done. Database:", OUT / "data" / "sqlite" / "open-mastr.db")


if __name__ == "__main__":
    main()
