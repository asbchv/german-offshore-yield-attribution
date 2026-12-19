"""Read EEG-Bewegungsdaten of any year (2016-2025) and keep offshore wind rows.

The TSO files changed layout almost every year (column names, order, quoting, encoding,
number format, CSV vs TXT). This module maps them to one schema.

Offshore rows are recognised in three ways, any of which is enough:
  * payment category starts with "Wf" (Wind auf See), available in every year
  * EEG_Mastr_Nr belongs to an offshore unit in the MaStR (files from 2020 on)
  * EEG_Anlagenschluessel belongs to an offshore unit in the MaStR
"""
from __future__ import annotations

import io
import re
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TSOS = ("tennet", "50hertz")  # all German offshore wind connects via these two

_ASCII = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})

# normalised header fragment -> unified column
_COLMAP = [
    ("eeg_mastr", "eeg_mastr_nr"),
    ("anlagenschl", "key"), ("anlagennummer", "key"),
    ("verguetungskat", "category"), ("verguetungsgruppe", "category"), ("kategorie", "category"),
    ("strommenge", "energy"), ("einspeisung", "energy"), ("phys", "energy"),
    ("eeg_zahlung", "payment"), ("verguetung", "payment"), ("finz", "payment"),
    ("veraeusserungsform", "form"), ("monat", "month"),
]


def _norm(name: str) -> str:
    return name.strip().strip('"').lstrip("﻿").lower().translate(_ASCII)


def _columns(header: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, raw in enumerate(header.rstrip("\r\n").split(";")):
        n = _norm(raw)
        for frag, target in _COLMAP:
            if frag in n and target not in out:
                out[target] = i
                break
    return out


def _encoding(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> str:
    with z.open(info) as fh:
        sample = fh.read(20_000_000)
    try:
        sample.decode("utf-8")
        return "utf-8-sig"
    except UnicodeDecodeError as exc:
        return "utf-8-sig" if exc.start > len(sample) - 4 else "cp1252"


def de_number(s: pd.Series) -> pd.Series:
    """German number format: '.' thousands separator, ',' decimal separator."""
    s = s.fillna("").str.strip()
    return pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
                         errors="coerce")


def mastr_offshore_units() -> pd.DataFrame:
    """MaStR offshore wind units; without the open-mastr database the extracted table
    data/interim/mastr_offshore_units.csv is used (no EEG keys needed for geometry and inventory)."""
    db = RAW / "mastr" / "data" / "sqlite" / "open-mastr.db"
    csv = RAW.parent / "interim" / "mastr_offshore_units.csv"
    if not db.exists() and csv.exists():
        return pd.read_csv(csv)
    con = sqlite3.connect(db)
    df = pd.read_sql("""
        SELECT w.EinheitMastrNummer AS unit_mastr_nr, e.EegMastrNummer AS eeg_mastr_nr,
               e.AnlagenschluesselEeg AS key, w.NameWindpark AS farm_raw,
               w.NameStromerzeugungseinheit AS unit_name,
               w.Nettonennleistung AS capacity_kw, w.Inbetriebnahmedatum AS commissioning,
               w.DatumEndgueltigeStilllegung AS decommissioning,
               w.EinheitBetriebsstatus AS status, w.Breitengrad AS lat, w.Laengengrad AS lon,
               w.Nabenhoehe AS hub_height_m, w.Rotordurchmesser AS rotor_m,
               w.Typenbezeichnung AS turbine_type, w.Seelage AS sea
        FROM wind_extended w LEFT JOIN wind_eeg e ON e.VerknuepfteEinheit = w.EinheitMastrNummer
        WHERE w.WindAnLandOderAufSee = 'Windenergie auf See'""", con)
    con.close()
    df["farm"] = df["farm_raw"].map(farm_name)
    return df


def farm_name(raw: str | None) -> str:
    """Collapse MaStR spelling variants and sections into one farm name."""
    if not raw:
        return "UNKNOWN"
    n = re.sub(r"\s+", " ", raw.replace("-", " ")).strip()
    low = n.lower()
    if low.startswith("bard offshore 1"):
        return "BARD Offshore 1"
    if low.startswith("owp nordsee ost"):
        return "Nordsee Ost"
    if low in ("nc4", "nc 4"):
        return "NC 4"
    if low.startswith("trianel windpark borkum, bauphase 2"):
        return "Trianel Windpark Borkum 2"
    if low == "trianel windpark borkum":
        return "Trianel Windpark Borkum 1"
    for prefix in ("OWP ", "Windpark "):
        if n.startswith(prefix):
            n = n[len(prefix):]
    return {"alpha ventus": "alpha ventus", "RIFFGAT": "Riffgat", "WIKINGER": "Wikinger"}.get(n, n)


def read_offshore(year: int, ids: set[str], keys: set[str]) -> pd.DataFrame:
    """All offshore rows of one year, unified columns, numbers parsed."""
    frames = []
    for zpath in sorted((RAW / "eeg" / str(year)).glob("*.zip")):
        low = zpath.name.lower()
        if "bewegungsdaten" not in low or not low.startswith(TSOS):
            continue
        tso = "tennet" if low.startswith("tennet") else "50hertz"
        z = zipfile.ZipFile(zpath)
        for info in z.infolist():
            if info.file_size == 0 or not info.filename.lower().endswith((".csv", ".txt")):
                continue
            enc = _encoding(z, info)
            with z.open(info) as fh:
                text = io.TextIOWrapper(fh, encoding=enc, errors="replace", newline="")
                cols = _columns(text.readline())
                ci, ck, cm = cols["category"], cols["key"], cols.get("eeg_mastr_nr")
                kept = []
                for line in text:
                    p = line.rstrip("\r\n").split(";")
                    if len(p) <= ci:
                        continue
                    if (p[ci].strip('"').startswith("Wf") or p[ck].strip('"') in keys
                            or (cm is not None and p[cm].strip('"') in ids)):
                        kept.append([p[i].strip('"') if i is not None and i < len(p) else None
                                     for i in (cm, ck, ci, cols.get("energy"), cols.get("payment"),
                                               cols.get("form"), cols.get("month"))])
            df = pd.DataFrame(kept, columns=["eeg_mastr_nr", "key", "category", "energy",
                                             "payment", "form", "month"])
            df["tso"], df["source_file"] = tso, info.filename.split("/")[-1]
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["energy_kwh"] = de_number(out.pop("energy"))
    out["payment_eur"] = de_number(out.pop("payment"))
    out["month"] = pd.to_numeric(out["month"], errors="coerce").fillna(0).astype(int)
    out.insert(0, "year", year)
    return out
