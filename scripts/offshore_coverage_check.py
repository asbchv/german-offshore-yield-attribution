"""Download hourly generation per offshore unit from ENTSO-E and build a unit x year coverage table.

RESULT OF THE CHECK (13.11.2026): ENTSO-E per-unit data (16.1.A) for the German control areas
contain only conventional, nuclear and hydro units (43 each for TenneT and 50Hertz); no wind
units at all. Per-farm hourly offshore data are therefore not available from this source.
The script is kept for the record; run it with --types to repeat the check.

ENTSO-E serves per-unit generation (16.1.A) one day per request, so a year is ~365 requests per
control area. The script prints progress per day, saves every finished month and resumes where it
stopped, so it can be interrupted (Ctrl+C) and restarted at any time.

Needs ENTSOE_API_KEY in .env.
Run:  python scripts/offshore_coverage_check.py --probe          # one-day test, takes seconds
      python scripts/offshore_coverage_check.py 2022 2023        # download years
Output: data/raw/entsoe/<area>/gen_per_unit_<YYYY-MM>.parquet
        data/processed/entsoe_offshore_coverage.csv
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "entsoe"
PROCESSED = ROOT / "data" / "processed"
TZ = "Europe/Berlin"
AREAS = ["DE_TENNET", "DE_50HZ"]      # North Sea and Baltic Sea offshore wind
PSR_WIND_OFFSHORE = "B18"


def flat(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = ["|".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    return df


def fetch_day(client, area, day, psr=PSR_WIND_OFFSHORE):
    """One request. Returns (DataFrame or None, seconds, error text)."""
    t0 = time.time()
    try:
        df = client.query_generation_per_plant(area, start=day, end=day + pd.Timedelta(days=1),
                                               psr_type=psr)
        df = flat(df)
        if psr is None:   # no server-side filter: keep offshore wind columns only
            df = df[[c for c in df.columns if "offshore" in c.lower()]]
        return df, time.time() - t0, ""
    except Exception as exc:
        return None, time.time() - t0, f"{type(exc).__name__}: {str(exc)[:120]}"


def probe(client) -> None:
    """Try every plausible area code, with and without the offshore filter, for two test days."""
    for day in (pd.Timestamp("2023-03-15", tz=TZ), pd.Timestamp("2019-03-15", tz=TZ)):
        print(f"--- {day:%Y-%m-%d}")
        for area in ("DE_TENNET", "DE_50HZ", "DE", "DE_LU", "DE_AT_LU"):
            for psr in (PSR_WIND_OFFSHORE, None):
                df, sec, err = fetch_day(client, area, day, psr)
                tag = f"{area:9s} filter={'B18 ' if psr else 'none'}"
                if df is None:
                    print(f"{tag}: no data ({sec:.0f} s) {err[:50]}")
                else:
                    print(f"{tag}: OK ({sec:.0f} s), {df.shape[1]} offshore units")
                    for c in df.columns:
                        print("     ", c)


def types(client) -> None:
    """One unfiltered request per area: which production types do the reported units have?"""
    day = pd.Timestamp("2019-03-15", tz=TZ)
    for area in AREAS:
        try:
            df = client.query_generation_per_plant(area, start=day, end=day + pd.Timedelta(days=1))
        except Exception as exc:
            print(f"{area}: {type(exc).__name__}")
            continue
        cols = ["|".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
        print(f"{area}: {len(cols)} units")
        kinds = pd.Series([c.split("|")[1] if "|" in c else "?" for c in cols]).value_counts()
        print(kinds.to_string())
        print("first 5 columns:", cols[:5])
        print("wind units:", [c for c in cols if "wind" in c.lower()])


def download(client, y0, y1) -> None:
    for area in AREAS:
        out = RAW / area
        out.mkdir(parents=True, exist_ok=True)
        for month in pd.period_range(f"{y0}-01", f"{y1}-12", freq="M"):
            target = out / f"gen_per_unit_{month}.parquet"
            if target.exists():
                continue
            days = pd.date_range(month.start_time, month.end_time, freq="D", tz=TZ)
            frames, failed = [], 0
            for d in days:
                df, sec, err = fetch_day(client, area, d)
                if df is None:
                    failed += 1
                    print(f"\r{area} {d:%Y-%m-%d}: no data ({err[:60]})", flush=True)
                else:
                    frames.append(df)
                print(f"\r{area} {d:%Y-%m-%d} done in {sec:4.0f} s   ", end="", flush=True)
            if frames:
                m = pd.concat(frames).sort_index()
                m = m[~m.index.duplicated()]
                m.to_parquet(target)
                print(f"\r{area} {month}: saved, {m.shape[1]} units, {failed} days without data      ")
            else:
                print(f"\r{area} {month}: no data at all                                   ")


def coverage() -> None:
    rows = []
    for f in sorted(RAW.glob("*/gen_per_unit_*.parquet")):
        df = pd.read_parquet(f)
        step_h = df.index.to_series().diff().median() / pd.Timedelta(hours=1)
        year = int(f.stem[-7:-3])
        for col in df.columns:
            s = df[col].dropna()
            rows.append({"area": f.parent.name, "unit": col, "year": year,
                         "hours": len(s) * step_h, "energy_mwh": s.sum() * step_h})
    if not rows:
        return
    cov = pd.DataFrame(rows).groupby(["area", "unit", "year"], as_index=False).sum().round(0)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cov.to_csv(PROCESSED / "entsoe_offshore_coverage.csv", index=False)
    print(cov.pivot_table(index="unit", columns="year", values="hours").fillna(0).astype(int).to_string())


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        sys.exit("ENTSOE_API_KEY is not set in .env")
    try:
        client = EntsoePandasClient(api_key=key, retry_count=2, retry_delay=5, timeout=90)
    except TypeError:                     # older entsoe-py without these arguments
        client = EntsoePandasClient(api_key=key)
    if "--types" in sys.argv:
        types(client)
        return
    if "--probe" in sys.argv:
        probe(client)
        return
    years = [int(a) for a in sys.argv[1:] if a.isdigit()]
    y0, y1 = (years + years)[:2] if years else (2022, 2023)
    try:
        download(client, y0, y1)
    except KeyboardInterrupt:
        print("\nStopped. Finished months are saved; run the same command to continue.")
    coverage()


if __name__ == "__main__":
    main()
