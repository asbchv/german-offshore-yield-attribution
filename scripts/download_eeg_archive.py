"""Download EEG-Bewegungsdaten of earlier years (TenneT and 50Hertz, 2016-2024).

netztransparenz.de lists only the latest year. Earlier files are either still on its server
under paths no page links any more (2021-2024) or only in the Wayback Machine (2016-2020).
File locations and SHA-256 values are taken from the open-source project
https://github.com/duramson/eeg-bewegungsdaten (links.py, OLDER_FILES, checked October 2026).

Only TenneT (North Sea) and 50Hertz (Baltic Sea) are fetched: all German offshore wind is
connected through these two TSOs.

Run:  python scripts/download_eeg_archive.py            # all years
      python scripts/download_eeg_archive.py 2021 2022  # selected years
Output: data/raw/eeg/<year>/<file>.zip   (existing files are skipped)
"""
import hashlib
import sys
import time
from pathlib import Path
from urllib.parse import unquote

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "eeg"

STATIC = ("https://www.netztransparenz.de/xspproxy/api/staticfiles/ntp-relaunch/dokumente/"
          "erneuerbare%20energien%20und%20umlagen/")
STATIC_2023 = STATIC + "eeg/eeg-abrechnungen/eeg-jahresabrechnungen/eeg-jahresabrechnungen/"
WB = "https://web.archive.org/web/{}id_/"
PORTAL = "https://www.netztransparenz.de/portals/1/"
PORTAL_2016 = PORTAL + "Content/Erneuerbare-Energien-Gesetz/Jahresabrechnungen/"

# (year, url, wayback timestamp, sha256 or None)
# 2016-2020: only the Wayback copy exists, url is the original address of the capture.
FILES = [
    (2016, PORTAL_2016 + "50Hertz_Bewegungsdaten_2016.zip", "20190719111339", None),
    (2016, PORTAL_2016 + "TenneT_Bewegungsdaten_2016.zip", "20190719111731", None),
    (2017, PORTAL + "50Hertz_Bewegungsdaten_2017.zip", "20190719112929", None),
    (2017, PORTAL + "TenneT_Bewegungsdaten_2017.zip", "20190719113228", None),
    (2018, PORTAL + "50Hertz_Bewegungsdaten_2018.zip", "20220326042741", None),
    (2018, PORTAL + "TenneT_Bewegungsdaten_2018.zip", "20220326042739", None),
    (2019, PORTAL + "50Hertz_Bewegungsdaten_2019.zip", "20220326043008", None),
    (2019, PORTAL + "TenneT_Bewegungsdaten_2019.zip", "20220326043013", None),
    (2020, PORTAL + "50Hertz%20Transmission%20GmbH%20EEG-Zahlungen%20Bewegungsdaten%202020.zip",
     "20220326051809", None),
    (2020, PORTAL + "TenneT%20TSO%20GmbH%20EEG-Zahlungen%20Bewegungsdaten%202020.zip",
     "20220326051810", None),
    (2021, STATIC + "eeg-jahresabrechnungen/2021/50hertztransmissiongmbheeg-zahlungenbewegungsdaten2021.zip",
     "20261018122716", "b134b326062638b1abff3d7522ca54e45b78e9dfd6b0f5f81e1e06520b448f2a"),
    (2021, STATIC + "eeg-jahresabrechnungen/2021/tennettsogmbheeg-zahlungenbewegungsdaten2021.zip",
     "20261018130053", "7aad1ca45aa6271bc2d44b1c33788341091e0a89b43c490bb9de342583f0a840"),
    (2022, STATIC + "eeg-jahresabrechnungen/2022/50hertztransmissiongmbheeg-zahlungenbewegungsdaten2022.zip",
     "20240927075903", "8e9d78eafe3ab4e9007a7ae959fcab3d7bd54d3adf67185c7b756cd261873ab6"),
    (2022, STATIC + "eeg-jahresabrechnungen/2022/tennettsogmbheeg-zahlungenbewegungsdaten2022.zip",
     "20250909082537", "675e225a9e63ba3384b2361f8c6cd318605c1a25c12a50f39c080e5f13fcecf0"),
    (2023, STATIC_2023 + "50hertz_transmission_gmbh_eeg-zahlungen_bewegungsdaten_2023.zip",
     "20261018130559", "b227f97048eadbdf00384b967ff1a10109dbe8b8b835ec284a25bdb97304c078"),
    (2023, STATIC_2023 + "tennet_tso_gmbh_eeg-zahlungen_bewegungsdaten_2023.zip",
     "20240920181702", "fedd4888227bd70307c42c48eba06d57b19a3027a4f8bc5cf7d3aac2877695e4"),
    (2024, STATIC + "eeg-jahresabrechnungen/2024/50hertz%20transmission%20gmbh%20eeg-zahlungen%20bewegungsdaten%202024.zip",
     "20261018131218", "17ed5f4b8ee5ad25d7a9193aa439364b0091d4a8f88359b7576e863dac9232ac"),
    # TenneT 2024: corrected upload of December 2025, four parts
    (2024, STATIC_2023 + "eeg-bewegungsdaten/2024/tennet%20tso%20gmbh%20eeg-zahlungen%20bewegungsdaten_teil%201.zip",
     "20261018133658", "3570cec5c8f00d9ed5527e70f06bccdf6568739916ded39e7ee59aaa27c21465"),
    (2024, STATIC_2023 + "eeg-bewegungsdaten/2024/tennet%20tso%20gmbh%20eeg-zahlungen%20bewegungsdaten_teil%202.zip",
     "20261018133922", "d537e7250eda8ae61d4ce34a19adb7a5b2cfd02257eeea38d2f80c46c5446c1b"),
    (2024, STATIC_2023 + "eeg-bewegungsdaten/2024/tennet%20tso%20gmbh%20eeg-zahlungen%20bewegungsdaten_teil%203.zip",
     "20261018134213", "23432f18928664380cb7ee7008c3cf773aad78a1ca94dbf8c37361e8db6e8837"),
    (2024, STATIC_2023 + "eeg-bewegungsdaten/2024/tennet%20tso%20gmbh%20eeg-zahlungen%20bewegungsdaten_teil%204.zip",
     "20261018134405", "b9bc4162d78c0b88e26bbc7a08c482d0a791fb18b05fac3903af44cb752a1702"),
]

HEADERS = {"User-Agent": "german-offshore-yield-attribution research script (non-commercial)"}


def fetch(url: str, dest: Path) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
                if r.status_code != 200:
                    print(f"    HTTP {r.status_code}")
                    return False
                with open(tmp, "wb") as fh:
                    for block in r.iter_content(1 << 20):
                        fh.write(block)
            tmp.replace(dest)
            return True
        except requests.RequestException as exc:
            print(f"    attempt {attempt + 1} failed: {type(exc).__name__}")
            time.sleep(10 * (attempt + 1))
    return False


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    years = {int(a) for a in sys.argv[1:]} or {f[0] for f in FILES}
    ok, failed = 0, []
    for year, url, stamp, digest in FILES:
        if year not in years:
            continue
        name = unquote(url.rsplit("/", 1)[1])
        dest = OUT / str(year) / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"{year} {name}: already there")
            ok += 1
            continue
        print(f"{year} {name}")
        wayback = WB.format(stamp) + url
        sources = [wayback] if year <= 2020 else [url, wayback]
        done = False
        for src in sources:
            print("   ", "Wayback Machine" if "web.archive.org" in src else "netztransparenz.de")
            if fetch(src, dest):
                if digest and sha256(dest) != digest:
                    print("    checksum mismatch, file removed")
                    dest.unlink()
                    continue
                done = True
                break
        if done:
            print(f"    saved, {dest.stat().st_size / 1e6:.1f} MB")
            ok += 1
        else:
            failed.append(f"{year} {name}")
        time.sleep(3)  # be polite to the servers
    print(f"\nDownloaded or present: {ok}. Failed: {len(failed)}")
    for f in failed:
        print("  FAILED:", f)


if __name__ == "__main__":
    main()
