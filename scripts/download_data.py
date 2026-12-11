"""Download the training dataset and the two external test sources into data/raw/.

1. PhiUSIIL Phishing URL Dataset (UCI #967, Prasad & Chandra 2024, CC BY 4.0): 235,795 labelled URLs.
2. Phishing.Database (mitchellkrogza, GitHub): phishing domains confirmed ACTIVE when the list was pulled.
3. Tranco top-1M list (Le Pochat et al., NDSS 2019): popular, research-grade list of legitimate sites,
   plus the Tranco variant that includes subdomains (mail., docs., shop. ...).

Sources 2 and 3 are used only for the external test, never for training.
"""
import datetime as dt
import io
import json
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "phiusiil": "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
    "phishing_database": "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-domains-ACTIVE.txt",
    "tranco": "https://tranco-list.eu/top-1m.csv.zip",
    "tranco_subdomains": "https://tranco-list.eu/top-1m-incl-subdomains.csv.zip",
}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "phishing-url-detector-research"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not (RAW / "PhiUSIIL_Phishing_URL_Dataset.csv").exists():
        zipfile.ZipFile(io.BytesIO(fetch(SOURCES["phiusiil"]))).extractall(RAW)
    (RAW / "phishing_domains_active.txt").write_bytes(fetch(SOURCES["phishing_database"]))
    zipfile.ZipFile(io.BytesIO(fetch(SOURCES["tranco"]))).extractall(RAW)  # -> top-1m.csv
    z = zipfile.ZipFile(io.BytesIO(fetch(SOURCES["tranco_subdomains"])))
    (RAW / "top-1m-incl-subdomains.csv").write_bytes(z.read(z.namelist()[0]))
    meta = {"downloaded_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "sources": SOURCES}
    (RAW / "download_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
