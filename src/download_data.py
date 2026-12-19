"""Download the raw data for this project (no API key / account needed).

Sources
-------
1. NESO (National Energy System Operator, formerly National Grid ESO)
   "Historic Demand Data" — half-hourly GB electricity demand, one CSV per
   year, published on the NESO Open Data Portal under the NESO Open Data
   Licence (https://www.neso.energy/data-portal/ngeso-open-licence).
   The CKAN API is queried at runtime so resource URLs are never hard-coded.
2. Open-Meteo Historical Weather API (ERA5 reanalysis), daily mean 2 m
   temperature for London, Manchester and Glasgow, CC BY 4.0
   (https://open-meteo.com/en/licence). Used only for the exploratory
   temperature/demand relationship, not as a forecast feature.

Files land in data/raw/ and are git-ignored; nothing here is committed.

Usage:  python -m src.download_data [--years 2021 2022 2023 2024 2025]
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CKAN_PACKAGE = "https://api.neso.energy/api/3/action/package_show?id=historic-demand-data"
CITIES = {  # name: (latitude, longitude) — crude GB temperature proxy
    "london": (51.5074, -0.1278),
    "manchester": (53.4808, -2.2426),
    "glasgow": (55.8642, -4.2518),
}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "energy-demand-forecasting/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_demand(years: list[int]) -> None:
    package = _get_json(CKAN_PACKAGE)["result"]
    print(f"Dataset: {package['title']} | licence: {package.get('license_title')}")
    by_year = {}
    for res in package["resources"]:
        if res.get("format", "").upper() == "CSV":
            for year in years:
                if str(year) in res["name"]:
                    by_year[year] = res["url"]
    missing = [y for y in years if y not in by_year]
    if missing:
        raise SystemExit(f"No CSV resource found for years: {missing}")
    for year in years:
        dest = RAW / f"demanddata_{year}.csv"
        print(f"Downloading {year} -> {dest.relative_to(ROOT)}")
        req = urllib.request.Request(by_year[year], headers={"User-Agent": "energy-demand-forecasting/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
        print(f"  {dest.stat().st_size / 1e6:.1f} MB")


def download_temperature(years: list[int]) -> None:
    start, end = f"{min(years)}-01-01", f"{max(years)}-12-31"
    for city, (lat, lon) in CITIES.items():
        params = urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "daily": "temperature_2m_mean",
                "timezone": "Europe/London",
            }
        )
        payload = _get_json(f"https://archive-api.open-meteo.com/v1/archive?{params}")
        daily = payload["daily"]
        dest = RAW / f"temperature_{city}.csv"
        with dest.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "temp_mean_c"])
            writer.writerows(zip(daily["time"], daily["temperature_2m_mean"]))
        print(f"Temperature {city}: {len(daily['time'])} days -> {dest.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023, 2024, 2025])
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    download_demand(args.years)
    download_temperature(args.years)
    print("Done. Raw data is in data/raw/ (git-ignored).")


if __name__ == "__main__":
    main()
