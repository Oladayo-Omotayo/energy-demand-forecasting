"""Cleaning, daily aggregation and leakage-safe feature engineering.

Forecast setup: at each weekly origin we forecast the next 7 days of daily
mean National Demand (ND, MW). Every feature for a target day ``t`` must be
knowable 7 days earlier, so all lag/rolling features use lags >= 7 days.
Actual temperature is therefore *not* a forecast feature (in production it
would have to come from a weather forecast); it is used for EDA only.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def load_half_hourly(years: range = range(2021, 2026)) -> tuple[pd.DataFrame, dict]:
    """Load and clean the NESO half-hourly CSVs. Returns (frame, quality report)."""
    frames = []
    for year in years:
        path = RAW / f"demanddata_{year}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run: python -m src.download_data")
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    report = {"rows_raw": int(len(df))}

    # Date format is inconsistent across year files: 01-JAN-2024 (2021-22, 2024),
    # 01-Jan-23 (2023) and ISO 2025-01-01 (2025). Parse each format explicitly —
    # a blanket dayfirst=True would silently swap month/day in the ISO dates.
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%b-%y"):
        mask = parsed.isna()
        parsed.loc[mask] = pd.to_datetime(df.loc[mask, "SETTLEMENT_DATE"], format=fmt, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"Unparseable SETTLEMENT_DATE values: {df.loc[parsed.isna(), 'SETTLEMENT_DATE'].unique()[:5]}")
    df["date"] = parsed
    # Settlement period 1 starts at 00:00 local time; clock-change days have
    # 46 (spring) or 50 (autumn) periods, so this timestamp is nominal.
    df["timestamp"] = df["date"] + pd.to_timedelta((df["SETTLEMENT_PERIOD"] - 1) * 30, unit="min")
    df = df.rename(columns={"ND": "nd_mw", "TSD": "tsd_mw"})
    report["duplicate_date_period"] = int(df.duplicated(["date", "SETTLEMENT_PERIOD"]).sum())
    df = df.drop_duplicates(["date", "SETTLEMENT_PERIOD"]).sort_values("timestamp")
    report["nd_missing"] = int(df["nd_mw"].isna().sum())
    report["nd_non_positive"] = int((df["nd_mw"] <= 0).sum())
    df = df[df["nd_mw"] > 0].copy()
    periods_per_day = df.groupby("date").size()
    report["days"] = int(periods_per_day.size)
    report["days_not_48_periods"] = int((periods_per_day != 48).sum())  # clock-change days
    report["rows_clean"] = int(len(df))
    report["period"] = [str(df["date"].min().date()), str(df["date"].max().date())]
    return df[["timestamp", "date", "SETTLEMENT_PERIOD", "nd_mw", "tsd_mw"]], report


def load_temperature() -> pd.DataFrame:
    """Daily mean temperature averaged over London/Manchester/Glasgow (GB proxy)."""
    series = []
    for city in ("london", "manchester", "glasgow"):
        path = RAW / f"temperature_{city}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing — run: python -m src.download_data")
        s = pd.read_csv(path, parse_dates=["date"]).set_index("date")["temp_mean_c"]
        series.append(s.rename(city))
    temp = pd.concat(series, axis=1)
    temp["temp_c"] = temp.mean(axis=1)
    return temp.reset_index()[["date", "temp_c"]]


def daily_demand(half_hourly: pd.DataFrame) -> pd.DataFrame:
    daily = (
        half_hourly.groupby("date")
        .agg(mean_nd_mw=("nd_mw", "mean"), peak_nd_mw=("nd_mw", "max"), periods=("nd_mw", "size"))
        .reset_index()
    )
    # Reindex to a complete calendar so lags are true day lags; report gaps.
    full = pd.DataFrame({"date": pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")})
    daily = full.merge(daily, on="date", how="left")
    daily.attrs["missing_days"] = int(daily["mean_nd_mw"].isna().sum())
    daily["mean_nd_mw"] = daily["mean_nd_mw"].interpolate(limit_direction="both")
    daily["peak_nd_mw"] = daily["peak_nd_mw"].interpolate(limit_direction="both")
    return daily


def _easter_sunday(year: int) -> date:
    """Computus (Anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = (h + l - 7 * m + 114) // 31, ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def england_wales_holidays(years: range) -> set[date]:
    """England & Wales bank holidays (incl. weekday substitute days)."""
    holidays: set[date] = set()
    for year in years:
        easter = _easter_sunday(year)
        fixed = [date(year, 1, 1), date(year, 12, 25), date(year, 12, 26)]
        for day in fixed:  # substitute Monday/Tuesday if it falls on a weekend
            while day.weekday() >= 5 or day in holidays:
                day += timedelta(days=1)
            holidays.add(day)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday
        for month, last in ((5, False), (5, True), (8, True)):  # May / spring / summer Mondays
            if last:
                day = date(year, month + 1, 1) - timedelta(days=1)
                day -= timedelta(days=day.weekday())
            else:
                day = date(year, month, 1)
                day += timedelta(days=(7 - day.weekday()) % 7)
            holidays.add(day)
    return holidays


FEATURES = [
    "dow", "month", "is_weekend", "is_holiday", "doy_sin1", "doy_cos1",
    "doy_sin2", "doy_cos2", "lag7", "lag14", "lag21", "lag28", "lag364",
    "roll7_mean", "roll28_mean", "roll28_std", "lag7_minus_lag14",
]


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy()
    holidays = england_wales_holidays(range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1))
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = df["date"].dt.date.isin(holidays).astype(int)
    doy = df["date"].dt.dayofyear
    for k in (1, 2):
        df[f"doy_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        df[f"doy_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    y = df["mean_nd_mw"]
    for lag in (7, 14, 21, 28, 364):
        df[f"lag{lag}"] = y.shift(lag)
    # Rolling windows end 7 days before the target day (known at the origin).
    df["roll7_mean"] = y.shift(7).rolling(7).mean()
    df["roll28_mean"] = y.shift(7).rolling(28).mean()
    df["roll28_std"] = y.shift(7).rolling(28).std()
    df["lag7_minus_lag14"] = df["lag7"] - df["lag14"]
    return df
