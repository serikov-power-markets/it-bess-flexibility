"""Load the downloaded ENTSO-E series and the German comparison prices."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "entsoe"
ZONES = ["NORD", "CNOR", "CSUD", "SUD", "CALA", "SICI", "SARD"]


def series(name: str, zone: str, key: str | None = None) -> pd.Series:
    df = pd.read_csv(RAW / f"{name}_{zone}.csv", parse_dates=["time"])
    if key is not None:
        df = df[df["key"] == key]
    s = df.groupby("time")["value"].mean()
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    return s.sort_index()


def prices(zone: str) -> pd.Series:
    """Hourly day-ahead price, EUR/MWh, UTC index (quarter-hour values since October 2025 are averaged to hours)."""
    return series("price", zone)


def de_prices() -> pd.Series:
    import duckdb
    c = duckdb.connect(str(Path.home() / "de-power-market-ppa/data/market.duckdb"), read_only=True)
    h = c.sql("select ts_utc, price from hourly").df()
    h["ts_utc"] = pd.to_datetime(h["ts_utc"], utc=True)
    return h.set_index("ts_utc")["price"].sort_index()


def local_days(s: pd.Series, tz: str):
    """Yield (date, array of prices) per local day, 23 to 25 values on clock-change days."""
    loc = s.tz_convert(tz)
    for day, g in loc.groupby(loc.index.date):
        if len(g) >= 23:
            yield day, g.to_numpy()
