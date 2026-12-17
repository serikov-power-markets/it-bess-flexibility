"""Download ENTSO-E Transparency data for the Italian bidding zones, 2023-2025, and store it compactly (one CSV per series).

    day-ahead prices (A44), load (A65 / A16), generation per production type (A75 / A16), physical flows (A11)

The API key is read from ENTSOE_API_KEY or ~/.entsoe_token. Responses are parsed on the fly; series already stored are skipped,
so the script can simply be started again after an interruption.
"""
from __future__ import annotations
import os, re, sys, time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "entsoe"
API = "https://web-api.tp.entsoe.eu/api"
ZONES = {"NORD": "10Y1001A1001A73I", "CNOR": "10Y1001A1001A70O", "CSUD": "10Y1001A1001A71M", "SUD": "10Y1001A1001A788",
         "CALA": "10Y1001C--00096J", "SICI": "10Y1001A1001A75E", "SARD": "10Y1001A1001A74G"}
FOREIGN = {"CH": "10YCH-SWISSGRIDZ", "FR": "10YFR-RTE------C", "AT": "10YAT-APG------L", "SI": "10YSI-ELES-----O",
           "GR": "10YGR-HTSO-----Y", "ME": "10YCS-CG-TSO---S", "MT": "10Y1001A1001A93C"}
BORDERS = [("NORD", "CNOR"), ("CNOR", "CSUD"), ("CSUD", "SUD"), ("SUD", "CALA"), ("CALA", "SICI"), ("CNOR", "SARD"),
           ("CSUD", "SARD"), ("NORD", "CH"), ("NORD", "FR"), ("NORD", "AT"), ("NORD", "SI"), ("SUD", "GR"), ("CSUD", "ME"), ("SICI", "MT")]
CODE = {**ZONES, **FOREIGN}
MONTHS = pd.date_range("2023-01-01", "2026-01-01", freq="YS")      # one request per year


def token() -> str:
    return os.environ.get("ENTSOE_API_KEY") or (Path.home() / ".entsoe_token").read_text(encoding="utf-8").strip()


def fetch(params: dict) -> str | None:
    for attempt in range(6):
        try:
            with urlopen(f"{API}?{urlencode(params)}", timeout=180) as r:
                return r.read().decode("utf-8")
        except HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            if e.code in (429, 503):
                time.sleep(20 * (attempt + 1)); continue
            if e.code == 400 and "No matching data" in body:
                return None
            if e.code == 400:
                return None
            time.sleep(10)
        except (URLError, TimeoutError):
            time.sleep(15 * (attempt + 1))
    print("failed", {k: v for k, v in params.items() if k != "securityToken"}, flush=True)
    return None


def parse(xml: str, extra_tag: str | None = None) -> pd.DataFrame:
    """Return hourly means with columns time, value, key (psrType or empty)."""
    ns = re.search(r'xmlns="([^"]+)"', xml).group(1)
    q = lambda t: f"{{{ns}}}{t}"
    rows = []
    for ts in ET.fromstring(xml).iter(q("TimeSeries")):
        psr = ts.find(f".//{q('psrType')}")
        key = psr.text if psr is not None else ""
        for per in ts.iter(q("Period")):
            start = pd.Timestamp(per.find(q("timeInterval")).find(q("start")).text)
            res = per.find(q("resolution")).text
            step = {"PT60M": pd.Timedelta(hours=1), "PT30M": pd.Timedelta(minutes=30), "PT15M": pd.Timedelta(minutes=15)}[res]
            last_pos, last_val = 0, None
            pts = {int(p.find(q("position")).text): float(p.find(q("quantity") if p.find(q("quantity")) is not None else q("price.amount")).text)
                   for p in per.iter(q("Point"))}
            end = pd.Timestamp(per.find(q("timeInterval")).find(q("end")).text)
            n = int((end - start) / step)
            v, cur = [], None
            for i in range(1, n + 1):          # fill gaps in the compressed series (A03 curve type) with the previous value
                cur = pts.get(i, cur)
                v.append(cur)
            idx = start + step * pd.RangeIndex(n)
            rows.append(pd.DataFrame({"time": idx, "value": v, "key": key}))
    if not rows:
        return pd.DataFrame(columns=["time", "value", "key"])
    df = pd.concat(rows)
    df["time"] = df["time"].dt.floor("h")
    return df.groupby(["key", "time"], as_index=False)["value"].mean()


def month_range(a: pd.Timestamp):
    b = a + pd.offsets.YearBegin(1)
    return a.strftime("%Y%m%d%H%M"), b.strftime("%Y%m%d%H%M")


def run(name: str, make_params, items) -> None:
    key = token()
    for it in items:
        f = OUT / f"{name}_{it if isinstance(it, str) else '-'.join(it)}.csv"
        if f.exists():
            continue
        parts = []
        for a in MONTHS[:-1]:
            s, e = month_range(a)
            xml = fetch(dict(make_params(it), periodStart=s, periodEnd=e, securityToken=key))
            if xml:
                try:
                    parts.append(parse(xml))
                except Exception as ex:
                    print("parse error", name, it, a, ex, flush=True)
            time.sleep(1)
        f.parent.mkdir(parents=True, exist_ok=True)
        (pd.concat(parts) if parts else pd.DataFrame(columns=["key", "time", "value"])).to_csv(f, index=False)
        print("stored", f.name, sum(len(p) for p in parts), "rows", flush=True)


def main() -> None:
    run("price", lambda z: dict(documentType="A44", in_Domain=ZONES[z], out_Domain=ZONES[z]), list(ZONES))
    run("load", lambda z: dict(documentType="A65", processType="A16", outBiddingZone_Domain=ZONES[z]), list(ZONES))
    run("gen", lambda z: dict(documentType="A75", processType="A16", in_Domain=ZONES[z]), list(ZONES))
    for a, b in BORDERS:                         # physical flows in both directions
        run("flow", lambda p: dict(documentType="A11", in_Domain=CODE[p[1]], out_Domain=CODE[p[0]]), [(a, b)])   # file flow_a-b = physical flow from a to b (in_Domain is the receiving area)
        run("flow", lambda p: dict(documentType="A11", in_Domain=CODE[p[1]], out_Domain=CODE[p[0]]), [(b, a)])


if __name__ == "__main__":
    sys.exit(main())
