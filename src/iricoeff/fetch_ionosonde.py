"""Download and parse GIRO ionosonde characteristics from the NOAA mirror.

Two routes, because they trade coverage against parameters:

``daily``  one file per station-day holding every sounding (~94 KB).
           Carries foF2, hmF2, foF1, hmF1, foE, zmE, foEs, fxI, TEC.
           Does NOT carry B0/B1. ~321k requests for 80 stations x 11 years,
           measured at ~50 files/s over 16 connections, so under two hours.

``sao``    one SAO 4.3 file per sounding (~5.5 KB), carrying the full 49-char
           URSI set including B0 and B1, plus the 91-point electron density
           profile. 288 files per station-day at native 5-min cadence, measured
           at ~250 files/s, so a full 11-year pull is ~92M files and days of
           wall clock. Subsample with --cadence if you need B0/B1.

Usage
-----
    python -m iricoeff.fetch_ionosonde --years 2010-2020 --out data/labels
    python -m iricoeff.fetch_ionosonde --years 2015 --route sao --cadence 60 \
        --stations BC840 --out data/labels_b0b1
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import tempfile

import pandas as pd

from .sources import DAT_MISSING, NOAA, get_many, list_links
from .stations import coordinates

# Only these are ever useful as labels; the rest of the .dat columns are
# ionogram diagnostics.
KEEP = ["foF2", "hmF2", "foF1", "hmF1", "foE", "foEs", "TEC"]


def days_present(ursi: str, year: int, route: str) -> list[str]:
    """Day-of-year directories the mirror actually has. Coverage is patchy:
    BC840/2015 has 343 of 365, with days 041-060 simply absent."""
    sub = "daily" if route == "daily" else "individual"
    return [d.strip("/") for d in
            list_links(f"{NOAA}/{ursi}/{year}/{sub}/", r'href="(\d{3}/)"')]


def parse_dat(text: str, ursi: str) -> pd.DataFrame:
    """Parse one station-day .dat file.

    Two traps live in this format:

    1. Every record is preceded by its own two-line header AND most records
       appear twice -- a day with 288 soundings parses to 301 rows, of which
       288 are unique. Deduplicate on timestamp.
    2. A parameter the autoscaler did not measure is written as 0.000, not as
       a sentinel like 9999. foF1 is 0.000 for most night-time records. Loading
       those as real values would teach the model that foF1 collapses to zero
       every night.

    The column set varies by station, so the header is re-read rather than
    assumed.
    """
    names: list[str] = []
    rows = []
    for line in text.splitlines():
        if line.startswith("#"):
            if "UT_Time" in line:
                names = line.replace("#", "").split()[1:]
            continue
        parts = line.split()
        if len(parts) < 4 or not names:
            continue
        try:
            yr, doy, hms = int(parts[0]), int(parts[1]), parts[2]
            vals = [float(v) for v in parts[3:]]
        except ValueError:
            continue
        h, m, s = (int(float(x)) for x in hms.split(":"))
        when = (dt.datetime(yr, 1, 1) + dt.timedelta(days=doy - 1, hours=h,
                                                     minutes=m, seconds=s))
        rows.append({"datetime": when,
                     **dict(zip(names, vals))})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).drop_duplicates(subset="datetime")
    df.insert(0, "ursi", ursi)
    for c in df.columns:
        if c in KEEP:
            df[c] = df[c].mask(df[c] == DAT_MISSING)
    cols = ["ursi", "datetime"] + [c for c in KEEP if c in df.columns]
    return df[cols].sort_values("datetime").reset_index(drop=True)


def fetch_daily(ursi: str, year: int, parallel: int = 16,
                doys: range | None = None) -> pd.DataFrame:
    days = days_present(ursi, year, "daily")
    if doys is not None:
        days = [d for d in days if int(d) in doys]
    if not days:
        return pd.DataFrame()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = {f"{NOAA}/{ursi}/{year}/daily/{d}/misc/{ursi}_{year}{d}.dat":
                os.path.join(tmp, f"{d}.dat") for d in days}
        ok = get_many(jobs, parallel=parallel)
        frames = [parse_dat(open(jobs[u], errors="replace").read(), ursi)
                  for u, good in ok.items() if good]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_sao(ursi: str, year: int, cadence_min: int = 60,
              parallel: int = 16, doys: range | None = None) -> pd.DataFrame:
    """SAO route -- the only way to get B0/B1. Needs `pip install pynasonde`.

    pynasonde 1.3.0 under-declares its dependencies; you will also need
    loguru lxml pytz timezonefinder xarray joblib pysolar pytesseract
    beautifulsoup4 opencv-python-headless before `import` succeeds.
    """
    from pynasonde.digisonde.parsers.sao import SaoExtractor

    out = []
    for d in days_present(ursi, year, "sao"):
        if doys is not None and int(d) not in doys:
            continue
        base = f"{NOAA}/{ursi}/{year}/individual/{d}/scaled/"
        names = list_links(base, rf'href="({ursi}_\d+\.SAO)"')
        keep = _subsample(names, cadence_min)
        if not keep:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            jobs = {base + n: os.path.join(tmp, n) for n in keep}
            ok = get_many(jobs, parallel=parallel)
            for url, good in ok.items():
                if not good:
                    continue
                try:
                    rec = SaoExtractor(jobs[url], extract_time_from_name=True,
                                       extract_stn_from_name=True).extract()
                except Exception:
                    continue
                sc = rec.get("Scaled", {})
                out.append({"ursi": ursi,
                            "datetime": _time_from_name(os.path.basename(
                                jobs[url])),
                            **{k: _nan_if_fill(sc.get(k))
                               for k in ("foF2", "hmF2", "B0", "B1", "TEC")}})
    df = pd.DataFrame(out)
    return df.sort_values("datetime").reset_index(drop=True) if len(df) else df


def _nan_if_fill(v):
    from .sources import SAO_MISSING
    return float("nan") if v is None or float(v) >= SAO_MISSING else float(v)


def _time_from_name(name: str) -> dt.datetime:
    """BC840_2015076120005.SAO -> 2015-03-17 12:00:05."""
    stamp = re.search(r"_(\d{13})\.SAO", name, re.I).group(1)
    yr, doy = int(stamp[:4]), int(stamp[4:7])
    h, m, s = int(stamp[7:9]), int(stamp[9:11]), int(stamp[11:13])
    return dt.datetime(yr, 1, 1) + dt.timedelta(days=doy - 1, hours=h,
                                                minutes=m, seconds=s)


def _subsample(names: list[str], cadence_min: int) -> list[str]:
    if cadence_min <= 5:
        return names
    picked, last = [], None
    for n in sorted(names):
        t = _time_from_name(n)
        if last is None or (t - last).total_seconds() >= cadence_min * 60:
            picked.append(n)
            last = t
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", required=True,
                    help="2015 or 2010-2020")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--route", choices=("daily", "sao"), default="daily")
    ap.add_argument("--cadence", type=int, default=60,
                    help="minutes between SAO records (sao route only)")
    ap.add_argument("--stations", nargs="*",
                    help="URSI codes; default is every located station")
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--days", help="limit to a day-of-year range, e.g. 70-80; "
                                   "useful for a smoke test before a full pull")
    ap.add_argument("--coords", help="JSON {code: {lat, lon}} for stations the "
                                     "inventory cannot place, e.g. from SAO headers")
    args = ap.parse_args()
    doys = None
    if args.days:
        d0, _, d1 = args.days.partition("-")
        doys = range(int(d0), int(d1 or d0) + 1)

    lo, _, hi = args.years.partition("-")
    years = range(int(lo), int(hi or lo) + 1)
    # GIRO's live list when it answers, pynasonde's table when it returns 504.
    inv = coordinates()
    if args.coords:
        with open(args.coords) as fh:
            extra = json.load(fh)
        inv = {**{c: {"lat": v["lat"], "lon": v["lon"]} for c, v in extra.items()
                  if v.get("lat") is not None}, **inv}
    codes = args.stations or sorted(inv)
    os.makedirs(args.out, exist_ok=True)

    for ursi in codes:
        for year in years:
            dest = os.path.join(args.out, f"{ursi}_{year}.parquet")
            if os.path.exists(dest):
                print(f"{ursi} {year}: cached")
                continue
            df = (fetch_daily(ursi, year, args.parallel, doys)
                  if args.route == "daily"
                  else fetch_sao(ursi, year, args.cadence, args.parallel, doys))
            if df.empty:
                print(f"{ursi} {year}: no data")
                continue
            meta = inv.get(ursi, {})
            df["lat"] = meta.get("lat")
            df["lon"] = meta.get("lon")
            df.to_parquet(dest, index=False)
            print(f"{ursi} {year}: {len(df):>6} records -> {dest}")


if __name__ == "__main__":
    main()
