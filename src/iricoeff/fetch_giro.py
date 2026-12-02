"""Fetch foF2 and hmF2 straight from Lowell GIRO's DIDBase, for years past the NOAA mirror.

The NOAA mirror (``fetch_ionosonde``) stops in late 2024. GIRO's
``fastchar/getbest`` service, which its DIDBase web form redirects to,
returns the same stations' characteristics as plain text for any interval:

    # Time                    CS   foF2 QD   hmF2 QD
    2025-06-15T00:00:00.000Z  60  5.775 //  273.9 //

CS is ARTIST's autoscaling confidence (999 manual, -1 unknown); a missing
value is ``---``. "Best" means a manual scaling where one exists, else the
autoscaled one. Under load the public guest access answers HTTP 200 with
``# STATUS: ERROR`` in the header, so the status line is checked, not the
HTTP code, and an error is retried after a growing pause.

Files are written one per station-year as ``{URSI}_{year}.parquet`` with
columns ursi, datetime (UT), foF2, hmF2, cs, lat, lon, the layout of
``fetch_ionosonde``'s files, so the same loaders read them. No values are
filtered here; the loaders apply E001's bounds. Data are CC-BY-NC-SA 4.0
under GIRO's Rules of the Road and need acknowledgement of each station's
provider.

    PYTHONPATH=src python3 -m iricoeff.fetch_giro --stations JR055 \
        --years 2025 --months 1-12 --coords data/positions_full.json --out data/labels_giro
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import urllib.parse

import numpy as np
import pandas as pd

from .sources import get

GETBEST = "https://lgdc.uml.edu/fastchar/getbest"
PAUSES = (60, 120, 300, 600, 1200)           # seconds, after a STATUS: ERROR reply


class GiroError(RuntimeError):
    pass


def url(ursi: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    fmt = "%Y/%m/%d %H:%M:%S"
    return GETBEST + "?" + urllib.parse.urlencode({
        "ursiCode": ursi, "charName": "foF2,hmF2", "DMUF": "3000",
        "fromDate": start.strftime(fmt), "toDate": end.strftime(fmt)})


def parse(text: str, ursi: str) -> pd.DataFrame:
    """The data rows of a getbest reply; raises GiroError on an error status."""
    for line in text.splitlines():
        if line.startswith("# STATUS") and "ERROR" in line:
            raise GiroError(line[:200])
    rows = []
    for line in io.StringIO(text):
        if line.startswith("#") or not line.strip():
            continue
        tok = line.split()
        num = lambda s: np.nan if s.startswith("-") and s.strip("-") == "" else float(s)  # noqa: E731
        rows.append({"datetime": pd.Timestamp(tok[0]).tz_convert(None),
                     "cs": float(tok[1]), "foF2": num(tok[2]),
                     "hmF2": num(tok[4]) if len(tok) > 4 else np.nan})
    df = pd.DataFrame(rows, columns=["datetime", "cs", "foF2", "hmF2"])
    df.insert(0, "ursi", ursi)
    return df.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)


def getbest(ursi: str, start, end, log=print) -> pd.DataFrame:
    """One interval, retried after a growing pause while GIRO reports an error."""
    for pause in (*PAUSES, None):
        try:
            return parse(get(url(ursi, pd.Timestamp(start), pd.Timestamp(end))).decode(
                "utf-8", "replace"), ursi)
        except GiroError as e:
            if pause is None:
                raise
            log(f"  {ursi} {start}: {e}; retrying in {pause} s")
            time.sleep(pause)


def fetch_year(ursi, year, months, lat, lon, out, pause=10.0, log=print):
    path = os.path.join(out, f"{ursi}_{year}.parquet")
    if os.path.exists(path):
        log(f"{ursi} {year}: cached")
        return
    parts = []
    for m in months:
        # each month is kept as it arrives, so a run stopped by GIRO's
        # errors resumes where it left off
        part = os.path.join(out, "months", f"{ursi}_{year}_{m:02d}.parquet")
        if os.path.exists(part):
            parts.append(pd.read_parquet(part))
            continue
        start = pd.Timestamp(year, m, 1)
        parts.append(getbest(ursi, start, start + pd.offsets.MonthBegin(1), log))
        os.makedirs(os.path.dirname(part), exist_ok=True)
        parts[-1].to_parquet(part, index=False)
        time.sleep(pause)
    df = pd.concat(parts, ignore_index=True)
    df = df[(df.datetime >= pd.Timestamp(year, 1, 1))
            & (df.datetime < pd.Timestamp(year + 1, 1, 1))]
    df = df.drop_duplicates("datetime").reset_index(drop=True)
    if df[["foF2", "hmF2"]].notna().any(axis=None):
        df["lat"], df["lon"] = lat, lon
        os.makedirs(out, exist_ok=True)
        df.to_parquet(path, index=False)
        log(f"{ursi} {year}: {len(df)} records, {df.foF2.notna().sum()} with foF2")
    else:
        log(f"{ursi} {year}: no data")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stations", nargs="+", required=True)
    ap.add_argument("--years", required=True, help="e.g. 2025 or 2025-2026")
    ap.add_argument("--months", default="1-12", help="e.g. 1-12 or 1-10")
    ap.add_argument("--coords", default="data/positions_full.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=10.0, help="seconds between requests")
    args = ap.parse_args()
    y0, _, y1 = args.years.partition("-")
    m0, _, m1 = args.months.partition("-")
    pos = json.load(open(args.coords))
    for s in args.stations:
        for y in range(int(y0), int(y1 or y0) + 1):
            fetch_year(s, y, range(int(m0), int(m1 or m0) + 1), pos[s]["lat"], pos[s]["lon"],
                       args.out, args.pause, log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
