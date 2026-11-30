"""Download the solar/geomagnetic drivers from OMNI2 hourly.

Use the SPDF yearly flat files, not the OMNIWeb CGI: one 2.8 MB fixed-width
file per year carries every variable at hourly cadence, so a full solar cycle
is 11 requests instead of a form-scraping loop.

    python -m iricoeff.fetch_drivers --years 2010-2020 --out data/drivers.parquet

F10.7 arrives here as the daily value repeated across all 24 hours; this
project feeds that daily value to PyIRI (D1). F10.7_81, the 81-day centred
mean, is computed below for reference and needs 40 days of padding on each end
of the requested range, so the first and last 40 days come back NaN unless you
fetch one extra year on each side. It is centred, so it is never a network
input (D11); scripts compute a trailing mean from the daily column instead.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io

import numpy as np
import pandas as pd

from .sources import OMNI, get

# 1-indexed column positions in omni2_YYYY.dat, per the SPDF format document.
# The file has no header, and unused slots are filled with 9s of varying width,
# which is why each variable needs its own sentinel.
COLS = {
    "year": (1, None), "doy": (2, None), "hour": (3, None),
    "kp10": (39, 99),       # Kp x 10, integer
    "dst": (41, 99999),     # nT
    "ae": (42, 9999),       # nT
    "f107": (51, 999.9),    # solar flux units
    "ap": (50, 999),
}
# SymH is not in OMNI2 hourly -- it exists only in the 1-min OMNI product. Dst
# above is the hourly equivalent; do not add a symh column that is a copy of it.


def _read_year(year: int) -> pd.DataFrame:
    raw = get(OMNI.format(year=year)).decode()
    arr = np.loadtxt(io.StringIO(raw))
    out = {}
    for name, (pos, fill) in COLS.items():
        v = arr[:, pos - 1].astype(float)
        if fill is not None:
            v = np.where(v >= fill, np.nan, v)
        out[name] = v
    df = pd.DataFrame(out)
    df["kp"] = df.pop("kp10") / 10.0
    df["datetime"] = [dt.datetime(int(y), 1, 1)
                      + dt.timedelta(days=int(d) - 1, hours=int(h))
                      for y, d, h in zip(df.year, df.doy, df.hour)]
    return df.drop(columns=["year", "doy", "hour"])


def fetch(years: range) -> pd.DataFrame:
    df = pd.concat([_read_year(y) for y in years], ignore_index=True)
    df = df.sort_values("datetime").reset_index(drop=True)

    # 81-day centred mean of the DAILY F10.7, then broadcast back to hourly.
    daily = (df.set_index("datetime")["f107"].resample("1D").mean())
    df["f107_81"] = (daily.rolling(81, center=True, min_periods=81).mean()
                     .reindex(df["datetime"].dt.floor("D")).to_numpy())

    cols = ["datetime", "f107", "f107_81", "kp", "ap", "dst", "ae"]
    return df[cols]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--years", required=True, help="2015 or 2010-2020")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    lo, _, hi = args.years.partition("-")
    df = fetch(range(int(lo), int(hi or lo) + 1))
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} hourly records -> {args.out}")
    print(df.describe().round(2).to_string())


if __name__ == "__main__":
    main()
