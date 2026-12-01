"""Check a label folder against the day directories NOAA lists.

For every CODE_YEAR.parquet, counts the days that hold at least one record
and the day directories under NOAA's daily/ listing for that station-year.
A station-year is short when it holds under 95% of the listed days. Short
years are either throttled downloads (refetch them) or listed days with no
file (NOAA's own gap); `--probe` samples up to 5 missing days per short
year and counts those with data lines. A listed day's file can hold only
headers, or another day's records (MZ152 2012); both are NOAA's gap, not
throttling. Writes a CSV and prints a summary. Lists only; never
changes the folder.

    PYTHONPATH=src python3 scripts/check_label_days.py --labels data/labels_full \
        --out data/labels_full_days.csv [--probe]
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import time

import pandas as pd

from iricoeff.sources import NOAA, get, list_links


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.labels, "*.parquet"))):
        code, year = os.path.basename(f)[:-8].rsplit("_", 1)
        have = set(pd.read_parquet(f, columns=["datetime"]).datetime.dt.strftime("%j"))
        listed = [d.strip("/") for d in
                  list_links(f"{NOAA}/{code}/{year}/daily/", r'href="(\d{3}/)"')]
        miss = sorted(set(listed) - have)
        row = {"station": code, "year": int(year), "days_file": len(have),
               "days_listed": len(listed), "short": len(have) < 0.95 * len(listed)}
        if args.probe and row["short"]:
            sample = random.Random(0).sample(miss, min(5, len(miss)))
            # a listed day's file can be headers only, so count data lines
            row["probe_present"] = sum(
                any(ln.strip() and not ln.startswith(b"#") for ln in get(
                    f"{NOAA}/{code}/{year}/daily/{d}/misc/{code}_{year}{d}.dat").splitlines())
                for d in sample)
            row["probe_n"] = len(sample)
        rows.append(row)
        time.sleep(0.3)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    short = df[df.short]
    print(f"{len(df)} station-years, {len(short)} short; days held "
          f"{int(df.days_file.sum())} of {int(df.days_listed.sum())} listed "
          f"({df.days_file.sum() / max(df.days_listed.sum(), 1):.1%})")
    if len(short):
        print(short.to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
