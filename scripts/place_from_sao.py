"""Place stations the inventory could not, from their own SAO file headers.

An SAO file's third line holds the geophysical constants in 7-character
fields: gyrofrequency, dip angle, then the station's geographic latitude and
longitude (degrees east, 0 to 360). The fourth line names the station. This
reads one file per station, keeps the coordinates, and fills the empty lat
and lon columns of that station's label files so the loaders can read them.
Checked on EI764, whose inventory position it reproduces (64.660, -147.070).

    PYTHONPATH=src python3 scripts/place_from_sao.py --labels data/labels_highlat \
        --out data/sao_coords.json SO166:2014:200 MM168:2013:200 LO168:2015:200
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import pandas as pd

from iricoeff.sources import NOAA, get, list_links


def header(code: str, year: int, doy: str) -> list[str]:
    base = f"{NOAA}/{code}/{year}/individual/{doy}/scaled/"
    for a in range(5):
        try:
            name = list_links(base, r'href="([^"]+\.SAO)"')[0]
            time.sleep(2)
            return [base + name] + get(base + name).decode("ascii", "replace").splitlines()
        except RuntimeError:
            time.sleep(20 * (a + 1))
    raise RuntimeError(f"{code}: no SAO header after retries")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("stations", nargs="+", help="CODE:YEAR:DOY of one SAO file to read")
    args = ap.parse_args()

    placed = {}
    for item in ["EI764:2016:100"] + args.stations:          # EI764 is the check
        code, year, doy = item.split(":")
        url, *lines = header(code, int(year), doy)
        consts = lines[2]
        lat, lon = (float(consts[i:i + 7]) for i in (14, 21))
        lon = lon - 360.0 if lon > 180 else lon
        placed[code] = {"lat": lat, "lon": lon, "header": lines[3].strip(), "source": url}
        print(f"{code}: lat {lat:.3f}, lon {lon:.3f}; {lines[3].strip()[:60]}")
        time.sleep(5)
    check = placed.pop("EI764")
    ok = abs(check["lat"] - 64.660) < 0.01 and abs(check["lon"] + 147.070) < 0.01
    print(f"check EI764 against the inventory: {check['lat']:.3f}, {check['lon']:.3f} "
          f"-> {'match' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("SAO header layout not as expected; stop")

    for code, c in placed.items():
        for f in sorted(glob.glob(os.path.join(args.labels, f"{code}_*.parquet"))):
            df = pd.read_parquet(f)
            df["lat"], df["lon"] = c["lat"], c["lon"]
            df.to_parquet(f, index=False)
        print(f"{code}: filled lat and lon in its label files")
    with open(args.out, "w") as fh:
        json.dump(placed, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
