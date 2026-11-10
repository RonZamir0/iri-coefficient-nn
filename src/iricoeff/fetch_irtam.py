"""Download historical IRTAM coefficients from GIRO's GAMBIT archive.

This resolves the open question of whether the assimilative benchmark is
obtainable: it is, for arbitrary past timestamps, as plain text.

Each file carries the coefficient array AND the list of stations that were
assimilated at that moment -- which is exactly what is needed to define an
honest held-out-station experiment. If a station appears in that list, IRTAM
saw its data and a comparison there is not a fair test of spatial transfer.

Two constraints to design around:

* GAMBIT asks for a 15-second minimum between requests. One year at hourly
  cadence is 8760 requests, so ~37 hours of wall clock. Budget for it, run it
  in the background, and never re-download (this script caches).
* The most recent three days are not served.

IRTAM expands in the legacy Jones-Gallet basis, 14 temporal x 76 spatial.
PyIRI does NOT: its coefficient array is (6 params, 2 solar anchors, 11
Fourier, 900 SH). The two coefficient vectors are therefore NOT comparable
term by term -- evaluate both to foF2/hmF2 fields and compare in physical
units instead.

    python -m iricoeff.fetch_irtam --start 2015-03-15 --end 2015-03-20 \
        --cadence 60 --out data/irtam
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import time

import numpy as np

from .sources import GAMBIT, get

CHARS = ("foF2", "hmF2", "B0", "B1")
MIN_INTERVAL_S = 15.0   # GAMBIT's published rate limit


def parse(text: str) -> dict:
    """Split a GAMBIT response into metadata, station list and coefficients."""
    head, _, body = text.partition("# END_HEADER")
    meta = {}
    m = re.search(r"Time of Validity\s+(\S+)", head)
    if m:
        meta["valid"] = m.group(1)
    m = re.search(r"Basis Lengths:\s*(\d+)\(temporal\)\s*x\s*(\d+)\(spatial\)",
                  head)
    if m:
        meta["n_time"], meta["n_space"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Earth Grid:\s*(\d+)\s*lats\s*x\s*(\d+)\s*lons", head)
    if m:
        meta["n_lat"], meta["n_lon"] = int(m.group(1)), int(m.group(2))
    block = head.split("Assimilated stations:")
    if len(block) > 1:
        # Codes are five characters and can end in an underscore (NI63_), so
        # take every line made only of such codes rather than matching letters.
        meta["stations"] = []
        for line in block[1].splitlines():
            words = line.lstrip("#").split()
            if words and all(re.fullmatch(r"[A-Z0-9_]{5}", w) for w in words):
                meta["stations"].extend(words)
    coef = np.array([float(v) for v in body.split()])
    if "n_time" in meta:
        meta["coeffs"] = coef.reshape(meta["n_time"], meta["n_space"])
    else:
        meta["coeffs"] = coef
    return meta


def fetch(start: dt.datetime, end: dt.datetime, cadence_min: int,
          out_dir: str, chars=CHARS) -> int:
    os.makedirs(out_dir, exist_ok=True)
    n, when, last = 0, start, 0.0
    while when <= end:
        for char in chars:
            stamp = when.strftime("%Y.%m.%dT%H:%M")
            dest = os.path.join(out_dir, f"{char}_{when:%Y%m%dT%H%M}.npz")
            if os.path.exists(dest):
                continue
            wait = MIN_INTERVAL_S - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            raw = get(f"{GAMBIT}?time={stamp}&charName={char}").decode(
                "utf-8", "replace")
            if "END_HEADER" not in raw:
                print(f"{char} {stamp}: no data")
                continue
            p = parse(raw)
            np.savez_compressed(dest, coeffs=p["coeffs"],
                                stations=np.array(p.get("stations", [])),
                                valid=p.get("valid", stamp))
            n += 1
            print(f"{char} {stamp}: {p['coeffs'].shape}, "
                  f"{len(p.get('stations', []))} stations")
        when += dt.timedelta(minutes=cadence_min)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--cadence", type=int, default=60, help="minutes")
    ap.add_argument("--chars", nargs="*", default=list(CHARS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    s = dt.datetime.strptime(args.start, "%Y-%m-%d")
    e = dt.datetime.strptime(args.end, "%Y-%m-%d")
    hours = (e - s).total_seconds() / 3600
    n_req = (int(hours * 60 / args.cadence) + 1) * len(args.chars)
    print(f"~{n_req} requests at {MIN_INTERVAL_S:.0f}s each "
          f"= ~{n_req * MIN_INTERVAL_S / 3600:.1f} h\n")
    print(f"wrote {fetch(s, e, args.cadence, args.out, args.chars)} files")


if __name__ == "__main__":
    main()
