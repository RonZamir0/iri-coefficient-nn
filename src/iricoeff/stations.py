"""Station inventory: which ionosondes exist, where, and over what years.

Coordinates come from GIRO's live station list when it is up, and from
pynasonde's bundled table otherwise. Coverage comes from directory listings on
the NOAA mirror, which is the only source that says what data actually exists
rather than what a station claims to cover.

Known gap, measured 2026-11-10: the mirror holds **163** station codes but only
**92** could be given coordinates, and **45 of the unplaced ones have
2010-2020 data**. Several look like re-issued codes for stations already
located (BD840 beside BC840 for Boulder; TO536 beside TO535), but guessing
would put a station in the wrong place, so they are reported rather than
assumed. GIRO's live list placed none of them when it was reachable on
2026-11-02, so their coordinates must come from another source.

    python -m iricoeff.stations --out data/stations.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor

from .sources import NOAA, get, stations as giro_stations

R_EARTH_KM = 6371.0


def great_circle(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = (math.sin(dp / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2)
    return 2 * R_EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def _bundled_coords() -> dict:
    """pynasonde's static station table, used when GIRO is unreachable."""
    try:
        import pandas as pd
        import pynasonde
    except ImportError:
        return {}
    csv = os.path.join(os.path.dirname(pynasonde.__file__),
                       "digisonde_station_codes.csv")
    if not os.path.exists(csv):
        return {}
    out = {}
    for r in pd.read_csv(csv).itertuples():
        lon = float(r.LONG)
        out[r.URSI] = {"name": str(r.STATIONNAME), "lat": float(r.LAT),
                       "lon": lon - 360.0 if lon > 180 else lon}
    return out


def coordinates() -> dict:
    """URSI code -> {name, lat, lon}, preferring GIRO's live list."""
    coords = _bundled_coords()
    try:
        for s in giro_stations():
            coords[s["ursi"]] = {"name": s["name"], "lat": s["lat"],
                                 "lon": s["lon180"]}
    except Exception as exc:                       # GIRO returns 504 often
        print(f"  GIRO station list unavailable ({exc.__class__.__name__}); "
              f"using bundled coordinates only")
    return coords


def mirror_codes() -> list[str]:
    """Every station code the NOAA mirror holds data for."""
    html = get(f"{NOAA}/").decode("utf-8", "replace")
    # URSI codes can end in an underscore (NI63_, PO09_), so allow it.
    return sorted(set(re.findall(r'href="([A-Z0-9_]{5})/"', html)))


def _years(code: str) -> tuple[str, list[int]]:
    html = get(f"{NOAA}/{code}/").decode("utf-8", "replace")
    return code, sorted({int(y) for y in
                         re.findall(r'href="((?:19|20)\d{2})/"', html)})


def inventory(cycle=(2010, 2020), parallel: int = 16) -> list[dict]:
    """Build the full inventory. ~161 directory listings, well under a minute."""
    coords = coordinates()
    codes = mirror_codes()
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        years = dict(ex.map(_years, codes))

    lo, hi = cycle
    out = []
    for c in codes:
        ys = years.get(c, [])
        meta = coords.get(c, {})
        out.append({
            "ursi": c,
            "name": meta.get("name"),
            "lat": meta.get("lat"),
            "lon": meta.get("lon"),
            "years": ys,
            "n_years": len(ys),
            "cycle": len([y for y in ys if lo <= y <= hi]),
            "first": ys[0] if ys else None,
            "last": ys[-1] if ys else None,
        })
    return out


def usable(inv: list[dict], min_cycle: int = 9) -> list[dict]:
    """Stations with coordinates and enough solar-cycle coverage to train on."""
    return [s for s in inv
            if s["lat"] is not None and s["cycle"] >= min_cycle]


def spread(stns: list[dict], n: int) -> list[dict]:
    """Pick ``n`` stations with maximum geographic spread.

    Greedy farthest-point sampling, seeded from the best-covered station. Use
    this rather than picking by record count: the gate's decorrelation estimate
    needs pairs separated by 1,000-5,000 km, and a set chosen by data volume
    collapses onto Europe and North America.
    """
    if not stns:
        return []
    pool = list(stns)
    chosen = [max(pool, key=lambda s: s["cycle"])]
    while len(chosen) < min(n, len(pool)):
        best, best_d = None, -1.0
        for s in pool:
            if s in chosen:
                continue
            near = min(great_circle(s["lat"], s["lon"], t["lat"], t["lon"])
                       for t in chosen)
            if near > best_d:
                best, best_d = s, near
        if best is None:
            break
        chosen.append(best)
    return chosen


def worst_void(stns: list[dict], step: float = 2.0) -> tuple[float, float, float]:
    """Largest distance from anywhere on Earth to the nearest station.

    Returns (km, lat, lon). Measured 2026-11-10 against the 49 stations with
    >=9 cycle years: **5,076 km, in the South Pacific near 36S 120W** -- about
    seven times the ~700 km the full basis can resolve. That number is the
    scale of the problem the transfer-radius experiment exists to measure.
    """
    if not stns:
        return 0.0, 0.0, 0.0
    worst, wlat, wlon = 0.0, 0.0, 0.0
    lat = -90.0
    while lat <= 90.0:
        lon = -180.0
        while lon <= 180.0:
            d = min(great_circle(lat, lon, s["lat"], s["lon"]) for s in stns)
            if d > worst:
                worst, wlat, wlon = d, lat, lon
            lon += step
        lat += step
    return worst, wlat, wlon


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--min-cycle", type=int, default=9)
    ap.add_argument("--spread", type=int, default=0,
                    help="also print this many maximally spread stations")
    args = ap.parse_args()

    print("building station inventory...")
    inv = inventory()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(inv, fh, indent=1)

    located = [s for s in inv if s["lat"] is not None]
    unplaced = [s for s in inv if s["lat"] is None and s["cycle"] > 0]
    good = usable(inv, args.min_cycle)

    print(f"\n{len(inv):>4} station codes on the NOAA mirror")
    print(f"{len(located):>4} with coordinates")
    print(f"{len(unplaced):>4} unplaced but holding modern data  <- GIRO does "
          f"not place these either")
    print(f"{len([s for s in located if s['cycle'] >= 11]):>4} with all 11 "
          f"cycle years")
    print(f"{len(good):>4} usable (located, cycle >= {args.min_cycle})")

    km, la, lo = worst_void(good)
    print(f"\nworst void: {km:,.0f} km from the nearest usable station "
          f"(near {la:.0f}, {lo:.0f})")
    print(f"wrote {args.out}")

    if args.spread:
        picked = spread(good, args.spread)
        print(f"\n{len(picked)} maximally spread stations:")
        print("  --stations " + " ".join(s["ursi"] for s in picked))


if __name__ == "__main__":
    main()
