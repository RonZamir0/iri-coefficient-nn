"""Read one SAO header per unplaced station (data since 2000) for its position.

For each code: its latest year with data, a day directory under
individual/ (the middle one listed), the first .SAO file in it. Parses lat and lon from the third
line (7-character fields 3 and 4) and keeps the name line. Read only; writes
data/sao_coords_unplaced.json.

    python3 scripts/probe_unplaced.py      # about 10 min, paced for NOAA
"""
import json
import os
import sys
import time

sys.path.insert(0, "src")
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402
import PyIRI.sh_library as shl                           # noqa: E402
from iricoeff.sources import NOAA, get, list_links       # noqa: E402

OUT = "data/sao_coords_unplaced.json"


def retry(f, *a):
    for k in range(5):
        try:
            return f(*a)
        except RuntimeError as e:
            if "404" in str(e):
                return None
            time.sleep(20 * (k + 1))
    return None


inv = json.load(open("data/stations.json"))
codes = [s for s in inv if s["lat"] is None and s["last"] and s["last"] >= 2000]
res = {}
for s in sorted(codes, key=lambda s: -s["n_years"]):
    c = s["ursi"]
    out = {"years": [y for y in s["years"] if y >= 2000]}
    for y in sorted(out["years"], reverse=True)[:3]:
        days = retry(list_links, f"{NOAA}/{c}/{y}/individual/", r'href="(\d{3}/)"') or []
        time.sleep(1.5)
        if not days:
            continue
        base = f"{NOAA}/{c}/{y}/individual/{days[len(days) // 2]}scaled/"
        files = retry(list_links, base, r'href="([^"]+\.SAO)"') or []
        time.sleep(1.5)
        if not files:
            continue
        raw = retry(get, base + files[0])
        time.sleep(1.5)
        if not raw:
            continue
        lines = raw.decode("ascii", "replace").splitlines()
        try:
            lat, lon = float(lines[2][14:21]), float(lines[2][21:28])
        except (ValueError, IndexError):
            out["error"] = f"unparsed header: {lines[2][:40]!r}"
            break
        lon = lon - 360.0 if lon > 180 else lon
        qd = shl.Apex(np.array([lat]), np.array([lon]), pd.Timestamp(2015, 1, 1),
                      "GEO_2_MLT")[0][0] if abs(lat) <= 90 else None
        out.update({"lat": lat, "lon": lon, "qd": None if qd is None else float(qd),
                    "name": lines[3].strip()[:70], "source": base + files[0]})
        break
    else:
        out.setdefault("error", "no SAO file found in the latest 3 years")
    res[c] = out
    print(c, {k: v for k, v in out.items() if k not in ("source", "years")}, flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print(f"wrote {OUT}")
