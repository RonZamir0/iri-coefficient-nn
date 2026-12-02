"""Endpoints and the shared fetch layer for the three data sources.

Why not PyVALION's ``download_GIRO_parameters``: it calls
``https://lgdc.uml.edu/common/DIDBGetValues``, which returns HTTP 404 as of
2026-10-14 even though every other servlet on that host is healthy. The NOAA
mirror below serves the same GIRO archive as static files, is faster, and is
trivially parallel. Re-check DIDBGetValues before assuming it is gone for good.

Why curl instead of urllib/requests: on at least one team machine the Python
certifi bundle does not trust these hosts (a TLS-intercepting middlebox whose
root lives only in the OS trust store), while curl -- which uses the OS store on
both macOS and Linux -- works. Shelling out to curl avoids asking every team
member to configure SSL_CERT_FILE, and gives us --parallel for free.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time

NOAA = ("https://data.ngdc.noaa.gov/instruments/remote-sensing/active"
        "/profilers-sounders/ionosonde/data")
OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"
GAMBIT = "https://lgdc.uml.edu/rix/gambit-coeffs"
GIRO_STATIONS = "https://lgdc.uml.edu/common/DIDBFastStationList"

# The .dat files use 0.000, and the SAO files 9999.000, for "not scaled".
# Loading either as a real value is the easiest way to poison training.
DAT_MISSING = 0.0
SAO_MISSING = 9999.0

_CURL = ["curl", "-sS", "--fail", "--retry", "3", "--retry-delay", "2",
         "--max-time", "120", "-A", "IRIsurrogate/0.1 (academic)"]


RETRY_PAUSES = (15, 30, 60, 120, 240, 480)   # seconds, after HTTP 429, 5xx or no reply


def get(url: str) -> bytes:
    """GET one URL. Returns b'' if the server said 404 (a missing day).

    A 429 or 5xx is retried with growing pauses rather than raised, since
    NOAA throttles bursts and GIRO's host returns 504s that clear."""
    for pause in (*RETRY_PAUSES, None):
        p = subprocess.run([*_CURL, url], capture_output=True)
        if p.returncode == 0:
            return p.stdout
        if b"404" in p.stderr:
            return b""
        if pause is None:
            raise RuntimeError(f"{url}: {p.stderr.decode()[:200]}")
        time.sleep(pause)


def get_many(jobs: dict[str, str], parallel: int = 16) -> dict[str, bool]:
    """Download {url: output_path} in parallel. Returns {url: succeeded}.

    Missing days 404 and are reported as False rather than raising -- coverage
    in this archive is patchy by station and year, so that is the normal case,
    not an error. Anything else that fails (HTTP 429, 5xx, no reply) is
    retried with growing pauses, and if it still fails a RuntimeError is
    raised, so a throttled day is never mistaken for a missing one. Before
    2026-11-30 every failure counted as missing, which dropped about 17% of
    the days in data/labels (notes/data_sources.md, trap 5).
    """
    for path in jobs.values():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    todo = dict(jobs)
    for pause in (*RETRY_PAUSES, None):
        with tempfile.NamedTemporaryFile("w", suffix=".curl", delete=False) as fh:
            for url, path in todo.items():
                fh.write(f'url = "{url}"\noutput = "{path}"\n')
            cfg = fh.name
        try:
            p = subprocess.run([*_CURL, "--parallel", "--parallel-max", str(parallel),
                                "--write-out", r"%{http_code} %{url_effective}\n",
                                "--config", cfg], capture_output=True, text=True)
        finally:
            os.unlink(cfg)
        code = dict(reversed(line.split(" ", 1)) for line in p.stdout.splitlines()
                    if " " in line)
        todo = {u: path for u, path in todo.items()
                if code.get(u) not in ("200", "404")}
        if not todo:
            break
        for path in todo.values():
            if os.path.exists(path):
                os.remove(path)
        if pause is None:
            raise RuntimeError(f"{len(todo)} downloads still failing after retries, "
                               f"e.g. {next(iter(todo))} (HTTP {code.get(next(iter(todo)))})")
        time.sleep(pause)
    # a 404 leaves no file or a zero-length one, so trust the filesystem
    return {url: os.path.exists(p) and os.path.getsize(p) > 0
            for url, p in jobs.items()}


def list_links(url: str, pattern: str) -> list[str]:
    """Scrape an Apache autoindex for hrefs matching ``pattern``."""
    return sorted(set(re.findall(pattern, get(url).decode("utf-8", "replace"))))


def stations() -> list[dict]:
    """Live GIRO station inventory: ursi, name, lat, lon.

    ``lon`` is as GIRO publishes it (0-360); ``lon180`` is the -180..180 form
    PyIRI expects.
    """
    html = get(GIRO_STATIONS).decode("utf-8", "replace")
    out = []
    for line in html.split("\n"):
        # URSI codes can end in an underscore (NI63_), so allow it.
        m = re.search(r"ursiCode=([A-Z0-9_]{5})", line)
        if not m:
            continue
        cells = [re.sub(r"<[^>]+>", "", c).strip()
                 for c in re.findall(r"<big>(.*?)</big>", line, re.S)]
        if len(cells) < 5:
            continue
        try:
            lat, lon = float(cells[3]), float(cells[4])
        except ValueError:
            continue
        out.append({"ursi": m.group(1), "name": cells[2], "lat": lat,
                    "lon": lon, "lon180": lon - 360.0 if lon > 180 else lon})
    return out
