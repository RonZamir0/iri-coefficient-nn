"""Frozen train/validation/test splits: by station, by year and by storm.

The objective names three shift axes, and each is its own split rather than one
nested split: holding out whole years leaves almost no test storms, and holding
out storms says nothing about solar extrapolation. The frozen choices live in
``splits/v1.json``, and a second storm split with Kp G1 events as the storms
in ``splits/g1_v1.json`` (D13, read with axis "storm"); this module turns them
into hour labels so that every training and evaluation script applies the
same rule.

Two rules hold on every time axis:

* A storm is never cut. Its window, 24 h before the Dst minimum to 72 h after,
  takes the label of the hour of its minimum.
* Training hours within ``gap_hours`` of a validation or test hour become
  ``gap`` and are dropped, so no context window straddles the split. Five-minute
  and hourly data are autocorrelated; a random split would invent skill.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

TRAIN, VAL, TEST, GAP = "train", "val", "test", "gap"


def find_storms(dst: pd.Series, threshold: float = -100.0,
                onset: float = -50.0, merge_hours: int = 72) -> list[dict]:
    """Storms from hourly Dst: each run below ``onset`` whose minimum reaches
    ``threshold``, with minima closer than ``merge_hours`` merged into the
    deeper one. Returns [{"t_min": ISO string, "dst_min": nT}] in time order.
    """
    below = dst <= onset
    runs = (below != below.shift()).cumsum()
    found = []
    for _, s in dst[below].groupby(runs[below]):
        if s.min() <= threshold:
            found.append((s.idxmin(), float(s.min())))
    merged: list[tuple] = []
    for t, m in found:
        if merged and t - merged[-1][0] <= pd.Timedelta(hours=merge_hours):
            if m < merged[-1][1]:
                merged[-1] = (t, m)
        else:
            merged.append((t, m))
    return [{"t_min": t.isoformat(), "dst_min": m} for t, m in merged]


def _storm_windows(spec: dict):
    before, after = spec["storm_window_hours"]
    for s in spec["storms"]:
        t = pd.Timestamp(s["t_min"])
        yield s, t + pd.Timedelta(hours=before), t + pd.Timedelta(hours=after)


def _apply_gap(labels: pd.Series, gap_hours: int) -> pd.Series:
    held = (labels != TRAIN).to_numpy()
    if not held.any():
        return labels
    # distance in hours from each hour to the nearest held-out hour
    hours = ((labels.index - labels.index[0]) / pd.Timedelta(hours=1)).to_numpy()
    held_h = hours[held]
    pos = np.searchsorted(held_h, hours)
    left = np.abs(hours - held_h[np.clip(pos - 1, 0, held_h.size - 1)])
    right = np.abs(held_h[np.clip(pos, 0, held_h.size - 1)] - hours)
    near = np.minimum(left, right) <= gap_hours
    out = labels.copy()
    out[(labels == TRAIN).to_numpy() & near] = GAP
    return out


def time_labels(spec: dict, axis: str, index: pd.DatetimeIndex) -> pd.Series:
    """Label each hour train, val, test or gap for the ``year`` or ``storm`` axis."""
    labels = pd.Series(TRAIN, index=index)
    if axis == "year":
        for label in (VAL, TEST):
            labels[index.year.isin(spec["year"][label])] = label
        for s, start, end in _storm_windows(spec):
            year = pd.Timestamp(s["t_min"]).year
            label = (TEST if year in spec["year"][TEST]
                     else VAL if year in spec["year"][VAL] else TRAIN)
            labels[(index >= start) & (index <= end)] = label
    elif axis == "storm":
        for s, start, end in _storm_windows(spec):
            labels[(index >= start) & (index <= end)] = s["split"]
    else:
        raise ValueError(f"axis must be 'year' or 'storm', got {axis!r}")
    return _apply_gap(labels, spec["gap_hours"])


def station_labels(spec: dict, codes) -> dict:
    """Map each station code to train, val or test for the headline station split."""
    split = spec["station"]["headline"]
    out = {}
    for c in codes:
        out[c] = next((k for k in (TEST, VAL, TRAIN) if c in split[k]), None)
    return out


def sites(stns: list[dict], km: float = 20.0) -> list[list[dict]]:
    """Group stations closer than ``km`` into sites, linking transitively.

    Co-located instruments share their errors (E002: r 0.81 and 0.96), so a
    station split must hold out or keep a whole site, never half of one.
    """
    from .stations import great_circle
    groups: list[list[dict]] = []
    for s in stns:
        near = [g for g in groups if any(
            great_circle(s["lat"], s["lon"], t["lat"], t["lon"]) < km for t in g)]
        merged = [s] + [t for g in near for t in g]
        groups = [g for g in groups if g not in near] + [merged]
    return groups


def load(path: str = "splits/v1.json") -> dict:
    with open(path) as f:
        return json.load(f)
