"""The split rules: storms are never cut, and no training hour sits near a held-out one."""
import numpy as np
import pandas as pd

from iricoeff import splits as sp

HOURS = pd.date_range("2013-12-01", "2014-02-28 23:00", freq="h")
SPEC = {
    "gap_hours": 72,
    "storm_window_hours": [-24, 72],
    "year": {"val": [], "test": [2014]},
    "storms": [
        # minimum in 2013, window runs into 2014: the whole window stays train
        {"t_min": "2013-12-31T20:00:00", "dst_min": -120.0, "split": "test"},
        {"t_min": "2014-02-10T00:00:00", "dst_min": -150.0, "split": "test"},
    ],
}


def test_year_split_keeps_storm_whole():
    lab = sp.time_labels(SPEC, "year", HOURS)
    window = (HOURS >= "2013-12-30T20:00") & (HOURS <= "2014-01-03T20:00")
    assert set(lab[window]) <= {"train", "gap"}
    assert lab[pd.Timestamp("2014-02-01 12:00")] == "test"


def test_gap_separates_train_from_held_out():
    for axis in ("year", "storm"):
        lab = sp.time_labels(SPEC, axis, HOURS)
        train = lab.index[lab == "train"]
        held = lab.index[lab.isin(["val", "test"])]
        gaps = np.abs(train.values[:, None] - held.values[None, :]).min(axis=1)
        assert (gaps > np.timedelta64(72, "h")).all()


def test_find_storms_merges_close_minima():
    dst = pd.Series(0.0, index=pd.date_range("2015-03-01", periods=240, freq="h"))
    dst.iloc[10:20] = -120.0
    dst.iloc[15] = -130.0
    dst.iloc[40:50] = -110.0      # 25 h after the first minimum: merged
    dst.iloc[200:210] = -105.0    # far away: a second storm
    found = sp.find_storms(dst)
    assert [s["dst_min"] for s in found] == [-130.0, -105.0]


def test_sites_group_colocated_transitively():
    stns = [{"ursi": "A", "lat": 50.0, "lon": 10.0},
            {"ursi": "B", "lat": 50.1, "lon": 10.0},    # 11 km from A
            {"ursi": "C", "lat": 50.2, "lon": 10.0},    # 11 km from B, 22 from A
            {"ursi": "D", "lat": 51.0, "lon": 10.0}]    # 89 km from C
    groups = sorted(sorted(s["ursi"] for s in g) for g in sp.sites(stns, 20.0))
    assert groups == [["A", "B", "C"], ["D"]]
