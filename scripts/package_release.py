"""Package research release v1 (D21): E016's seen ensemble into models/v1.

Copies ``data/e016/model_seen_seed{0..4}.pt`` unchanged and writes
``manifest.json`` beside them: the model version, the 61 inputs in order,
their standardization, the output scale, the seeds and each file's sha256,
the split and data snapshot it trained on, the code commit, the hmF2
fallback and E017's headline scores. ``iricoeff.model.load`` reads the
manifest, checks the hashes and applies its fallback by default.

    PYTHONPATH=src python3 scripts/package_release.py --out models/v1

Rerunning rewrites the manifest with the current commit; the weights and
every other field are unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import torch

from iricoeff import model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = "data/e016"
SEEDS = range(5)
SPLITS = "splits/v4.json"
DRIVERS = "data/drivers_full.parquet"
SCORES = "data/e017/summary.json"
SNAPSHOT = ("data-v4.tar.gz",
            "173db8e1aff55105bc5baa25f4e612e33f1d067fa50226d6aaf93b46d5e9f113")
HMF2_MAX_F107_81 = 157.0
E016_COMMIT = "93ba9e5"              # E016's starting commit, plus D20 uncommitted
TRAIN_YEARS = [y for y in range(2010, 2023) if y not in (2014, 2017)]
HEADLINE = {                # E017 readout -> (parameter, model column)
    "foF2 all seen": "seen", "foF2 all new": "new", "foF2 G1 seen": "seen",
    "foF2 event 2024-05-11 seen": "seen", "foF2 F10.7 >= 200 seen": "seen",
    "foF2 QD polar cap new": "new",
    "hmF2 all seen": "seen", "hmF2 all new": "new", "hmF2 2024 seen": "seen",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def input_names(groups) -> list[str]:
    """One name per input, newest lag first, matching ``model.features``."""
    names, seen = [], {}
    for g in groups:
        i = seen[g] = seen.get(g, -1) + 1
        names.append({"f107": f"f107 day-{i}", "f107_81": "f107_81 trailing",
                      "kp": f"kp block-{i + 1}", "dst": f"dst hour-{i + 1}",
                      "log1p_ae": f"log1p_ae hour-{i + 1}",
                      "doy": ("doy sin", "doy cos")[i] if g == "doy" else ""}[g])
    return names


def training_f107_81_max() -> float:
    d = model.read_drivers(os.path.join(ROOT, DRIVERS))
    hours = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(f"{y}-01-01", f"{y}-12-31 23:00", freq="h") for y in TRAIN_YEARS]))
    X, g = model.features(d, hours)
    return float(np.nanmax(X[:, list(g).index("f107_81")]))


def headline() -> dict:
    s = json.load(open(os.path.join(ROOT, SCORES)))["summary"]
    out = {}
    for key, col in HEADLINE.items():
        r = s[key]
        out[key] = {"stations": r["scored"],
                    "pyiri_median_rmse": round(r["0"]["median"], 3),
                    "model_median_rmse": round(r[col]["median"], 3),
                    "share_of_pyiri_mse_removed": round(r[col]["share_rung0"], 3),
                    "beats_pyiri_at": r[col]["beats_0"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="models/v1")
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)

    files, ref = {}, None
    for s in SEEDS:
        name = f"model_seen_seed{s}.pt"
        src = os.path.join(ROOT, SOURCE, name)
        shutil.copyfile(src, os.path.join(out, name))
        files[name] = sha256(os.path.join(out, name))
        assert files[name] == sha256(src)
        ck = torch.load(src, weights_only=False)
        if ref is None:
            ref = ck
        elif ck["input_stats"] != ref["input_stats"] or list(ck["groups"]) != list(ref["groups"]):
            raise ValueError(f"{name}: inputs differ within the ensemble")

    groups = [str(g) for g in ref["groups"]]
    feat_groups = [str(g) for g in model.features(
        model.read_drivers(os.path.join(ROOT, DRIVERS)),
        pd.DatetimeIndex(["2015-06-01 12:00"]))[1]]
    if groups != feat_groups:
        raise ValueError("saved input order differs from iricoeff.model.features")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    f107_max = training_f107_81_max()

    manifest = {
        "model_version": "1.0",
        "decision": "D21; trained by E016 (D20), scored once by E017",
        "trained_at_commit": E016_COMMIT,
        "packaged_from_commit": commit,
        "pyiri_version": "0.1.7",
        "architecture": {"type": "MLP", "hidden": model.HIDDEN, "layers": 2,
                         "activation": "GELU", "lmax": model.LMAX,
                         "modes_per_parameter": model.N_MODES,
                         "outputs": list(model.PARAMS)},
        "output_scale": {p: float(v) for p, v in zip(model.PARAMS, ref["scale"])},
        "inputs": {"count": len(groups), "groups": groups, "names": input_names(groups),
                   "standardization": {str(k): {"mean": float(m), "sd": float(sd)}
                                       for k, (m, sd) in ref["input_stats"].items()},
                   "not_standardized": ["doy"],
                   "source": "OMNI2 hourly (iricoeff.fetch_drivers): f107 (1 AU "
                             "adjusted, daily, used from 21 UT), kp, dst, ae; "
                             "trailing 81-day F10.7 mean with at least 60 days"},
        "ensemble": {"seeds": list(SEEDS), "combine": "mean of coefficient corrections",
                     "files": files},
        "training": {"splits": SPLITS, "splits_sha256": sha256(os.path.join(ROOT, SPLITS)),
                     "train_years": TRAIN_YEARS, "validation_years": [2014, 2017],
                     "test_years": [2023, 2024], "stations": len(ref["codes"]),
                     "label_screen": "D19",
                     "data_snapshot": SNAPSHOT[0], "data_snapshot_sha256": SNAPSHOT[1],
                     "f107_81_max": round(f107_max, 1)},
        "hmf2_max_f107_81": HMF2_MAX_F107_81,
        "hmf2_fallback": "above this trailing 81-day F10.7 (sfu) the release returns "
                         "PyIRI's hmF2 unchanged; set after E017's test results (D21)",
        "scores_e017": {"years": [2023, 2024], "units": {"foF2": "MHz", "hmF2": "km"},
                        "note": "seen: the ensemble here, scored without the hmF2 "
                                "fallback; new: each station scored by E016's fold "
                                "network that never saw it, not shipped",
                        "readouts": headline()},
    }
    with open(os.path.join(out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(f"wrote {args.out}: {len(files)} networks, {len(groups)} inputs, "
          f"training f107_81 max {f107_max:.1f}, commit {commit[:7]}")


if __name__ == "__main__":
    main()
