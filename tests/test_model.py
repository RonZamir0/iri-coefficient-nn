"""The packaged model reproduces the training scripts exactly.

``iricoeff.model`` is a port of the inputs, network and correction that the
experiment scripts used. These tests run both on the same hours and
stations and require agreement to float32 precision. They need E016's
saved networks and the driver file, and are skipped without them.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from iricoeff import basis, model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, "data", "e016")
DRIVERS = os.path.join(ROOT, "data", "drivers_full.parquet")
needs_data = pytest.mark.skipif(
    not (os.path.exists(os.path.join(WEIGHTS, "model_seen_seed0.pt"))
         and os.path.exists(DRIVERS)), reason="E016 weights or drivers not present")
HOURS = pd.date_range("2024-05-10 12:00", "2024-05-12 11:00", freq="h")
LAT, LON = np.array([40.0, 51.5, -35.3]), np.array([-105.3, -0.6, 149.0])


def scripts():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import e001_gate
    import e005_first_network
    import e007_driver_window
    return e001_gate, e005_first_network, e007_driver_window


@needs_data
def test_features_match_training():
    _, e5, e7 = scripts()
    X0, g0 = e5.driver_features(DRIVERS, HOURS)
    cols = e7.arm_columns(g0, e7.window(1))
    X, g = model.features(model.read_drivers(DRIVERS), HOURS)
    assert list(g) == list(g0[cols])
    np.testing.assert_array_equal(X, X0[:, cols])


@needs_data
def test_predict_matches_training():
    g, e5, e7 = scripts()
    ens = model.load(WEIGHTS)
    drivers = model.read_drivers(DRIVERS)
    out = model.predict(ens, HOURS, LAT, LON, drivers)

    # the training path: E005's network on E016's standardized inputs and
    # each hour's own month basis, PyIRI as shipped from E001's loader
    X0, g0 = e5.driver_features(DRIVERS, HOURS)
    cols = e7.arm_columns(g0, e7.window(1))
    X = model.standardize(X0[:, cols], g0[cols], ens["input_stats"])
    Xt = torch.from_numpy(X.astype(np.float32))
    F = basis.build(2024, 5, np.arange(24.0), LAT, LON, params=g.PARAMS,
                    lmax=basis.LMAX_FULL).F_SH[:e5.N_MODES].transpose(1, 2, 0)
    Ft = torch.from_numpy(F[HOURS.hour].astype(np.float32))
    corr = []
    for p in ens["paths"]:
        ck = torch.load(p, weights_only=False)
        net = e5.Net(Xt.shape[1], np.array(ck["scale"]))
        net.load_state_dict(ck["state_dict"])
        net.eval()
        with torch.no_grad():
            corr.append(net(Xt, Ft).numpy())
    corr = np.mean(corr, 0)                                   # (hour, param, station)
    daily = drivers.f107.resample("1D").first().loc["2024"].to_numpy()
    pyiri = g.pyiri_shipped(2024, LAT, LON, daily)[0]
    rows = ((HOURS - pd.Timestamp("2024-01-01")) / pd.Timedelta(hours=1)).astype(int)
    for i, p in enumerate(model.PARAMS):
        for s in range(LAT.size):
            got = out[out.lat == LAT[s]]
            np.testing.assert_allclose(got[f"{p}_pyiri"], pyiri[i, rows, s], rtol=1e-10)
            np.testing.assert_allclose(got[p] - got[f"{p}_pyiri"], corr[:, i, s],
                                       rtol=1e-4, atol=1e-4 if p == "foF2" else 1e-2)


def test_rejects_short_driver_history():
    d = pd.DataFrame({"f107": 100.0, "kp": 1.0, "dst": 0.0, "ae": 50.0},
                     index=pd.date_range("2024-01-01", periods=24 * 10, freq="h"))
    with pytest.raises(ValueError):
        model.features(d, pd.date_range("2024-01-05", periods=3, freq="h"))


@needs_data
def test_hmf2_fallback_returns_pyiri_above_the_limit():
    ens = model.load(WEIGHTS)
    drivers = model.read_drivers(DRIVERS)
    out = model.predict(ens, HOURS, LAT[:1], LON[:1], drivers, hmf2_max_f107_81=157.0)
    # May 2024's trailing 81-day F10.7 is above 157 sfu throughout
    assert not out.hmF2_corrected.any()
    np.testing.assert_array_equal(out.hmF2, out.hmF2_pyiri)
    assert (out.foF2 != out.foF2_pyiri).all()
