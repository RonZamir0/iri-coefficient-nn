"""GIRO getbest replies parse into fetch_ionosonde's layout, and errors raise.

The reply texts follow ones GIRO returned on 2026-12-01; no network is used.
"""
import numpy as np
import pytest

from iricoeff import fetch_giro

HEADER = """# Global Ionospheric Radio Observatory (GIRO)
# Location: GEO ( 50.0 N    14.6 E ), URSI-Code PQ052, PRUHONICE
# CS [percent] = Autoscaling Confidence Score (from 0 to 100, 999 if manual scaling, -1 if unknown)
#
# Time                    CS   foF2 QD   hmF2 QD
"""


def test_parse_rows_and_missing_values():
    text = HEADER + (
        "2025-06-15T00:05:00.000Z  60  5.775 //  273.9 //\n"
        "2025-06-15T00:00:00.000Z 999  5.700 //  ---   //\n"
        "2025-06-15T00:10:00.000Z  -1  ---   //  280.1 //\n"
        "2025-06-15T00:10:00.000Z  -1  ---   //  280.1 //\n")
    df = fetch_giro.parse(text, "PQ052")
    assert list(df.columns) == ["ursi", "datetime", "cs", "foF2", "hmF2"]
    assert len(df) == 3 and df.datetime.is_monotonic_increasing
    assert df.datetime.dt.tz is None and str(df.datetime.iloc[0]) == "2025-06-15 00:00:00"
    np.testing.assert_array_equal(df.cs, [999, 60, -1])
    assert df.foF2.iloc[1] == 5.775 and np.isnan(df.foF2.iloc[2])
    assert np.isnan(df.hmF2.iloc[0]) and df.hmF2.iloc[2] == 280.1


def test_error_status_raises():
    text = HEADER + ("# STATUS: ERROR (Database connection error org.firebirdsql.jdbc."
                     "FBSQLException: Resource Exception.\n#\n")
    with pytest.raises(fetch_giro.GiroError):
        fetch_giro.parse(text, "PQ052")


def test_empty_reply_is_no_rows():
    assert len(fetch_giro.parse(HEADER, "PQ052")) == 0
