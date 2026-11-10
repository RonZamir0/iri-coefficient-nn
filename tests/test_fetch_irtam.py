"""The assimilated-station list defines the headline split, so parse all of it."""
from iricoeff.fetch_irtam import parse

HEADER = """# START_HEADER
# Time of Validity 2015-03-17T12:00:00.000Z
# Earth Grid: 46 lats x 45 lons
# Basis Lengths: 1(temporal) x 2(spatial)
# Assimilated stations:
# AL945 AT138 MZ152 ND61R
# NI63_ NO369 09429
# Requested by unknown from IP:128.138.65.221
# END_HEADER
1.0 2.0
"""


def test_parse_keeps_every_station_code():
    """Codes can start with a digit or end in an underscore (NI63_)."""
    stations = parse(HEADER)["stations"]
    assert stations == ["AL945", "AT138", "MZ152", "ND61R",
                        "NI63_", "NO369", "09429"]
