# Data sources

All three were tested end to end against live servers. Timings are measured, not
estimated. Commands are in `README.md`; this file is the reference for what the
sources are, what they cost, and what is wrong with them.

## Labels: ionosonde characteristics

`DIDBGetValues`, the endpoint `PyVALION.download_GIRO_parameters` calls, returns
**HTTP 404** while every other servlet on `lgdc.uml.edu` is healthy, and the
host itself intermittently returns 504. NOAA mirrors the whole GIRO archive as
static files, which is faster, trivially parallel, and also carries the electron
density profiles:

```
https://data.ngdc.noaa.gov/instruments/remote-sensing/active/
    profilers-sounders/ionosonde/data/{URSI}/{year}/...
```

Two routes, trading coverage against parameters:

| | `daily` route | `sao` route |
|---|---|---|
| Granularity | one file per station-day (~94 KB) | one file per sounding (~5.5 KB) |
| Parameters | foF2, hmF2, foF1, hmF1, foE, foEs, TEC | full 49-character URSI set including B0, B1, plus the 91-point EDP |
| Measured rate | ~50 files/s over 16 connections | ~250 files/s |
| Full 11 years | ~1.5 h, ~30 GB transferred | ~92M files, days of wall clock |
| Verdict | default | subsample with `--cadence 60` |

Measured: 76,725 records for BC840/2015 in 5.7 s on the daily route.

B0 and B1 are only on the SAO route. They are also *fitted* by ARTIST against an
assumed IRI-shaped profile rather than measured, which is why the project
targets foF2 and hmF2 instead.

PyVALION is still worth installing for `find_G_and_y` (station forward
operator), `find_residuals`, `robust_iterative_filter` and `download_Jason_TEC`.
Only its GIRO downloader is unusable.

## Drivers: OMNI2

Use the SPDF yearly flat files, not the OMNIWeb CGI. One 2.8 MB fixed-width file
per year carries every variable at hourly cadence, so a full solar cycle is 11
requests and seconds of wall clock.

```
https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{YYYY}.dat
```

Yields hourly `f107, f107_81, kp, ap, dst, ae`. Sanity check: the 2015 Dst
minimum of -234 nT recovers the St Patrick's Day storm.

Notes:

- Time convention, checked 2026-11-18 in the format document `omni2.text`
  and OMNIWeb's `ow_data.html`. A row at hour H is the average from H:00 to
  H+1:00. Kp is repeated over 3-hour blocks starting at 00, 03, 06 UT and so
  on. F10.7 is measured near 20 UT and repeated over the whole UT day, from
  00 UT. Both repetitions were confirmed in `data/drivers.parquet`: no Kp
  block aligned on 00 UT and no UT day holds more than one value, 2009 to
  2021. Kp is stored in tenths in the raw file (27, 30, 33 for 3-, 3, 3+);
  the fetcher converts it.
- OMNI2's F10.7 is "adjusted for 1 A.U", not the observed flux. The
  adjustment removes a yearly swing of about 7% from the Earth-Sun distance.
- AE for 1990 to 2020 is provisional, not final. Dst is final through 2020.
  Both are quicklook for the most recent months.
- Fill values in the raw file: Kp 99, Dst 99999, AE 9999, F10.7 999.9.
- Fetch one extra year on each end of the range you want. `f107_81` is an
  81-day centred mean, so the first and last 40 days come back NaN.
- Do not feed `f107_81` to a network. It is centered, so it uses 40 days of
  future data, which D11 rules out, and its `min_periods=81` lets each missing
  F10.7 day blank 81 days (5,832 hours in 2010 to 2020). Compute a trailing
  81-day mean from the daily column with `min_periods=60` instead.
- SymH is not in OMNI2 hourly; it exists only in the 1-minute product. Dst is
  the hourly equivalent.

## Benchmark: IRTAM coefficients from GAMBIT

Historical IRTAM output is obtainable for arbitrary past timestamps as plain
text:

```
https://lgdc.uml.edu/rix/gambit-coeffs?time=YYYY.MM.DDThh:mm&charName={foF2|hmF2|B0|B1}
```

Each response carries the coefficients **and the list of stations assimilated at
that moment**, which is what makes the headline split in brain/objective.md possible.
At the one timestamp sampled, 2015.03.17T12:00, GAMBIT lists 60 assimilated
stations for foF2 and 46 for hmF2, and 12 of the 49 usable stations are in
neither list.

Constraints: GAMBIT asks for 15 s minimum between requests, so a year at hourly
cadence across four characteristics is about 37 h. Pick event windows and run it
in the background. The latest three days are not served.

**Basis mismatch, important.** IRTAM expands in the legacy Jones-Gallet basis,
14 temporal by 76 spatial. PyIRI uses 11 by 900. The two coefficient vectors are
not comparable term by term. Evaluate both to foF2 fields and compare in MHz.

Note also that PyIRI's `coefficients/CCIR/` and `coefficients/URSI/`
directories hold that same legacy 13 by 76 representation, which is *not* the
basis PyIRI actually evaluates. Do not mix them up.

## Station inventory, measured 2026-11-10

| | |
|---|---|
| Station codes on the NOAA mirror | 163 |
| With verified coordinates | 92 |
| Unplaced but holding 2010-2020 data | 45 |
| With all 11 cycle years | 38 |
| Usable (located, 9 or more cycle years) | 49 |
| Worst void from the nearest usable station | 5,076 km, near 36S 120W |

That 5,076 km is seven times the ~700 km the full basis can resolve.

The 45 unplaced stations matter. Neither GIRO's live station list nor
pynasonde's bundled table covers those codes: GIRO was reachable on 2026-11-02
and the run gave the same counts as runs without it. Several look like
re-issued codes for stations already located (BD840 beside BC840 for Boulder;
TO536 beside TO535), but guessing would place a station wrongly. Their
coordinates must come from another source.

Station codes can end in an underscore (NI63_, Norfolk Island). Until
2026-11-10 the parsers dropped such codes, which left NI63_ out of the
inventory and out of GAMBIT's assimilated list.

## Data hygiene: eight traps, all measured

1. **Missing values are not NaN.** Daily files write `0.000`, SAO files
   `9999.000`. `foF1` is absent from most night-time records (249 of 288 in a
   sample station-day), so a naive load teaches the model that foF1 collapses to
   zero every night. The fetchers mask both sentinels.
2. **Records are duplicated.** A day with 288 soundings parses to 301 rows
   before deduplication, because most records are written twice, each with its
   own repeated two-line header. Deduplicate on timestamp.
3. **Physically impossible values survive autoscaling.** BC840/2015 contains one
   `foF2 = 110 MHz` (real values top out near 15) and 123 records with
   `hmF2 < 150 km`. That is 0.2% of the station-year, but under a squared loss
   the single 110 MHz record carries the gradient of thousands of good ones.
   Filter on physical bounds and report how many records the filter removes. The
   fetchers deliberately do *not* filter, so the decision stays visible in your
   own pipeline.
4. **Coverage is wildly uneven.** BC840 returns 76,725 records for 2015; JI91J
   returns 10,085, a 7.6x spread. Day directories vanish in blocks (BC840/2015
   has 343 of 365, with days 041-060 absent). Any unweighted per-record average
   is really a measurement of a few well-instrumented mid-latitude sites, which
   is why per-station metrics are required.
5. **A rate-limited fetch drops days silently.** `get_many` treats any
   failed download as a missing day, and NOAA answers bursts with HTTP 429,
   so a throttled day is dropped like a real gap. The fetcher then skips that
   station-year as cached. Measured 2026-11-30 against NOAA's day listings:
   `data/labels` holds 102,603 of 123,995 listed days. 117 of 479
   station-years at 40 stations are short by 5% or more, 21,309 days in all,
   5,434 of them in the test years 2014 and 2019 and 2,835 in 2017. 20 of 20
   sampled missing days have non-empty files on NOAA. Some years are almost
   empty: PSJ5J 2013 has 2 of 355 days, RL052 2014 has 34 of 359. Every record
   from E001 to E014 used these labels as they stand. To check a label folder,
   compare each file's day count with the day directories NOAA lists; a
   refetch at `--parallel 2` filled the high-latitude files
   (`data/labels_highlat`) to their listings in one round, except 4
   station-years whose listed days hold no file.

   The fixed fetcher (2026-11-30) filled `data/labels_full` to 98.5% of the
   listed days. A listed day can still hold no data: its file may have only
   header lines (183 of 186 sampled missing days), or repeat another day's
   records (MZ152 2012). Neither is throttling.

6. **Daily files barely exist before 2010.** NOAA lists 532 station-years
   for 2000 to 2009, but only 31 have `daily/` files; the rest hold only
   one SAO file per sounding under `individual/`. A year folder is not a
   year of daily labels. Found 2026-12-01 after the full fetch; it is why
   D18 cut the final dataset to 2010 to 2024.

7. **Some new stations autoscale nonsense.** At SAO-placed stations of the
   former Soviet network, whole years carry daytime foF2 near 1 MHz:
   AS237 2014 has 61% of daytime (10 to 14 LT) foF2 below 2 MHz, KB548 and
   TK356 2014 about 20 to 30%. The E001 bounds (1 to 20 MHz) let these
   through. Screened 2026-12-01 over 827 station-years: 6 above 5%.

8. **The NOAA mirror stops in late 2024.** No station has a 2025 or 2026
   year folder; most 2024 files end in August or November 2024 (checked
   2026-12-01). Newer data are only at GIRO itself (below).

## GIRO direct: `fastchar/getbest` (probed 2026-12-01, not yet used)

GIRO's old `DIDBGetValues` still returns 404, but the DIDBase web form
(`POST https://giro.uml.edu/didbase/scaled.php`) redirects to a working
service:

```
https://lgdc.uml.edu/fastchar/getbest?ursiCode=JR055&charName=foF2,hmF2&DMUF=3000&fromDate=2025%2F03%2F01+00%3A00%3A00&toDate=2025%2F03%2F02+00%3A00%3A00
```

- Plain text, one row per sounding (5, 7.5, 10 or 15 min): time (UT, ISO
  with Z), CS (ARTIST confidence 0 to 100, 999 manual, -1 unknown), foF2,
  a QD flag, hmF2, a QD flag; missing is `---`. Multi-day ranges work
  (10 days of JR055 is 2,870 rows, 141 KB, 1.4 s).
- "Best" values: a manual scaling where one exists, else the autoscaled
  one. Whether this equals the NOAA files' values is untested; compare
  before mixing sources.
- The IPS-5A stations (CB53N, DW41K, HO54K, NI63_, PE43K, ND61R, BR52P,
  CS31K) report CS -1, a different autoscaler, and miss more hmF2.
- Guest access fails under load with HTTP 200 and `# STATUS: ERROR
  (Database connection error ...)` in the header; after about 90 queries
  at 2.5 s spacing every query failed, still failing after 2 min. Parse the
  status line. A free account: Ivan_Galkin@uml.edu. Later the same day
  (23:38 MST) it failed from the first query of a session, so the
  overload is not only our own request rate.
- `https://lgdc.uml.edu/common/DIDBYearListForStation?ursiCode=XXX` lists
  a station's years cheaply and never throttled over 103 calls.
- Coverage of the 103 v4 stations in two 2-day windows (Jun 2025, Sep
  2026): data in both for AL945 AS00Q AT138 CAJ2M CB53N DB049 DW41K EA036
  EA653 EB040 EG931 EI764 FF051 GA762 GM037 GR13L HE13N HO54K IF843 JI91J
  JR055 LL721 LM42B MHJ45 ND61R NI135 NI63_ PA836 PE43K PQ052 (30); 2025
  only BR52P CS31K IC437 JJ433 BLJ03; 2026 only BVJ03 GU513 RO041 MZ152
  (no hmF2). Unverified (errors): SAA0K TR169 TV51R VT139, and AU930 LV12P
  FZA0M were empty. Not in GIRO for 2025-26: BC840, RL052, TR170, WP937
  (stop at 2024); LM42J, TO536, WK546, YG431, OK426 (no DIDBase code).
- License CC-BY-NC-SA 4.0, GIRO Rules of the Road, acknowledge each
  station's provider.
- NICT Japan has TO536, WK546, YG431 and OK426 for 2025 and 2026 at
  `https://wdc.nict.go.jp/Ionosphere/archive/observation-history/factor-auto-{CODE}-{YYYY}.sjis.txt`
  (15 min, autoscaled, JST, foF2 in 0.01 MHz, no hmF2).
- `pynasonde` has no scaled-value downloader (its DIDBase module needs SQL
  credentials and returns raw ionograms).

## Two non-scientific traps

`pynasonde` 1.3.0 under-declares its dependencies. The full set needed before
`import` succeeds is in `requirements.txt`, commented out.

The GIRO and NOAA hosts are not trusted by Python's bundled certifi on at least
one team machine, apparently because of a TLS-intercepting middlebox whose root
lives only in the OS trust store. `sources.py` therefore shells out to `curl`,
which uses the OS store on both macOS and Linux and gives `--parallel` for free.
If you would rather use `requests`, point `SSL_CERT_FILE` at your OS trust
store.

## Independent validation

Needs a genuinely different instrument from the training labels:

- Jason-2/3 altimeter TEC via `PyVALION.download_Jason_TEC`
- Madrigal world-wide GNSS receiver network TEC, instrument code 8000

The ionosonde `TEC` column is **not** independent. It is computed from the
station's own fitted profile, so it inherits every assumption in the B0/B1 fit.

Madrigal's *ionosonde* holdings are not a backup for labels: only 7 stations,
all high latitude.
