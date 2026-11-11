#!/bin/sh
# Fetch ionosonde labels for every usable station, one station at a time.
# NOAA answers bursts with HTTP 429, so each station retries with a growing
# pause. Finished station-years are skipped, so this is safe to stop and rerun.
#
#   sh scripts/fetch_labels.sh 2010-2020 [log_dir]
set -u
YEARS=${1:-2010-2020}
LOG=${2:-${TMPDIR:-/tmp}/fetch_labels}
mkdir -p "$LOG"
STATIONS=$(python3 -c "
import json
inv = json.load(open('data/stations.json'))
print(' '.join(sorted(s['ursi'] for s in inv
                      if s.get('lat') is not None and s.get('cycle', 0) >= 9)))")
for s in $STATIONS; do
    for try in 1 2 3 4 5; do
        if PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years "$YEARS" \
               --stations "$s" --parallel 4 --out data/labels > "$LOG/$s.log" 2>&1; then
            grep -vE "INFO|GIRO|cached" "$LOG/$s.log" | sed 's# -> .*##' | tr '\n' ';'
            echo "$s done"
            break
        fi
        echo "$s try $try failed: $(grep -o 'error: [0-9]*' "$LOG/$s.log" | tail -1)"
        sleep $((90 * try))
    done
    sleep 5
done
