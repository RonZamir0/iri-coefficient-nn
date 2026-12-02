#!/bin/sh
# Fetch D17's complete label set, 2000 to 2024, one station at a time over
# that station's own listed years, into data/labels_full. Uses the fetch
# layer fixed on 2026-11-30, which retries throttled downloads instead of
# dropping them. Positions come from data/positions_full.json (inventory
# and SAO headers). Finished station-years are skipped, so it is safe to
# stop and rerun; check the result with scripts/check_label_days.py.
#
#   sh scripts/fetch_labels_full.sh [log_dir]
set -u
LOG=${1:-${TMPDIR:-/tmp}/fetch_labels_full}
mkdir -p "$LOG"
python3 -c "
import json
for c, v in sorted(json.load(open('data/positions_full.json')).items()):
    print(c, min(v['years']), max(v['years']))" | while read s y0 y1; do
    for try in 1 2 3; do
        if PYTHONPATH=src python3 -m iricoeff.fetch_ionosonde --years "$y0-$y1" \
               --stations "$s" --parallel 4 --coords data/positions_full.json \
               --out data/labels_full > "$LOG/$s.log" 2>&1; then
            echo "$s $y0-$y1 done: $(grep -c records "$LOG/$s.log") station-years"
            break
        fi
        echo "$s try $try failed: $(tail -1 "$LOG/$s.log" | cut -c1-120)"
        sleep $((300 * try))
    done
    sleep 5
done
echo "all stations done"
