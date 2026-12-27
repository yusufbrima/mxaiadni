#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
d=results/revision/explainability
while [[ $(find "$d/spatial" -name '*.npz' |wc -l) -lt 192 ]]; do
    if grep -q 'Traceback' "$d/spatial.log"; then exit 1; fi
    sleep 5
done
bash scripts/run_explain.sh summary
