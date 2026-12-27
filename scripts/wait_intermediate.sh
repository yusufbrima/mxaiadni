#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
out=results/revision/intermediate
echo "Waiting for 48 locked development models and 9 evaluation feature caches"
while ! test -s "$out/lock.json" || ! test -s "$out/features.ok"; do
    if grep -q Traceback "$out/train.log" "$out/features.log"; then exit 1; fi
    sleep 4
done
bash scripts/run_intermediate.sh eval
