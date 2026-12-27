#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
d=results/revision/explainability
wait_for_data(){
 while [ "$(find "$d/validation/$1" -name '*.npz'|wc -l)" -lt "$2" ]; do
   if grep -q 'Traceback' "$d/precision.log" "$d/dense.log" "$d/sfcn.log"; then echo "Check job logs"; exit 1; fi
   sleep 10
 done
}
wait_for_data precision 192
bash scripts/run_explain.sh analysis pilot
bash scripts/run_explain.sh charts pilot
echo 'Pilot figures ready'
wait_for_data full 4056
bash scripts/run_explain.sh analysis full
bash scripts/run_explain.sh charts full
echo 'All aggregate figures ready'
