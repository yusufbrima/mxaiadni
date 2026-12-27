#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
umask 077
out=results/revision/modality_dropout
echo "Waiting for 384 trained heads and verified evaluation embeddings"
while ! test -s "$out/lock.json" || ! grep -q 'features verified' "$out/external.log"; do
    sleep 5
done
bash scripts/run_dropout.sh eval
