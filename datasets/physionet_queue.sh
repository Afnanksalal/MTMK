#!/usr/bin/env bash
# Run PhysioNet downloads one after another. physionet.org caps throughput per host
# (~330 KB/s measured), so parallel lanes only split the same bandwidth and finish later
# together. Each dataset is retried (resuming) until its checksums pass, up to 5 runs.
# Usage: physionet_queue.sh dataset [dataset ...]
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
for name in "$@"; do
  # wait for an already running lane of the same dataset
  while pgrep -f "download_core.sh $name\$" >/dev/null; do sleep 60; done
  for run in 1 2 3 4 5; do
    [ -f "data/$name/.verified" ] && break
    datasets/download_core.sh "$name" >> "logs/dl_$name.out" 2>&1 && break
    sleep 120
  done
done
