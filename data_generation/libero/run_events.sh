#!/bin/bash
# Compute events_stats for the downloaded LIBERO files without an events JSON, shard SHARD of NSHARDS
# (files sorted by name, index % NSHARDS == SHARD). Usage: run_events.sh SHARD NSHARDS
cd "$(dirname "$0")" || exit 1
SHARD=${1:-0}; N=${2:-1}
todo=(); i=0
for f in $(ls ~/sim_video/data/libero/hdf5/libero_*/*.hdf5 ~/sim_video/data/libero_inspect/libero_90/*.hdf5 | sort); do
  rel=$(basename $(dirname $f))__$(basename $f .hdf5).json
  if [ ! -f ~/sim_video/data/libero/events/$rel ] && [ $((i % N)) -eq $SHARD ]; then todo+=("$f"); fi
  i=$((i+1))
done
echo "shard $SHARD/$N todo ${#todo[@]}"
[ ${#todo[@]} -gt 0 ] && nice -n 10 ~/sim_video/.venv/bin/python events_stats.py "${todo[@]}"
