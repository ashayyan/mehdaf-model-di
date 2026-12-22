#!/bin/bash
# Render many matches. Usage: sim/batch.sh OUT MINUTES WORKERS SEED...   (finished seeds are skipped)
out=$1; minutes=$2; workers=$3; shift 3
mkdir -p "$out"
printf '%s\n' "$@" | LP_NUM_THREADS=1 xargs -P "$workers" -I{} bash -c '
  [ -f "'"$out"'/$(printf match_%04d {}).json" ] && exit 0
  nice -n 10 python "'"$(dirname "$0")"'/generate.py" --out "'"$out"'" --seed {} --minutes '"$minutes"' --work "'"$out"'/work" 2>&1 | grep -E "^match|rror:" || true'
