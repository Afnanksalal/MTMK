#!/usr/bin/env bash
# Downloads the open, no-DUA core dataset set for the edge-missingness thesis.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data"
LOG="$ROOT/download.log"
mkdir -p "$DATA"

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

fetch_zip() {
  local name="$1" url="$2"
  if [ -d "$DATA/$name" ] && [ -n "$(ls -A "$DATA/$name" 2>/dev/null)" ]; then
    log "skip $name (exists)"; return 0
  fi
  log "start $name"
  if ! curl -fL --retry 3 --retry-delay 5 -C - -o "$DATA/$name.zip" "$url" >>"$LOG" 2>&1; then
    log "FAIL download $name"; return 1
  fi
  if ! unzip -tq "$DATA/$name.zip" >>"$LOG" 2>&1; then
    log "FAIL zip integrity $name"; return 1
  fi
  mkdir -p "$DATA/$name"
  unzip -q "$DATA/$name.zip" -d "$DATA/$name" >>"$LOG" 2>&1
  rm -f "$DATA/$name.zip"
  log "done $name"
}

physionet() {
  local name="$1" url="$2"
  mkdir -p "$DATA/$name"
  log "start $name"
  wget -c -r -N -np -nH --cut-dirs=3 -e robots=off -P "$DATA/$name" "$url" >>"$LOG" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then log "done $name"; else log "FAIL $name rc=$rc"; fi
}

nhanes() {
  mkdir -p "$DATA/nhanes"
  local base="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
  for f in 2011/DataFiles/PAXHR_G.XPT 2011/DataFiles/PAXHD_G.XPT 2011/DataFiles/DEMO_G.XPT \
           2013/DataFiles/PAXHR_H.XPT 2013/DataFiles/PAXHD_H.XPT 2013/DataFiles/DEMO_H.XPT; do
    local out="$DATA/nhanes/$(basename "$f")"
    [ -s "$out" ] && { log "skip nhanes $(basename "$f")"; continue; }
    log "start nhanes $(basename "$f")"
    curl -fL --retry 3 -C - -o "$out" "$base/$f" >>"$LOG" 2>&1 || log "FAIL nhanes $f"
  done
  log "done nhanes"
}

log "=== core download run start ==="

# Wave 1: small and fast
nhanes &
( physionet mitdb   "https://physionet.org/files/mitdb/1.0.0/"
  physionet bidmc   "https://physionet.org/files/bidmc/1.0.0/"
  physionet cinc2017 "https://physionet.org/files/challenge-2017/1.0.0/" ) &
( fetch_zip sleepaccel "https://sleepdata.org/datasets/sleepaccel/files/motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0.zip"
  fetch_zip wesad      "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"
  fetch_zip ppg-dalia  "https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP/download" ) &
wait
log "wave 1 complete"

# Wave 2: large PhysioNet trees
( physionet sleep-edfx "https://physionet.org/files/sleep-edfx/1.0.0/"
  physionet ptb-xl     "https://physionet.org/files/ptb-xl/1.0.3/" ) &
wait
log "wave 2 complete"

# Wave 3: CAPTURE-24
fetch_zip capture24 "https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001/files/rpr76f381b"

log "=== core download run finished ==="
du -sh "$DATA"/* 2>/dev/null | tee -a "$LOG"
