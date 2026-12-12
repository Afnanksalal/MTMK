#!/usr/bin/env bash
# Hardened downloader for the MTMK open, no-DUA core dataset set.
#
# Guarantees:
#   * every artifact is fetched to <name>.part and only renamed on success
#   * PhysioNet archives are verified file-by-file against the published
#     SHA256SUMS.txt (sleep-edfx, ptb-xl, mitdb, bidmc)
#   * archives are integrity-tested (unzip -t) and unpacked into a temp
#     directory that is only renamed into place after it passes
#   * a dataset is skipped only when its .verified marker exists, never
#     merely because its folder is non-empty
#   * data/STATUS.txt holds exactly one status line per dataset with size
#     and checksum result
#
# Usage: ./download_core.sh [dataset ...]
#   dataset names: nhanes nhanes-labs mitdb bidmc cinc2017 sleepaccel wesad ppg-dalia
#                  sleep-edfx ptb-xl capture24 wearable-stress hmc ucddb slpdb ecg-arrhythmia georgia
#   no arguments = download the whole core set in waves
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data"
PART="$DATA/.partial"
STATDIR="$DATA/.status"
LOG="$ROOT/download.log"
STATUS="$DATA/STATUS.txt"
mkdir -p "$DATA" "$PART" "$STATDIR"

ONLY=("$@")

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG"; }
fail() { local name="$1"; shift; log "FAIL $name: $*"; : > "$STATDIR/$name.fail"; }
ok()   { rm -f "$STATDIR/$1.fail"; }

size_of() { du -sh "$1" 2>/dev/null | awk '{print $1}'; }

# One status line per dataset, stored in its own file so parallel downloads
# cannot interleave. Collated into data/STATUS.txt at the end.
record() {
  local name="$1"; shift
  printf '%s %s\n' "$name" "$*" > "$STATDIR/$name"
  log "STATUS $name $*"
}

is_verified() { [ -f "$DATA/$1/.verified" ]; }

run_one() {
  local name="$1"
  if is_verified "$name"; then
    log "skip $name (verified marker present)"
    return 0
  fi
  "download_${name//-/_}"
  return $?
}

# Download url -> dest, resuming into dest.part.  Two attempts: the second
# starts from scratch so a corrupt resume cannot wedge the run.
fetch() {
  local url="$1" dest="$2" part="$2.part" attempt
  mkdir -p "$(dirname "$dest")"
  for attempt in 1 2; do
    if curl -fsSL --retry 3 --retry-delay 5 --connect-timeout 30 \
            -C - -o "$part" "$url" >>"$LOG" 2>&1; then
      mv -f "$part" "$dest"
      return 0
    fi
    rm -f "$part"
    [ "$attempt" -eq 1 ] && log "resume failed, retrying fresh: $url"
  done
  return 1
}

# If a temp dir contains exactly one directory and nothing else, lift that
# directory's contents up so every dataset has a predictable root.
flatten() {
  local d="$1" entries sub
  shopt -s dotglob nullglob
  entries=("$d"/*)
  shopt -u dotglob nullglob
  if [ ${#entries[@]} -eq 1 ] && [ -d "${entries[0]}" ]; then
    sub="${entries[0]}"
    shopt -s dotglob nullglob
    mv "$sub"/* "$d"/ 2>/dev/null || true
    shopt -u dotglob nullglob
    rmdir "$sub" 2>/dev/null || true
  fi
}

# Generic archive installer.  Verifies zip integrity, unpacks to temp,
# renames temp into place, then records the local archive SHA-256.  Unless the
# archive bundles a SHA256SUMS.txt there is no publisher checksum, so the
# result is explicitly UNVERIFIED rather than silently treated as good.
install_zip() {
  local name="$1" url="$2"
  local zip="$PART/$name.zip" tmp="$PART/$name.tmp"
  log "start $name (zip, no published checksum)"
  rm -rf "$tmp"
  if ! fetch "$url" "$zip"; then fail "$name" "download"; return 1; fi
  if ! unzip -tq "$zip" >>"$LOG" 2>&1; then fail "$name" "zip integrity"; rm -f "$zip"; return 1; fi
  mkdir -p "$tmp"
  if ! unzip -q "$zip" -d "$tmp" >>"$LOG" 2>&1; then
    fail "$name" "unzip"; rm -rf "$tmp" "$zip"; return 1
  fi
  flatten "$tmp"
  local sha files checksum
  sha=$(sha256sum "$zip" | awk '{print $1}')
  files=$(find "$tmp" -type f | wc -l)
  # Some archives (sleepaccel) ship their own SHA256SUMS.txt; use it if present.
  if [ -f "$tmp/SHA256SUMS.txt" ]; then
    if ! ( cd "$tmp" && sha256sum -c --quiet SHA256SUMS.txt ) >>"$LOG" 2>&1; then
      fail "$name" "checksum mismatch against bundled SHA256SUMS.txt"; return 1
    fi
    local ns; ns=$(grep -c . "$tmp/SHA256SUMS.txt")
    checksum="PASS($ns/$ns files, bundled SHA256SUMS.txt)"
  else
    checksum="UNVERIFIED(no published sum)"
  fi
  rm -rf "$DATA/$name"
  mv "$tmp" "$DATA/$name"
  rm -f "$zip"
  touch "$DATA/$name/.verified"
  ok "$name"
  record "$name" "files=$files size=$(size_of "$DATA/$name") checksum=$checksum archive_sha256=$sha"
}

# PhysioNet archive installer.  Same temp/rename discipline, plus a full
# sha256sum -c against the publisher's SHA256SUMS.txt when one exists.
# A checksum mismatch leaves the temp tree on disk for inspection and never
# renames it into data/.
install_physionet() {
  local name="$1" url="$2" has_sums="$3"
  local zip="$PART/$name.zip" tmp="$PART/$name.tmp"
  log "start $name (PhysioNet zip)"
  rm -rf "$tmp"
  if ! fetch "$url" "$zip"; then fail "$name" "download"; return 1; fi
  if ! unzip -tq "$zip" >>"$LOG" 2>&1; then fail "$name" "zip integrity"; rm -f "$zip"; return 1; fi
  mkdir -p "$tmp"
  if ! unzip -q "$zip" -d "$tmp" >>"$LOG" 2>&1; then
    fail "$name" "unzip"; rm -rf "$tmp" "$zip"; return 1
  fi
  flatten "$tmp"

  local files checksum
  files=$(find "$tmp" -type f | wc -l)
  if [ "$has_sums" = yes ]; then
    if [ ! -f "$tmp/SHA256SUMS.txt" ]; then
      fail "$name" "published SHA256SUMS.txt missing from archive"
      return 1
    fi
    if ! ( cd "$tmp" && sha256sum -c --quiet SHA256SUMS.txt ) \
            > "$tmp/.sha256check" 2>&1; then
      local nbad
      nbad=$(grep -c ': FAILED' "$tmp/.sha256check" 2>/dev/null || echo '?')
      cp "$tmp/.sha256check" "$DATA/$name.sha256-failed.log" 2>/dev/null || true
      fail "$name" "checksum mismatch ($nbad files); see data/$name.sha256-failed.log"
      return 1
    fi
    rm -f "$tmp/.sha256check"
    local ns
    ns=$(grep -c . "$tmp/SHA256SUMS.txt")
    checksum="PASS($ns/$ns files)"
  else
    checksum="UNVERIFIED(no published sum)"
  fi

  rm -rf "$DATA/$name"
  mv "$tmp" "$DATA/$name"
  rm -f "$zip"
  touch "$DATA/$name/.verified"
  ok "$name"
  record "$name" "files=$files size=$(size_of "$DATA/$name") checksum=$checksum"
}

download_nhanes() {
  local base="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
  local files=(2011/DataFiles/PAXHR_G.XPT 2011/DataFiles/PAXHD_G.XPT 2011/DataFiles/DEMO_G.XPT \
               2013/DataFiles/PAXHR_H.XPT 2013/DataFiles/PAXHD_H.XPT 2013/DataFiles/DEMO_H.XPT)
  local f out rc=0
  mkdir -p "$DATA/nhanes"
  log "start nhanes"
  for f in "${files[@]}"; do
    out="$DATA/nhanes/$(basename "$f")"
    if [ -s "$out" ]; then
      log "have nhanes $(basename "$f")"
    elif ! fetch "$base/$f" "$out"; then
      fail nhanes "download $(basename "$f")"; rc=1; continue
    fi
    if ! head -c 80 "$out" | grep -q 'HEADER RECORD'; then
      fail nhanes "bad XPT header $(basename "$f")"; rc=1
    fi
  done
  [ "$rc" -ne 0 ] && return 1
  ( cd "$DATA/nhanes" && sha256sum ./*.XPT > SHA256LOCAL.txt )
  local files_n
  files_n=$(find "$DATA/nhanes" -maxdepth 1 -name '*.XPT' | wc -l)
  touch "$DATA/nhanes/.verified"
  ok nhanes
  record nhanes "files=$files_n size=$(size_of "$DATA/nhanes") checksum=UNVERIFIED(no published sum; local SHA256LOCAL.txt)"
}

# NHANES lab/exam files that supply the E3 outcome label: glycohemoglobin
# (GHB, HbA1c), fasting glucose (GLU), body measures (BMX), blood pressure (BPX).
download_nhanes_labs() {
  local base="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
  local out f n rc=0
  mkdir -p "$DATA/nhanes-labs"
  log "start nhanes-labs"
  for n in GHB BMX BPX GLU; do
    for c in G H; do
      [ "$c" = G ] && f="2011/DataFiles/${n}_G.XPT" || f="2013/DataFiles/${n}_H.XPT"
      out="$DATA/nhanes-labs/$(basename "$f")"
      if [ -s "$out" ]; then log "have nhanes-labs $(basename "$f")"
      elif ! fetch "$base/$f" "$out"; then fail nhanes-labs "download $(basename "$f")"; rc=1; continue
      fi
      head -c 80 "$out" | grep -q 'HEADER RECORD' || { fail nhanes-labs "bad XPT header $(basename "$f")"; rc=1; }
    done
  done
  [ "$rc" -ne 0 ] && return 1
  ( cd "$DATA/nhanes-labs" && sha256sum ./*.XPT > SHA256LOCAL.txt )
  touch "$DATA/nhanes-labs/.verified"
  ok nhanes-labs
  record nhanes-labs "files=$(find "$DATA/nhanes-labs" -maxdepth 1 -name '*.XPT' | wc -l) size=$(size_of "$DATA/nhanes-labs") checksum=UNVERIFIED(no published sum; local SHA256LOCAL.txt)"
}

download_mitdb()     { install_physionet mitdb     "https://physionet.org/content/mitdb/get-zip/1.0.0/" yes; }
download_bidmc()     { install_physionet bidmc     "https://physionet.org/content/bidmc/get-zip/1.0.0/" yes; }
download_sleep_edfx(){ install_physionet sleep-edfx "https://physionet.org/content/sleep-edfx/get-zip/1.0.0/" yes; }
download_ptb_xl()    { install_physionet ptb-xl    "https://physionet.org/content/ptb-xl/get-zip/1.0.3/" yes; }
# PhysioNet subset served file by file (no archive): take the file list for one
# sub-folder from the publisher's SHA256SUMS.txt, fetch in parallel into a temp tree,
# verify every checksum, then rename into place.
install_physionet_files() {
  local name="$1" base="$2" prefix="$3" jobs="${4:-16}"
  local tmp="$PART/$name.tmp" sums="$PART/$name.sums"
  log "start $name (PhysioNet files under $prefix)"
  mkdir -p "$tmp"
  if ! fetch "$base/SHA256SUMS.txt" "$sums.all"; then fail "$name" "SHA256SUMS download"; return 1; fi
  grep " $prefix" "$sums.all" | sed "s# $prefix# #" > "$tmp/SHA256SUMS.txt"
  local n; n=$(grep -c . "$tmp/SHA256SUMS.txt")
  if [ "$n" -eq 0 ]; then fail "$name" "no files under $prefix"; return 1; fi
  ( cd "$tmp" && awk '{print $2}' SHA256SUMS.txt | while read -r f; do
      [ -s "$f" ] || printf '%s\n' "$f"; done ) > "$PART/$name.todo"
  ( cd "$tmp" && xargs -a "$PART/$name.todo" -P "$jobs" -I{} sh -c \
      'mkdir -p "$(dirname "{}")" && curl -fsSL --retry 5 --retry-delay 5 -o "{}.part" "'"$base/$prefix"'{}" && mv "{}.part" "{}"' ) >>"$LOG" 2>&1
  if ! ( cd "$tmp" && sha256sum -c --quiet SHA256SUMS.txt ) >>"$LOG" 2>&1; then
    fail "$name" "checksum mismatch or missing files; rerun to resume"; return 1
  fi
  rm -rf "$DATA/$name"; mv "$tmp" "$DATA/$name"; rm -f "$sums.all" "$PART/$name.todo"
  touch "$DATA/$name/.verified"; ok "$name"
  record "$name" "files=$(find "$DATA/$name" -type f | wc -l) size=$(size_of "$DATA/$name") checksum=PASS($n/$n files)"
}

download_ucddb()     { install_physionet ucddb "https://physionet.org/content/ucddb/get-zip/1.0.0/" yes; }
download_slpdb()     { install_physionet slpdb "https://physionet.org/content/slpdb/get-zip/1.0.0/" yes; }
download_georgia()   { install_physionet_files georgia "https://physionet.org/files/challenge-2021/1.0.3" "training/georgia/" 16; }
download_ecg_arrhythmia() { install_physionet ecg-arrhythmia "https://physionet.org/content/ecg-arrhythmia/get-zip/1.0.0/" yes; }
download_hmc()       { install_physionet hmc "https://physionet.org/content/hmc-sleep-staging/get-zip/1.1/" yes; }
download_wearable_stress() { install_physionet wearable-stress "https://physionet.org/content/wearable-device-dataset/get-zip/1.0.1/" yes; }
download_cinc2017()  { install_physionet cinc2017  "https://physionet.org/content/challenge-2017/get-zip/1.0.0/" no; }

download_wesad()     { install_zip wesad      "https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download"; }
download_ppg_dalia() { install_zip ppg-dalia  "https://uni-siegen.sciebo.de/s/pfHzlTepXkiJ4jP/download"; }
download_sleepaccel(){ install_zip sleepaccel "https://sleepdata.org/datasets/sleepaccel/files/motion-and-heart-rate-from-a-wrist-worn-wearable-and-labeled-sleep-from-polysomnography-1.0.0.zip"; }
download_capture24() { install_zip capture24  "https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001/files/rpr76f381b"; }

collate() {
  : > "$STATUS"
  local f
  for f in $(ls "$STATDIR"/* 2>/dev/null | grep -v '\.fail$'); do
    [ -f "$f" ] && cat "$f" >> "$STATUS"
  done
  log "=== status ==="
  while IFS= read -r line; do log "STATUS $line"; done < "$STATUS"
}

log "=== core download run start ==="
avail_gb=$(df -Pk "$DATA" | awk 'NR==2{printf "%d", $4/1024/1024}')
if [ "$avail_gb" -lt 30 ]; then
  log "ABORT: only ${avail_gb}G free, need >=30G"
  exit 1
fi
log "free disk: ${avail_gb}G"

if [ ${#ONLY[@]} -eq 0 ]; then
  # Two lanes. bidmc is served directly by physionet.org at ~70 KB/s (no S3
  # mirror), so it gets its own lane instead of blocking everything else.
  ( run_one bidmc ) &
  (
    run_one nhanes; run_one nhanes-labs; run_one mitdb; run_one cinc2017
    run_one sleepaccel; run_one wesad; run_one ppg-dalia
    run_one sleep-edfx; run_one ptb-xl; run_one capture24
    run_one wearable-stress; run_one hmc
    run_one ucddb; run_one slpdb
    run_one ecg-arrhythmia; run_one georgia
  ) &
  wait
  log "all lanes complete"
else
  for name in "${ONLY[@]}"; do
    run_one "$name"
  done
fi

collate
if ls "$STATDIR"/*.fail >/dev/null 2>&1; then
  log "=== core download run FAILED ==="
  exit 1
fi
rmdir "$PART" 2>/dev/null || true
log "=== core download run finished OK ==="
