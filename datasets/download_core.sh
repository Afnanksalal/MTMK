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
#                  dreamt psgwatch noise-holter cinc2011 bidsleep lifesnaps stress-predict
#                  nurse-stress (needs Dryad access; see datasets/AUDIT.md)
#   Wearanize+ is fetched and reduced by datasets/wearanize_extract.py instead.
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
      'mkdir -p "$(dirname "{}")" && curl -fsSL --retry 8 --retry-delay 10 -C - -o "{}.part" "'"$base/$prefix"'{}" && mv "{}.part" "{}"' ) >>"$LOG" 2>&1
  if ! ( cd "$tmp" && sha256sum -c --quiet SHA256SUMS.txt ) >>"$LOG" 2>&1; then
    fail "$name" "checksum mismatch or missing files; rerun to resume"; return 1
  fi
  rm -rf "$DATA/$name"; mv "$tmp" "$DATA/$name"; rm -f "$sums.all" "$PART/$name.todo"
  touch "$DATA/$name/.verified"; ok "$name"
  record "$name" "files=$(find "$DATA/$name" -type f | wc -l) size=$(size_of "$DATA/$name") checksum=PASS($n/$n files)"
}

# Generic checksummed file-list installer.  $3 is a tab-separated list of
# "<hash>\t<relpath>[\t<url_path>]" lines (sha256 or md5, set by $5); every file is fetched from "$base/<url_path>"
# in parallel into a temp tree, verified, then renamed into place.  Extra curl
# arguments (auth, user agent) come from the CURL_EXTRA array so credentials
# stay in ~/.netrc and never appear on a command line or in the log.
# Optional URL mapping: if a line has a third field it is used as the URL path
# (Dataverse file ids); otherwise relpath is URL-encoded ('+' -> %2B).
install_sumlist() {
  local name="$1" base="$2" list="$3" jobs="${4:-8}" algo="${5:-sha256}"
  local tmp="$PART/$name.tmp" n
  log "start $name (checksummed file list, $algo)"
  mkdir -p "$tmp"
  awk -F'\t' '{print $1"  "$2}' "$list" > "$tmp/CHECKSUMS.$algo"
  n=$(grep -c . "$tmp/CHECKSUMS.$algo")
  if [ "$n" -eq 0 ]; then fail "$name" "empty file list"; return 1; fi
  # Resume: only fetch files that are missing or fail their checksum.
  ( cd "$tmp" && "${algo}sum" -c "CHECKSUMS.$algo" 2>/dev/null | grep -v ': OK$' | sed 's/: FAILED.*$//; s/: No such.*$//' ) > "$PART/$name.bad" || true
  awk -F'\t' 'NR==FNR{bad[$0]=1;next} ($2 in bad){u=($3!="")?$3:$2; gsub(/\+/,"%2B",u); gsub(/ /,"%20",u); print $2"\t"u}' \
      "$PART/$name.bad" "$list" > "$PART/$name.todo"
  log "$name: $(grep -c . "$PART/$name.todo") of $n files to fetch"
  local extra=""
  [ ${#CURL_EXTRA[@]} -gt 0 ] && extra=$(printf '%q ' "${CURL_EXTRA[@]}")
  ( cd "$tmp" && tr '\n' '\0' < "$PART/$name.todo" | xargs -0 -P "$jobs" -I{} bash -c '
      rel="${1%%	*}"; url="${1#*	}"
      mkdir -p "$(dirname "$rel")"
      curl -fsSL --retry 8 --retry-delay 10 --connect-timeout 60 '"$extra"' -C - -o "$rel.part" "'"$base"'/$url" \
        || { rm -f "$rel.part"; curl -fsSL --retry 8 --retry-delay 10 '"$extra"' -o "$rel.part" "'"$base"'/$url"; } \
        && mv -f "$rel.part" "$rel"' _ {} ) >>"$LOG" 2>&1
  if ! ( cd "$tmp" && "${algo}sum" -c --quiet "CHECKSUMS.$algo" ) >>"$LOG" 2>&1; then
    fail "$name" "checksum mismatch or missing files; rerun to resume"; return 1
  fi
  rm -rf "$DATA/$name"; mv "$tmp" "$DATA/$name"; rm -f "$PART/$name.todo" "$PART/$name.bad"
  touch "$DATA/$name/.verified"; ok "$name"
  record "$name" "files=$n size=$(size_of "$DATA/$name") checksum=PASS($n/$n files, publisher $algo)"
}

# PhysioNet refuses connections from a host that opens too many at once (seen
# at ~40 parallel connections); PhysioNet also caps total throughput per host
# (~350 KB/s seen), so more connections do not help.
# DREAMT 2.2.0 (credentialed, PhysioNet Restricted Health Data License 1.5.0).
# Requires a signed DUA and a ~/.netrc entry for physionet.org.  PhysioNet
# rejects curl's default user agent on restricted projects, hence -A.
# Only data_64Hz (native-rate E4 + PSG stage labels, ~14 GB) is fetched;
# data_100Hz (~93 GB) repeats the E4 channels resampled to 100 Hz alongside PSG
# channels the MTMK heads do not consume.  Set DREAMT_100HZ=1 to include it.
# Never redistribute anything under data/dreamt.
download_dreamt() {
  local base="https://physionet.org/files/dreamt/2.2.0" sums="$PART/dreamt.sums"
  CURL_EXTRA=(--netrc -A "Wget/1.21 (mtmk)")
  if ! curl -fsSL "${CURL_EXTRA[@]}" -o "$sums" "$base/SHA256SUMS.txt"; then
    fail dreamt "SHA256SUMS (check DUA and ~/.netrc)"; return 1
  fi
  if [ "${DREAMT_100HZ:-0}" = 1 ]; then sed 's/ /\t/' "$sums" > "$sums.sel"
  else grep -v ' data_100Hz/' "$sums" | sed 's/ /\t/' > "$sums.sel"; fi
  install_sumlist dreamt "$base" "$sums.sel" 8 sha256
}

# PSGWatch (Univ. Warsaw Dataverse, doi:10.58132/DCQYO1): wrist actigraphy plus
# the OpenBCI sleep-stage tags and channel headers.  The 65 GB of raw PSG
# (.obci.raw) are not used by any MTMK head and are skipped unless PSGWATCH_RAW=1.
download_psgwatch() {
  local api="https://danebadawcze.uw.edu.pl/api" list="$PART/psgwatch.list"
  CURL_EXTRA=()
  if ! curl -fsSL -o "$PART/psgwatch.json" \
        "$api/datasets/:persistentId/?persistentId=doi:10.58132/DCQYO1"; then
    fail psgwatch "Dataverse metadata"; return 1
  fi
  "$ROOT/.venv/bin/python" - "$PART/psgwatch.json" "${PSGWATCH_RAW:-0}" > "$list" <<'PY'
import json, sys
files = json.load(open(sys.argv[1]))["data"]["latestVersion"]["files"]
raw = sys.argv[2] == "1"
for f in files:
    d = f["dataFile"]
    if d["filename"].endswith(".obci.raw") and not raw:
        continue
    rel = (f.get("directoryLabel", "") + "/" + d["filename"]).lstrip("/")
    print(d["md5"], rel, f"access/datafile/{d['id']}", sep="\t")
PY
  install_sumlist psgwatch "$api" "$list" 6 md5 || return 1
  ( cd "$DATA/psgwatch" && unzip -tq actigraphy.zip && unzip -qo actigraphy.zip -d actigraphy ) >>"$LOG" 2>&1 \
    || { fail psgwatch "actigraphy.zip"; rm -f "$DATA/psgwatch/.verified"; return 1; }
}

# Wearanize+ OA (Radboud Data Repository, CC BY 4.0): the PlugNPlay Parquet
# release (100 nights, E4 + Zmax + ActivPAL + PSG stages, ~35 GB) plus the
# BIDS sidecars (channels.tsv, participants.tsv, eegFloss artifact tables) from
# the EDF release, all verified against the publisher MANIFEST.txt.  The raw
# (139 GB) and duplicate EDF signal files are skipped.
download_wearanize() {
  local base="https://webdav.data.ru.nl/dcmn/DSC_wrnzpoa_t0000925a_195_v1" list="$PART/wearanize.list"
  CURL_EXTRA=()
  if ! fetch "$base/MANIFEST.txt" "$PART/wearanize.manifest"; then fail wearanize "MANIFEST"; return 1; fi
  { grep -E ' Wearanize\+_OA_PlugNPlay_Parquet_v1\.1/' "$PART/wearanize.manifest"
    grep -E ' Wearanize\+_OA_PlugNPlay_v1\.1/' "$PART/wearanize.manifest" | grep -vE '\.(edf|png)$'
    grep -E ' (README|ABOUT|LICENSE)\.txt$' "$PART/wearanize.manifest"
  } | sed 's/ /\t/' > "$list"
  install_sumlist wearanize "$base" "$list" 8 sha256
}

download_noise_holter() { install_physionet noise-holter "https://physionet.org/content/noise-holter-database/get-zip/1.0.0/" yes; }
# BIDSleep is served file by file: the get-zip endpoint streams at ~20 KB/s.
download_bidsleep()     { install_physionet_files bidsleep "https://physionet.org/files/bidsleep-dataset/1.0.1" "" 6; }
# CinC 2011: the project zip omits the signal tarballs, so set-a (labelled,
# acceptable/unacceptable) and set-b (unlabelled) are fetched and unpacked
# separately.  PhysioNet publishes no checksums for this project; local SHA-256
# of each tarball is recorded instead.
download_cinc2011() {
  install_physionet cinc2011 "https://physionet.org/content/challenge-2011/get-zip/1.0.0/" no || return 1
  rm -f "$DATA/cinc2011/.verified"
  local t
  for t in set-a set-b; do
    fetch "https://physionet.org/files/challenge-2011/1.0.0/$t.tar.gz" "$PART/cinc2011-$t.tar.gz" \
      || { fail cinc2011 "download $t"; return 1; }
    gzip -t "$PART/cinc2011-$t.tar.gz" || { fail cinc2011 "gzip integrity $t"; return 1; }
    tar -xzf "$PART/cinc2011-$t.tar.gz" -C "$DATA/cinc2011" || { fail cinc2011 "untar $t"; return 1; }
    printf '%s  %s.tar.gz\n' "$(sha256sum "$PART/cinc2011-$t.tar.gz" | awk '{print $1}')" "$t" >> "$DATA/cinc2011/SHA256LOCAL.txt"
    rm -f "$PART/cinc2011-$t.tar.gz"
  done
  touch "$DATA/cinc2011/.verified"
  record cinc2011 "files=$(find "$DATA/cinc2011" -type f | wc -l) size=$(size_of "$DATA/cinc2011") checksum=UNVERIFIED(no published sum; local SHA256LOCAL.txt)"
}

# LifeSnaps (Zenodo 7229547, CC BY 4.0): verified against Zenodo's md5.
download_lifesnaps() {
  local zip="$PART/lifesnaps.zip" tmp="$PART/lifesnaps.tmp"
  log "start lifesnaps (Zenodo, md5)"
  if ! fetch "https://zenodo.org/api/records/7229547/files/rais_anonymized.zip/content" "$zip"; then fail lifesnaps download; return 1; fi
  if [ "$(md5sum "$zip" | awk '{print $1}')" != 726afe263ab4b900a721eac19b2ca13a ]; then
    fail lifesnaps "md5 mismatch"; rm -f "$zip"; return 1; fi
  rm -rf "$tmp"; mkdir -p "$tmp"
  unzip -q "$zip" -d "$tmp" >>"$LOG" 2>&1 || { fail lifesnaps unzip; return 1; }
  flatten "$tmp"; rm -rf "$DATA/lifesnaps"; mv "$tmp" "$DATA/lifesnaps"; rm -f "$zip"
  touch "$DATA/lifesnaps/.verified"; ok lifesnaps
  record lifesnaps "files=$(find "$DATA/lifesnaps" -type f | wc -l) size=$(size_of "$DATA/lifesnaps") checksum=PASS(zenodo md5)"
}

# Nurse stress (Hosseini et al., Dryad doi:10.5061/dryad.5hqbzkh6f, CC0): each
# Dryad file is fetched by id and verified against Dryad's published digest.
download_nurse_stress() {
  local api="https://datadryad.org" list="$PART/nurse-stress.list"
  CURL_EXTRA=()
  "$ROOT/.venv/bin/python" - "$api" > "$list" <<'PY' || { fail nurse-stress "Dryad file list"; return 1; }
import json, sys, urllib.request
api = sys.argv[1]
def get(path):
    return json.load(urllib.request.urlopen(api + path, timeout=120))
ds = get("/api/v2/datasets/doi%3A10.5061%2Fdryad.5hqbzkh6f")
ver = ds["_links"]["stash:version"]["href"]
page = get(ver + "/files")
algos = set()
while True:
    for f in page["_embedded"]["stash:files"]:
        algos.add(f["digestType"])
        dl = f["_links"]["stash:download"]["href"].lstrip("/")
        print(f["digest"], f["path"], dl, sep="\t")
    nxt = page["_links"].get("next")
    if not nxt:
        break
    page = get(nxt["href"])
if algos != {"sha-256"} and algos != {"md5"}:
    sys.exit(f"unexpected digest types {algos}")
print(sorted(algos)[0], file=sys.stderr)
PY
  local algo; algo=$(awk 'NR==1{print length($1)==64?"sha256":"md5"}' "$list")
  install_sumlist nurse-stress "$api" "$list" 2 "$algo"
}

# Stress-Predict (Iqbal et al., GitHub, pinned commit for reproducibility).
download_stress_predict() {
  local sha=f49d2eae603f90c3f0140fbbbae7c0480d651023 tmp="$PART/stress-predict.tmp"
  log "start stress-predict (git $sha)"
  rm -rf "$tmp"
  git clone -q https://github.com/italha-d/Stress-Predict-Dataset.git "$tmp" >>"$LOG" 2>&1 \
    && git -C "$tmp" checkout -q "$sha" >>"$LOG" 2>&1 || { fail stress-predict "git clone"; return 1; }
  rm -rf "$tmp/.git"; rm -rf "$DATA/stress-predict"; mv "$tmp" "$DATA/stress-predict"
  touch "$DATA/stress-predict/.verified"; ok stress-predict
  record stress-predict "files=$(find "$DATA/stress-predict" -type f | wc -l) size=$(size_of "$DATA/stress-predict") checksum=PASS(git commit $sha)"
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
