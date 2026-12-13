#!/usr/bin/env bash
# Fetch one URL into <dest> through <dest>.part, resuming after every dropped or stalled
# connection.
#
# Usage: fetch_one.sh <dest> <url> [curl args...]
# Env:   FETCH_HASH      "<algo>:<hex>" (sha256 or md5). When set, the finished file must
#                        match; on a mismatch the part file is discarded and the download
#                        starts again from zero (a corrupt resume never survives).
#        FETCH_ATTEMPTS  default 40
#        FETCH_STALL_S   abort a transfer slower than 1 KB/s for this long, default 120
#
# A per-file lock (outside the download tree, in FETCH_LOCKDIR, default
# /tmp/mtmk-fetch-locks) guarantees one writer per file. Two writers appending to
# the same part file interleave byte ranges and corrupt it; a second caller exits 75
# (EX_TEMPFAIL) instead of writing.
set -u
dest="$1"; url="$2"; shift 2
attempts="${FETCH_ATTEMPTS:-40}"
stall="${FETCH_STALL_S:-120}"
mkdir -p "$(dirname "$dest")"

lockdir="${FETCH_LOCKDIR:-/tmp/mtmk-fetch-locks}"
mkdir -p "$lockdir"
exec 9>"$lockdir/$(printf '%s' "$(pwd)/$dest" | sha1sum | cut -d' ' -f1).lock"
if ! flock -n 9; then
  echo "fetch_one: $dest is being written by another process" >&2
  exit 75
fi

matches() {
  [ -z "${FETCH_HASH:-}" ] && return 0
  local algo="${FETCH_HASH%%:*}" want="${FETCH_HASH#*:}" got
  got=$("${algo}sum" "$1" | cut -d' ' -f1)
  [ "$got" = "$want" ]
}

finish() {
  if matches "$dest.part"; then
    mv -f "$dest.part" "$dest"
    exit 0
  fi
  echo "fetch_one: checksum mismatch for $dest, refetching from zero" >&2
  rm -f "$dest.part"
}

if [ -s "$dest" ] && matches "$dest"; then
  exit 0
fi
[ -e "$dest" ] && mv -f "$dest" "$dest.part"   # unverified complete file: resume or redo

for ((i = 1; i <= attempts; i++)); do
  code=$(curl -fsSL --connect-timeout 60 --speed-limit 1024 --speed-time "$stall" -C - "$@" \
           -w '%{http_code}' -o "$dest.part" "$url")
  rc=$?
  if [ "$rc" -eq 0 ]; then
    finish
  elif [ "$code" = 416 ] && [ -s "$dest.part" ]; then
    finish   # the part file already holds the whole object; the checksum decides
  elif [ "$rc" -eq 33 ] || [ "$rc" -eq 36 ]; then
    rm -f "$dest.part"   # the server cannot resume this transfer
  fi
  sleep $(( i < 6 ? 5 * i : 30 ))
done
echo "fetch_one: giving up on $url after $attempts attempts" >&2
exit 1
