#!/usr/bin/env bash
# Fetch one URL into <dest> through <dest>.part, resuming after every dropped or stalled
# connection. Used by download_core.sh for checksummed file lists; the caller verifies the
# checksum afterwards, so a corrupt resume is caught there and refetched on the next run.
#
# Usage: fetch_one.sh <dest> <url> [curl args...]
# Env:   FETCH_ATTEMPTS (default 40), FETCH_STALL_S (abort a transfer slower than 1 KB/s
#        for this many seconds, default 120)
set -u
dest="$1"; url="$2"; shift 2
attempts="${FETCH_ATTEMPTS:-40}"
stall="${FETCH_STALL_S:-120}"
mkdir -p "$(dirname "$dest")"
for ((i = 1; i <= attempts; i++)); do
  code=$(curl -fsSL --connect-timeout 60 --speed-limit 1024 --speed-time "$stall" -C - "$@" \
           -w '%{http_code}' -o "$dest.part" "$url")
  rc=$?
  if [ "$rc" -eq 0 ]; then
    mv -f "$dest.part" "$dest"
    exit 0
  fi
  # 416: the part file already holds the whole object; the caller's checksum decides.
  if [ "$code" = 416 ] && [ -s "$dest.part" ]; then
    mv -f "$dest.part" "$dest"
    exit 0
  fi
  # 33/36: the server cannot resume this transfer. Start over.
  if [ "$rc" -eq 33 ] || [ "$rc" -eq 36 ]; then
    rm -f "$dest.part"
  fi
  sleep $(( i < 6 ? 5 * i : 30 ))
done
echo "fetch_one: giving up on $url after $attempts attempts" >&2
exit 1
