#!/usr/bin/env bash
# Download one large file as N byte-range segments in parallel, each resumable, then join.
# For servers that cap throughput per connection more than per host, and for archives that
# are much smaller than the files they contain (PhysioNet project zips).
#
# Usage: fetch_ranges.sh <url> <dest> [segments=8] [curl args...]
# The server must send Content-Length and Accept-Ranges: bytes. Segments live in
# <dest>.seg<i> and are kept until the join succeeds, so a rerun resumes every segment.
set -u
url="$1"; dest="$2"; nseg="${3:-8}"; shift 3 2>/dev/null || shift $#
extra=("$@")
stall="${FETCH_STALL_S:-120}"

head=$(curl -sIL --connect-timeout 60 "${extra[@]}" "$url") || { echo "fetch_ranges: HEAD failed" >&2; exit 1; }
size=$(printf '%s' "$head" | tr -d '\r' | awk -F': ' 'tolower($1)=="content-length"{v=$2} END{print v}')
ranges=$(printf '%s' "$head" | tr -d '\r' | awk -F': ' 'tolower($1)=="accept-ranges"{v=$2} END{print v}')
if [ -z "$size" ] || [ "$ranges" != bytes ]; then
  echo "fetch_ranges: server gives no size or no byte ranges" >&2
  exit 1
fi
if [ -s "$dest" ] && [ "$(stat -c%s "$dest")" = "$size" ]; then exit 0; fi
mkdir -p "$(dirname "$dest")"
exec 9>"$dest.lock"
flock -n 9 || { echo "fetch_ranges: $dest is being fetched by another process" >&2; exit 75; }

seg_len=$(( (size + nseg - 1) / nseg ))
fetch_seg() {
  local i="$1" start end want have tries=0
  start=$(( i * seg_len )); end=$(( start + seg_len - 1 )); [ "$end" -ge "$size" ] && end=$(( size - 1 ))
  want=$(( end - start + 1 ))
  local part="$dest.seg$i"
  touch "$part"
  while :; do
    # A chunk left by a killed run is kept if its saved response headers say 206.
    if [ -s "$part.chunk" ] && grep -q '^HTTP/[0-9.]* 206' "$part.hdr" 2>/dev/null; then
      cat "$part.chunk" >> "$part"
    fi
    rm -f "$part.chunk" "$part.hdr"
    have=$(stat -c%s "$part")
    [ "$have" -eq "$want" ] && return 0
    if [ "$have" -gt "$want" ]; then echo "fetch_ranges: segment $i too long, restarting it" >&2; : > "$part"; continue; fi
    # Only a 206 answer is appended: a server that ignores the range would send the whole file.
    code=$(curl -fsSL --connect-timeout 60 --speed-limit 1024 --speed-time "$stall" "${extra[@]}" \
      -r "$(( start + have ))-$end" -D "$part.hdr" -w '%{http_code}' -o "$part.chunk" "$url")
    if [ "$code" = 206 ] && [ -s "$part.chunk" ]; then
      cat "$part.chunk" >> "$part"
    elif [ -s "$part.chunk" ]; then
      echo "fetch_ranges: segment $i got HTTP $code instead of 206, discarding it" >&2
    fi
    rm -f "$part.chunk" "$part.hdr"
    tries=$(( tries + 1 ))
    [ "$tries" -gt 200 ] && { echo "fetch_ranges: segment $i gave up" >&2; return 1; }
    sleep 5
  done
}

pids=()
for ((i = 0; i < nseg; i++)); do fetch_seg "$i" & pids+=($!); done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ "$rc" -ne 0 ] && exit 1

tmp="$dest.joining"
: > "$tmp"
for ((i = 0; i < nseg; i++)); do cat "$dest.seg$i" >> "$tmp"; done
if [ "$(stat -c%s "$tmp")" != "$size" ]; then echo "fetch_ranges: joined size mismatch" >&2; rm -f "$tmp"; exit 1; fi
mv -f "$tmp" "$dest"
for ((i = 0; i < nseg; i++)); do rm -f "$dest.seg$i"; done
rm -f "$dest.lock"
