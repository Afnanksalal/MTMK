#!/usr/bin/env bash
# Copy an exported MTMK on-device deploy bundle into Android assets.
#
# Usage:
#   ./mobile/android/scripts/copy_assets.sh                      # defaults to artifacts/deploy/f0_s0
#   ./mobile/android/scripts/copy_assets.sh --fold 0 --seed 0
#   ./mobile/android/scripts/copy_assets.sh --bundle /path/to/f0_s0 [--include-onnx]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANDROID_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ANDROID_DIR}/../.." && pwd)"

FOLD="0"
SEED="0"
BUNDLE_DIR=""
INCLUDE_ONNX="false"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fold)
            FOLD="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --bundle)
            BUNDLE_DIR="$2"
            shift 2
            ;;
        --include-onnx)
            INCLUDE_ONNX="true"
            shift
            ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${BUNDLE_DIR}" ]]; then
    BUNDLE_DIR="${REPO_ROOT}/artifacts/deploy/f${FOLD}_s${SEED}"
fi

DEST_DIR="${ANDROID_DIR}/app/src/main/assets/deploy"

if [[ ! -d "${BUNDLE_DIR}" || ! -f "${BUNDLE_DIR}/manifest.json" ]]; then
    echo "ERROR: MTMK deploy bundle not found at: ${BUNDLE_DIR}" >&2
    echo "Export it first from the repository root:" >&2
    echo "  .venv/bin/mtmk moe-train --fold ${FOLD} --seed ${SEED}" >&2
    echo "  .venv/bin/mtmk deploy-export --fold ${FOLD} --seed ${SEED}" >&2
    exit 1
fi

echo "Syncing MTMK deploy bundle:"
echo "  Source: ${BUNDLE_DIR}"
echo "  Target: ${DEST_DIR}"

rm -rf "${DEST_DIR}"
mkdir -p "${DEST_DIR}"

if command -v rsync >/dev/null 2>&1; then
    RSYNC_ARGS=(-a --delete)
    if [[ "${INCLUDE_ONNX}" != "true" ]]; then
        RSYNC_ARGS+=(--exclude='*.onnx')
    fi
    rsync "${RSYNC_ARGS[@]}" "${BUNDLE_DIR}/" "${DEST_DIR}/"
else
    cp -R "${BUNDLE_DIR}/." "${DEST_DIR}/"
    if [[ "${INCLUDE_ONNX}" != "true" ]]; then
        find "${DEST_DIR}" -type f -name '*.onnx' -delete
    fi
fi

# Sanity check required files
for required in manifest.json labels.json gates/group.tflite; do
    if [[ ! -f "${DEST_DIR}/${required}" ]]; then
        echo "ERROR: Expected bundle file missing after copy: ${DEST_DIR}/${required}" >&2
        exit 1
    fi
done

# Optional SHA-256 verification of copied files using python3 if available
if command -v python3 >/dev/null 2>&1; then
    python3 - "${DEST_DIR}" <<'PY'
import hashlib, json, sys
from pathlib import Path

dest = Path(sys.argv[1])
manifest = json.loads((dest / "manifest.json").read_text())
checked = 0
skipped_onnx = 0
for rel, expected in manifest.get("sha256", {}).items():
    p = dest / rel
    if not p.is_file():
        if rel.endswith(".onnx"):
            skipped_onnx += 1
            continue
        sys.exit(f"ERROR: Missing required bundle file: {rel}")
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"ERROR: SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    checked += 1
print(f"Verified {checked} bundle files (skipped {skipped_onnx} optional .onnx twins).")
PY
fi

echo "Done. Android assets are ready at ${DEST_DIR}"
