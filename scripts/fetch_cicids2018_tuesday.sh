#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${PROJECT_ROOT}/data/wifi/raw"
DEST_FILE="${DEST_DIR}/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
SOURCE_URL="https://cse-cic-ids2018.s3.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"

mkdir -p "${DEST_DIR}"

read -r EXPECTED_SHA256 _ < "${PROJECT_ROOT}/configs/wifi_tuesday_reference.sha256"
if [[ -f "${DEST_FILE}" ]]; then
  printf '%s  %s\n' "${EXPECTED_SHA256}" "${DEST_FILE}" | sha256sum -c -
  exit 0
fi

download="$(mktemp "${DEST_DIR}/.cicids2018-tuesday.XXXXXX")"
trap 'rm -f -- "${download}"' EXIT
if command -v wget >/dev/null 2>&1; then
  wget -O "${download}" "${SOURCE_URL}"
elif command -v curl >/dev/null 2>&1; then
  curl -fL "${SOURCE_URL}" -o "${download}"
else
  echo "Neither wget nor curl is available. Install one of them to download the dataset." >&2
  exit 1
fi

printf '%s  %s\n' "${EXPECTED_SHA256}" "${download}" | sha256sum -c -
mv -- "${download}" "${DEST_FILE}"

echo
echo "Dataset saved to:"
echo "  ${DEST_FILE}"
echo
echo "To run the 12-round QLoRA reference on GPU 0:"
echo "  bash scripts/run_reference.sh 0 qlora"
