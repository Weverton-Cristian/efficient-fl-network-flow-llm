#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="${PROJECT_ROOT}/data/wifi/raw"
DEST_FILE="${DEST_DIR}/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
PART_FILE="${DEST_FILE}.part"
SOURCE_URL="https://cse-cic-ids2018.s3.amazonaws.com/Processed%20Traffic%20Data%20for%20ML%20Algorithms/Thuesday-20-02-2018_TrafficForML_CICFlowMeter.csv"
EXPECTED_SHA256="7287a4d7740a1dddbf330ceb2beb6a4889d33ba63674558a68b5eb50d16711df"

mkdir -p "${DEST_DIR}"

if ! command -v sha256sum >/dev/null 2>&1; then
  echo "sha256sum is required to validate the downloaded dataset." >&2
  exit 1
fi

if [[ -f "${DEST_FILE}" ]]; then
  current_sha256="$(sha256sum "${DEST_FILE}" | awk '{print $1}')"
  if [[ "${current_sha256}" == "${EXPECTED_SHA256}" ]]; then
    echo "Dataset already exists and its SHA-256 checksum is valid:"
    echo "  ${DEST_FILE}"
    exit 0
  fi

  echo "An existing dataset has an unexpected SHA-256 checksum:" >&2
  echo "  file:     ${DEST_FILE}" >&2
  echo "  expected: ${EXPECTED_SHA256}" >&2
  echo "  actual:   ${current_sha256}" >&2
  echo "Move the existing file aside before downloading it again." >&2
  exit 1
fi

if command -v wget >/dev/null 2>&1; then
  wget --continue -O "${PART_FILE}" "${SOURCE_URL}"
elif command -v curl >/dev/null 2>&1; then
  curl --fail --location --continue-at - --output "${PART_FILE}" "${SOURCE_URL}"
else
  echo "Neither wget nor curl is available. Install one of them to download the dataset." >&2
  exit 1
fi

actual_sha256="$(sha256sum "${PART_FILE}" | awk '{print $1}')"
if [[ "${actual_sha256}" != "${EXPECTED_SHA256}" ]]; then
  echo "Dataset checksum validation failed." >&2
  echo "  expected: ${EXPECTED_SHA256}" >&2
  echo "  actual:   ${actual_sha256}" >&2
  echo "The incomplete file was kept at ${PART_FILE} so the download can be resumed." >&2
  exit 1
fi

mv "${PART_FILE}" "${DEST_FILE}"

echo
echo "Dataset downloaded and validated successfully:"
echo "  ${DEST_FILE}"
echo "  SHA-256: ${EXPECTED_SHA256}"
echo
echo "You can now run:"
echo "  uv run python main.py --config configs/config_wifi.yaml --stage process"
