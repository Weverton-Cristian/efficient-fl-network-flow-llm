#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if (( $# < 1 || $# > 2 )); then
    echo 'Uso: bash scripts/run_reference.sh <índice ou UUID da GPU> [qlora|lora]' >&2
    exit 2
fi

# Reuse precisely the code, data processing and calibration of the validated study.
reference_commit=20ccd5a750e7f2950a97ca92c41c9b4217908fe9
reference="$root/.cache/qlora-reference/$reference_commit"
if [[ ! -f "$reference/.git" ]]; then
    if ! git cat-file -e "$reference_commit^{commit}" 2>/dev/null; then
        git fetch --no-tags origin "$reference_commit"
    fi
    mkdir -p "$(dirname -- "$reference")"
    git worktree add --detach "$reference" "$reference_commit"
fi
if [[ "$(git -C "$reference" rev-parse HEAD)" != "$reference_commit" ]]; then
    echo 'A cópia de trabalho da referência divergiu da revisão esperada.' >&2
    exit 1
fi

reference_data="$root/data/qlora-reference/wifi"
mkdir -p "$reference_data" "$root/results"
if [[ ! -e "$reference_data/raw" && ! -L "$reference_data/raw" ]]; then
    ln -s "$root/data/wifi/raw" "$reference_data/raw"
fi
if [[ ! -e "$reference/data/wifi" && ! -L "$reference/data/wifi" ]]; then
    ln -s "$reference_data" "$reference/data/wifi"
fi
if [[ ! -e "$reference/results" && ! -L "$reference/results" ]]; then
    ln -s "$root/results" "$reference/results"
fi

exec bash "$reference/scripts/run_reference.sh" "$@"
