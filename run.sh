#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "${1:-}" == --help ]] || (( $# > 2 )); then
    echo 'Uso: bash run.sh [índice ou UUID da GPU] [qlora|lora]'
    echo 'Padrão: GPU 0, QLoRA de 12 rodadas.'
    if (( $# > 2 )); then
        exit 2
    fi
    exit 0
fi

gpu="${1:-0}"
method="${2:-qlora}"
case "$method" in
    qlora|lora) ;;
    *) echo 'Use qlora ou lora como método.' >&2; exit 2 ;;
esac
nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader >/dev/null

environment="$PWD/.venv-reference"
if [[ ! -x "$environment/bin/python" ]]; then
    python3.13 -m venv "$environment"
fi

export PATH="$environment/bin:$PATH"
echo 'Conferindo as dependências da referência...'
python -m pip --disable-pip-version-check install --quiet \
    'torch==2.10.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip --disable-pip-version-check install --quiet -r requirements-reference.txt
bash scripts/fetch_cicids2018_tuesday.sh
exec bash scripts/run_reference.sh "$gpu" "$method"
