#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if (( $# < 1 || $# > 2 )); then
    echo 'Uso: bash scripts/run_reference.sh <índice ou UUID da GPU> [qlora|lora]' >&2
    exit 2
fi
method="${2:-qlora}"
case "$method" in
    qlora|lora) ;;
    *) echo 'Use qlora ou lora como método.' >&2; exit 2 ;;
esac
gpu="$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)"
if [[ "$gpu" != GPU-* || "$gpu" == *$'\n'* ]]; then
    echo 'Selecione apenas uma GPU pelo índice ou UUID.' >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES="$gpu"
run="${method}_referencia_12r_50c_r8_$(date -u +%Y%m%dT%H%M%S%NZ)"
out="results/$run"
mkdir -p results
archive="$(mktemp -d "results/.$run.XXXXXX")"
echo "Arquivos da preparação em $archive"

python -u -m scripts.prepare_reference_data | tee "$archive/dataset_check.log"
sha256sum data/wifi/processed/tokenized/dataset_dict.json \
    data/wifi/processed/tokenized/train/*.arrow > "$archive/tokenized.sha256"
cp configs/wifi_tuesday_reference.sha256 "$archive/dataset.sha256"
python -m pip freeze > "$archive/dependencies.txt"
git rev-parse HEAD > "$archive/git_commit.txt"
printf '%s\n' "$gpu" > "$archive/gpu_uuid.txt"
python - "$archive" "$run" "$method" <<'PY'
import sys
from pathlib import Path
import yaml

archive, run, method = sys.argv[1:]
profile = yaml.safe_load(Path("configs/config_wifi_qlora_12r.yaml").read_text())
profile.update(simulation_name=run, client_qlora=method == "qlora")
(Path(archive) / "config_entrada.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
PY

apps="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
if [[ -n "$apps" ]]; then
    echo 'A GPU selecionada ainda tem processos CUDA ativos. Selecione uma GPU livre para medir os recursos.' >&2
    exit 1
fi
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,driver_version,memory.total,memory.used,power.limit --format=csv > "$archive/gpu.csv"
printf 'Resultados da execução em %s\n' "$out"
export HF_HUB_OFFLINE=1

status=0
python -u main.py --config "$archive/config_entrada.yaml" 2>&1 |
    tr '\r' '\n' | tee "$archive/run.log" || status=$?
if [[ -f "$out/run_timing.json" ]]; then
    if [[ ! -f "$out/config.yaml" ]]; then
        cp "$archive/config_entrada.yaml" "$out/config.yaml"
    fi
    mv "$archive"/* "$out/"
    rmdir "$archive"
    printf '%s\n' "$status" > "$out/exit_status.txt"
fi
if (( status != 0 )); then
    exit "$status"
fi
python scripts/validate_reference.py "$out" 2>&1 | tee "$out/validation.log"
