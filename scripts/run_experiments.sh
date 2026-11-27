#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
config_dir="$repo_root/configs/experiments"
uv_bin="${UV_BIN:-uv}"
cd "$repo_root"

"$uv_bin" sync --locked

configs=()
if (($#)); then
  for config in "$@"; do
    if [[ -f "$config" ]]; then
      configs+=("$config")
    elif [[ -f "$config_dir/$config" ]]; then
      configs+=("$config_dir/$config")
    else
      echo "Config not found: $config" >&2
      exit 1
    fi
  done
else
  while IFS= read -r config; do
    configs+=("$config")
  done < <(find "$config_dir" -maxdepth 1 -type f -name '*.yaml' ! -name 'common.yaml' | sort)
fi

if ((${#configs[@]} == 0)); then
  echo "No experiment configs found in $config_dir" >&2
  exit 1
fi

for config in "${configs[@]}"; do
  echo "=== Running $(basename "$config") ==="
  "$uv_bin" run --locked --no-sync python -m scripts.run_experiment --config "$config"
done
