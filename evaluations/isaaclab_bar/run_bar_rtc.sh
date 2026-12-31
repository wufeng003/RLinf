#!/usr/bin/env bash
# Pass runner.rtc.schedule_mode=adaptive for RLinf's original scheduler.
set -eo pipefail
# Requires a Bar-enabled OpenPI checkout (attention_recorder and eval helpers).
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd "$here/../.."
source "${RLINF_VENV:-$HOME/.local/share/rlinf-bar}/bin/activate"
set -u
export EMBODIED_PATH="$PWD/examples/embodiment"
openpi_root=${OPENPI_ROOT:-$HOME/openpi}
export PYTHONPATH="$here:$PWD:$openpi_root/examples/isaaclab_bar:$openpi_root/src${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 HYDRA_FULL_ERROR=1
export BAR_ISAAC_ROOT="${BAR_ISAAC_ROOT:-/model/IsaacLab}"
export BAR_ISAAC_PYTHON="${BAR_ISAAC_PYTHON:-$HOME/miniconda3/envs/isaaclab_wgk/bin/python}"
export BAR_ISAAC_PATH="$PWD"
for package in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic; do
    BAR_ISAAC_PATH+=":$BAR_ISAAC_ROOT/source/$package"
done
export RLINF_EXT_MODULE=bar_isaaclab_env ISAAC_ASSET_ROOT="${ISAAC_ASSET_ROOT:-/model/isaacsim_assets/Assets/Isaac/4.5}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
mkdir -p "$HOME/rlinf_runs"
run_dir=$(mktemp -d "$HOME/rlinf_runs/bar-rtc-$(date +%Y%m%d-%H%M%S)-XXXX")
echo "Bar RTC logs $run_dir"
output_root="${EVAL_ROOT:-/model/eval_results/rlinf_eval}"
for arg in "$@"; do
    if [[ $arg == runner.logger.log_path=* ]]; then
        output_root=""
    fi
done
python -u -c 'from bar100_rtc import main; main()' --config-path "$EMBODIED_PATH/config" \
  --config-name isaaclab_bar_rtc_openpi_pi05 "runner.logger.log_path=$run_dir" \
  "+runner.bar_output_root=\"$output_root\"" "+runner.bar_attention=${SAVE_ATTENTION:-false}" \
  env.eval.init_params.id=Bar-Isolated "$@" 2>&1 | tee "$run_dir/eval.log"
