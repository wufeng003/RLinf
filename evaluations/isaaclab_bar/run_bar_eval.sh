#!/usr/bin/env bash
# Local RLinf Bar evaluation, using the checkpoint and statistics from one run.
set -euo pipefail
# BAR_RUN=/path/to/training-run bash evaluations/isaaclab_bar/run_bar_eval.sh 40000 all
step=${1:-40000}
mode=${2:-all}
run=${BAR_RUN:?Set BAR_RUN to the training directory containing norm_stats.json and bar_pi05_lora/}
run=$(realpath -- "$run")
cd -- "$(dirname -- "$0")"
model="$run/bar_pi05_lora/checkpoints/global_step_$step"
stats="$run/norm_stats.json"
if [[ ! $step =~ ^[0-9]+$ || ! $mode =~ ^(all|warmup|eval|check)$ || $# -gt 2 ]]; then
    echo "Usage: bash run_bar_eval.sh [step] [all|warmup|eval|check]" >&2
    exit 2
fi
for file in "$model/actor/model_state_dict/full_weights.pt" "$stats"; do
    [[ -s "$file" && -r "$file" ]] || { echo "无法读取 $file" >&2; exit 1; }
done
echo "权重 $model"
echo "归一化文件 $stats"
args=("rollout.model.model_path=$model" "rollout.model.openpi_data.norm_stats_path=$stats"
      env.eval.seed=5 env.eval.max_episode_steps=300 env.eval.max_steps_per_rollout_epoch=300
      env.eval.video_cfg.save_video=true runner.rtc.schedule_mode=openpi
      runner.rtc.replan_steps=5 runner.rtc.expected_delay_steps=5
      rollout.model.openpi.rtc_guidance_mode=vjp)
if [[ $mode == check ]]; then
    exec bash ./run_bar_rtc.sh "${args[@]}" env.eval.rollout_epoch=100 --cfg job --resolve
fi
mkdir -p "$HOME/rlinf_runs"
job=$(mktemp -d "$HOME/rlinf_runs/bar$step-$(date +%Y%m%d-%H%M%S)-XXXX")
env_args=()
for key in OPENPI_ROOT RLINF_VENV BAR_ISAAC_ROOT BAR_ISAAC_PYTHON ISAAC_ASSET_ROOT; do
    if [[ -n ${!key:-} ]]; then
        env_args+=("--setenv=$key=${!key}")
    fi
done
systemd-run --user "${env_args[@]}" --unit="${job##*/}" --property="WorkingDirectory=$PWD" \
    --setenv="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" --setenv="RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99}" \
    --setenv="SAVE_ATTENTION=${SAVE_ATTENTION:-true}" --setenv="EVAL_ROOT=${EVAL_ROOT:-/model/eval_results/rlinf_eval}" \
    --property="StandardOutput=append:$job/run.log" --property="StandardError=append:$job/run.log" \
    /bin/bash -ec '
        mode=$1
        shift
        if [[ $mode != eval ]]; then
            bash ./run_bar_rtc.sh "$@" env.eval.rollout_epoch=1
        fi
        if [[ $mode != warmup ]]; then
            bash ./run_bar_rtc.sh "$@" env.eval.rollout_epoch=100
        fi
    ' bar-eval "$mode" "${args[@]}"
echo "运行日志 $job/run.log"
echo "查看进度  tail -f $job/run.log"
