#!/usr/bin/env bash
# Local RLinf Bar evaluation, using the checkpoint and statistics from one run.
set -euo pipefail
cd -- "$(dirname -- "$0")"
step=${1:-40000}
mode=${2:-all}
if [[ ! $step =~ ^[0-9]+$ || ! $mode =~ ^(all|warmup|eval|check)$ || $# -gt 2 ]]; then
    echo "Usage: bash run_bar_eval.sh [step] [all|warmup|eval|check]" >&2
    exit 2
fi
base=${CHECKPOINT_BASE_DIR:-/model/checkpoints/rlinf_pi05_isaaclab_bar_lora}
exp=${EXP_NAME:-一百条数据八万步/关闭几何增强和颜色增强/att-r32-a32_ffn-r32-a32}
run=${BAR_RUN:-"$base/$exp"}
run=$(realpath -ms -- "$run")
model="$run/checkpoints/global_step_$step"
if [[ ! -d "$run/checkpoints" && -d "$run/bar_pi05_lora/checkpoints" ]]; then
    model="$run/bar_pi05_lora/checkpoints/global_step_$step"
fi
stats="$run/norm_stats.json"
for file in "$model/actor/model_state_dict/full_weights.pt" "$stats"; do
    [[ -s "$file" && -r "$file" ]] || { echo "无法读取 $file" >&2; exit 1; }
done
flags=()
if [[ $model =~ /att-r([0-9]+)-a([0-9]+)_ffn-r([0-9]+)-a([0-9]+)(/|_|$) ]]; then
    flags=("rollout.model.openpi.action_expert_attn_rank=${BASH_REMATCH[1]}"
           "rollout.model.openpi.action_expert_attn_alpha=${BASH_REMATCH[2]}"
           "rollout.model.openpi.action_expert_ffn_rank=${BASH_REMATCH[3]}"
           "rollout.model.openpi.action_expert_ffn_alpha=${BASH_REMATCH[4]}")
fi
echo "权重 $model"
echo "归一化文件 $stats"
args=("rollout.model.model_path=\"$model\"" "rollout.model.openpi_data.norm_stats_path=\"$stats\"" "${flags[@]}"
      env.eval.seed=5 env.eval.max_episode_steps=300 env.eval.max_steps_per_rollout_epoch=300
      env.eval.video_cfg.save_video=true runner.rtc.schedule_mode=openpi
      runner.rtc.replan_steps=5 runner.rtc.expected_delay_steps=5
      rollout.model.openpi.rtc_guidance_mode=vjp)
# Count the first episode separately, keeping the same rollout worker alive.
case "$mode" in
    all|check) args+=(env.eval.rollout_epoch=101 +runner.bar_warmup=true env.eval.init_params.headless=false) ;;
    warmup) args+=(env.eval.rollout_epoch=1 +runner.bar_warmup=true env.eval.init_params.headless=true) ;;
    eval) args+=(env.eval.rollout_epoch=100 +runner.bar_warmup=false env.eval.init_params.headless=false) ;;
esac
if [[ $mode == check ]]; then
    exec bash ./run_bar_rtc.sh "${args[@]}" --cfg job --resolve
fi
mkdir -p "$HOME/rlinf_runs"
job=$(mktemp -d "$HOME/rlinf_runs/bar$step-$(date +%Y%m%d-%H%M%S)-XXXX")
env_args=()
for key in OPENPI_ROOT RLINF_VENV BAR_ISAAC_ROOT BAR_ISAAC_PYTHON ISAAC_ASSET_ROOT DISPLAY XAUTHORITY XDG_RUNTIME_DIR; do
    if [[ -n ${!key:-} ]]; then
        env_args+=("--setenv=$key=${!key}")
    fi
done
systemd-run --user "${env_args[@]}" --unit="${job##*/}" --property="WorkingDirectory=$PWD" \
    --setenv="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" --setenv="RAY_memory_usage_threshold=${RAY_memory_usage_threshold:-0.99}" \
    --setenv="SAVE_ATTENTION=${SAVE_ATTENTION:-false}" --setenv="EVAL_ROOT=${EVAL_ROOT:-/model/eval_results/rlinf_eval}" \
    --property="StandardOutput=append:$job/run.log" --property="StandardError=append:$job/run.log" \
    /bin/bash ./run_bar_rtc.sh "${args[@]}"
echo "运行日志 $job/run.log"
echo "查看进度  tail -f $job/run.log"
