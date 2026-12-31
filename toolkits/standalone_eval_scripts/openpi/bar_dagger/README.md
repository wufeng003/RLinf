# Bar Quest DAgger data collection

Collect human corrections in the Isaac Lab Bar task, convert successful
corrections to LeRobot v2.1, and train with RLinf's Bar SFT configuration.

## Files

| File | Role |
| --- | --- |
| [eval_isaaclab_bar_rtc_quest_manual.py](eval_isaaclab_bar_rtc_quest_manual.py) | Starts evaluation with the Quest A button as the takeover trigger. |
| [eval_isaaclab_bar_rtc_quest.py](eval_isaaclab_bar_rtc_quest.py) | Runs the shared Bar simulation loop, requests action chunks from OpenPI RTC, and switches between policy and operator control. Its standalone entry point supports automatic takeover. |
| [quest_bar_bridge.py](quest_bar_bridge.py) | Sends the simulation camera preview to Quest and forwards right-controller input to the simulation. |
| [quest_bar_control.py](quest_bar_control.py) | Maps relative controller motion and trigger input to right-arm pose and gripper commands. |
| [eval_isaaclab_bar.py](eval_isaaclab_bar.py) | Builds the policy observation, validates RTC actions, and archives video, trajectory and attention files. |
| [attention_overview.py](attention_overview.py) | Builds overview images from a rollout's saved attention maps. |
| [bar_expert_hdf5.py](bar_expert_hdf5.py) | Records full rollouts and publishes HDF5 files for successful rollouts with human-controlled steps. |
| [convert_bar_expert_hdf5_to_lerobot.py](convert_bar_expert_hdf5_to_lerobot.py) | Exports contiguous human corrections as LeRobot v2.1 episodes for offline SFT. |

## Collect rollouts

Run the Bar policy server from OpenPI with the desired checkpoint. The collector
expects its WebSocket protocol (`isaaclab_bar_v1`, RTC version 1). If inference is
remote, forward the server port to the simulation machine. Pass the local port
as `--port`.

On the simulation machine, run the Quest bridge in the existing quest-api
environment. Use the signaling settings file registered for your headset.

```bash
TOOLS="/model/RLinf/toolkits/standalone_eval_scripts/openpi/bar_dagger"
QUEST_CONFIG="${QUEST_CONFIG:-/model/quest-api/quest/signalingSettings.json}"
PYTHONPATH="/model/quest-api${PYTHONPATH:+:$PYTHONPATH}" python "$TOOLS/quest_bar_bridge.py" --config "$QUEST_CONFIG" \
  --port 18763
```

The local OpenPI RTC server and collector both default to port 8001.
Set `--port` to match the server if it uses another port. In another terminal,
use the local Isaac Lab environment. Without `--output-dir`, each batch goes to
`/model/dagger_data/bar/quest_YYYYMMDD_HHMMSS`. Set `BAR_DAGGER_ROOT` to change
the parent. Existing run directories are rejected.

```bash
TOOLS="/model/RLinf/toolkits/standalone_eval_scripts/openpi/bar_dagger"
export ISAAC_ASSET_ROOT="${ISAAC_ASSET_ROOT:-/model/isaacsim_assets/Assets/Isaac/4.5}"
cd /model/IsaacLab
"$HOME/miniconda3/envs/isaaclab_wgk/bin/python" "$TOOLS/eval_isaaclab_bar_rtc_quest_manual.py" eval \
  --device=cuda:0 --port=8001 --quest-port=18763 \
  --num-rollouts=3 --horizon=300 --seed=5 \
  --save-video --save-attention --save-expert-hdf5 --keep-open
```

Press **A** on the right controller to request takeover. Once the policy has
paused, release and then hold the right grip for pose control. The index trigger
controls the gripper. Release the grip to return control to the policy. For
automatic takeover, use `eval_isaaclab_bar_rtc_quest.py` and add
`--pause-distance=0.04`. Attention capture needs a server that returns attention
files for the current evaluation.

`成功/` archives policy-only successes, `失败/` includes failures after human
takeover, and `人工接管/` archives successful rollouts with a takeover request.
`expert_hdf5/` contains full recordings of successful rollouts with at least
one human-controlled step. Interrupted rollouts stay at the batch root.

## Convert expert corrections

Use the LeRobot v2.1 dataset environment with h5py and the video encoder. Set
`HDF5_DIR` to the run's `expert_hdf5` directory. The example creates
`~/datasets/lerobot/local/bar_quest_expert` unless `HF_LEROBOT_HOME` is set.
Choose a fresh dataset directory for each export. Add `--dry-run` to preview counts without writing a
dataset.

```bash
TOOLS="/model/RLinf/toolkits/standalone_eval_scripts/openpi/bar_dagger"
DATASET_DIR="${HF_LEROBOT_HOME:-$HOME/datasets/lerobot}/local/bar_quest_expert"
"$HOME/openpi/.venv/bin/python" "$TOOLS/convert_bar_expert_hdf5_to_lerobot.py" \
  --input "$HDF5_DIR" --repo-id local/bar_quest_expert \
  --output-dir "$DATASET_DIR" --last-correction-only
```

Omit `--last-correction-only` to save every contiguous human correction as an
individual training episode. Frames executed by the policy before and after
each correction stay in the raw HDF5. The converter takes FPS from the recording
and writes stereo video, a 32-dimensional state, 20-dimensional rot6d actions,
and the task metadata. `conversion_info.json` records each source segment.

## Train in RLinf

From the RLinf checkout and its SFT environment, use
`examples/sft/config/isaaclab_bar_sft_openpi_pi05.yaml`. Override
`data.train_data_paths` with the converted local dataset,
`actor.model.openpi_data.norm_stats_path` with the matching Bar normalization
JSON, `actor.model.model_path` with the PyTorch-format initialization weights,
and `runner.logger.log_path` with the training output directory. To compute
normalization from the correction dataset, use
`toolkits/lerobot/calculate_norm_stats.py` with config name `pi05_isaaclab_bar`.

```bash
EMBODIED_PATH="$PWD/examples/sft" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python examples/sft/train_vla_sft.py \
  --config-path="$PWD/examples/sft/config" \
  --config-name=isaaclab_bar_sft_openpi_pi05 \
  "data.train_data_paths=$DATASET_DIR" \
  "actor.model.openpi_data.norm_stats_path=$NORM_STATS_PATH" \
  "actor.model.model_path=$PYTORCH_MODEL_PATH" \
  "runner.logger.log_path=$TRAIN_OUTPUT_DIR"
```

The RTC server's JAX `params/` and the SFT initialization weights use different
formats. The RLinf loader accepts a compatible safetensors checkpoint or an
RLinf checkpoint containing `full_weights.pt`. Collection here feeds a later
offline SFT run with the Bar configuration above.
