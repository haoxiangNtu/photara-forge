#!/usr/bin/env bash
# End-to-end standalone reproduction of the selected F2b folded-cloth towel replay
# (public stiff-physics v0.8.5.5, zero trajectory edits, 6/6 full-episode layer retention).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SCENE="${SCENE:-$REPO_ROOT/service_frames_0001_3070.usdc}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/towel_f2b}"
STOP_FRAME="${STOP_FRAME:-3944}"
PYTHON_SIM="${PYTHON_SIM:-python}"
PYTHON_RENDER="${PYTHON_RENDER:-$PYTHON_SIM}"

if [[ ! -f "$SCENE" ]]; then
  echo "[1/3] Downloading service_frames_0001_3070.usdc from fenghuayumo/photara-forge release video2sim-3070 ..."
  gh release download video2sim-3070 -R fenghuayumo/photara-forge -p service_frames_0001_3070.usdc -D "$REPO_ROOT"
fi

echo "[2/3] Running StiffGIPC v0.8.5.5 folded-cloth simulation (frames 3071..${STOP_FRAME}) -> ${OUT_DIR} ..."
"$PYTHON_SIM" -m examples.towel_replay_cloth.cloth_towel "$OUT_DIR" \
  --scene "$SCENE" \
  --model shell --res 0.005 --thickness 0.002 \
  --palm reference --jaw servo --arm-k 5000 --arm-kz-grasp 50000 \
  --newton-vtol 0.05 --props free --buff 12 \
  --fold trifold_2x3 --x-fold right --y-fold near --layers 6 --dhat 0.002 \
  --foot 1.002 1.202 0.058 0.262 \
  --young 2.0e6 --bend 2.0e6 \
  --waffle-amp 0.00115 --waffle-pitch 0.020 --spacing-scale 1.12 \
  --stop "$STOP_FRAME"

if command -v ffmpeg >/dev/null 2>&1 && "$PYTHON_RENDER" -c "import pyrender" >/dev/null 2>&1; then
  echo "[3/3] Rendering 30 fps dual-view MP4 -> ${OUT_DIR}/towel_wipe_f2b_sim.mp4 ..."
  PYOPENGL_PLATFORM=egl "$PYTHON_RENDER" -m examples.towel_replay_cloth.render_sim \
    "$OUT_DIR" "$OUT_DIR/towel_wipe_f2b_sim.mp4" \
    --scene "$SCENE" --view dual --mp4
else
  echo "[3/3] Skipping MP4 render (install pyrender, Pillow, and ffmpeg to render MP4)."
fi
