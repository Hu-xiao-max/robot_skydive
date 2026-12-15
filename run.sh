#!/bin/sh
# One-step launcher: creates the virtualenv, fetches the robot models, starts the simulation.
#   ./run.sh [--port 8000] [--host 127.0.0.1]
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  "${PYTHON:-python3}" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi
if [ ! -d third_party/mujoco_menagerie/shadow_hand ]; then
  mkdir -p third_party
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
  git -C third_party/mujoco_menagerie sparse-checkout set universal_robots_ur10e shadow_hand
fi
exec .venv/bin/python server.py "$@"
