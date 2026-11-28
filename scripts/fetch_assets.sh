#!/usr/bin/env bash
# Sparse-clone the UR5e model from MuJoCo Menagerie (BSD-3-Clause, ~30 MB of meshes).
set -euo pipefail
DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/.cache/mujoco_menagerie}"
if [ -f "$DEST/universal_robots_ur5e/ur5e.xml" ]; then echo "already at $DEST"; exit 0; fi
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
git -C "$DEST" sparse-checkout set universal_robots_ur5e
echo "export SKILLRAG_MENAGERIE=$DEST"
