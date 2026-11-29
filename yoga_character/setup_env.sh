#!/bin/bash
# One-time environment setup on Ubuntu 24.04 (as root). Downloads stay in ./dl (git-ignored).
# Note: download.blender.org may be blocked by a network policy; Ubuntu's blender 4.0.2 package is used.
set -euo pipefail
WS=$(cd "$(dirname "$0")" && pwd); cd "$WS"; mkdir -p dl
export DEBIAN_FRONTEND=noninteractive

# 1. Blender 4.0 + virtual display + libraries the addon / MediaPipe need
apt-get update -qq
apt-get install -y -qq blender xvfb python3-requests libgles2 libegl1 >/dev/null

# 2. numpy for Blender's Python 3.12 (the Ubuntu build uses the system interpreter without numpy)
uv pip install -q --python-version 3.12 --python-platform x86_64-manylinux_2_28 --target "$WS/py312" "numpy>=1.26,<2.3"

# 3. MCP for Blender (addon + MCP server), pinned
[ -d dl/blender-mcp ] || git clone -q https://github.com/ahujasid/mcp-for-blender dl/blender-mcp
git -C dl/blender-mcp checkout -q 61054367896ada03694f71591fdbacedb05a5e76
blender -b --factory-startup -P enable_addon.py -- "$WS/dl/blender-mcp/addon.py"
uv tool install -q "$WS/dl/blender-mcp"
command -v claude >/dev/null && claude mcp add -s user blender -- "$HOME/.local/bin/mcp-for-blender" || true

# 4. MakeHuman data (CC0): base mesh, targets, rig and weights from MPFB2; skin/eyes/hair/teeth from the system assets
[ -d dl/mpfb2 ] || git clone -q https://github.com/makehumancommunity/mpfb2 dl/mpfb2
git -C dl/mpfb2 fetch -q --depth 1 origin d9648f3257a0b9712281d466245f30d656250154 && git -C dl/mpfb2 checkout -q d9648f3257a0b9712281d466245f30d656250154 || true
mkdir -p dl/mhsys
[ -f dl/mhsys/sys.zip ] || curl -sfL -o dl/mhsys/sys.zip \
  https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip
python3 - <<'PY'
import zipfile
z = zipfile.ZipFile("dl/mhsys/sys.zip")
want = ("skins/young_asian_female", "eyes/", "eyebrows/eyebrow001", "eyebrows/eyebrow010", "eyelashes/eyelashes01",
        "hair/ponytail01", "hair/bob02", "clothes/female_sportsuit01", "teeth/teeth_base", "tongue/")
z.extractall("dl/mhsys/a", [n for n in z.namelist() if n.startswith(want)]); print("MakeHuman assets extracted")
PY

# 5. Studio HDRI (Poly Haven, CC0)
mkdir -p dl/hdri
[ -f dl/hdri/monochrome_studio_03_2k.hdr ] || curl -sfL -o dl/hdri/monochrome_studio_03_2k.hdr \
  https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/monochrome_studio_03_2k.hdr

# 6. MediaPipe (pose + face landmarkers) in its own venv, used for verification and face fitting
[ -d mpenv/.venv ] || uv venv -q -p 3.12 mpenv/.venv
uv pip install -q -p mpenv/.venv/bin/python "mediapipe>=0.10,<0.11" "pillow>=10,<12"
[ -f mpenv/pose_landmarker_heavy.task ] || curl -sfL -o mpenv/pose_landmarker_heavy.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
[ -f mpenv/face_landmarker.task ] || curl -sfL -o mpenv/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
echo "setup done: run ./start_blender.sh, then python3 send.py cmd_rebuild.py"
