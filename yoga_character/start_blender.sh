#!/bin/sh
# Start Blender headless (Xvfb) with the MCP-for-Blender addon server on :9876, then put this workspace
# and the bundled numpy on Blender's sys.path. Safe to run again: does nothing if the server is up.
WS=$(cd "$(dirname "$0")" && pwd)
BLEND="$WS/character_yoga.blend"; [ -f "$BLEND" ] || BLEND=""
if ! (echo > /dev/tcp/localhost/9876) 2>/dev/null; then
  nohup xvfb-run -a -s "-screen 0 1280x800x24" blender $BLEND > "$WS/blender.log" 2>&1 &
  for i in $(seq 1 90); do sleep 1; grep -q "server started" "$WS/blender.log" 2>/dev/null && break; done
fi
python3 "$WS/send.py" "$WS/cmd_init.py" 60
