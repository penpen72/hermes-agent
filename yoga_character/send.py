"""Send a Python file to the MCP-for-Blender addon socket (localhost:9876) and print the result.

The command files (cmd_*.py) contain the placeholder @@WS@@, replaced here by this workspace's absolute path.
Long renders: the addon answers only when the code finishes, so the timeout is generous (default 3600 s).
"""
import json, os, socket, sys
WS = os.path.dirname(os.path.abspath(__file__))
code = open(sys.argv[1]).read().replace("@@WS@@", WS)
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 3600
s = socket.create_connection(("localhost", 9876)); s.settimeout(timeout)
s.sendall(json.dumps({"type": "execute_code", "params": {"code": code}}).encode())
buf = b""
while True:
    chunk = s.recv(65536)
    if not chunk: break
    buf += chunk
    try: r = json.loads(buf); break
    except ValueError: pass
res = r.get("result")
print(r.get("status"), res.get("result", "") if isinstance(res, dict) else "", r.get("message", ""))
sys.exit(0 if r.get("status") == "success" else 1)
