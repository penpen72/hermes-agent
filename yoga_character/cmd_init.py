import sys
for p in ("@@WS@@", "@@WS@@/py312"):
    if p not in sys.path: sys.path.insert(0, p) if p == "@@WS@@" else sys.path.append(p)
import numpy; print("ready", numpy.__version__)
# kill -USR1 <blender pid> writes the Python stack of every thread to blender_stacks.log (to diagnose a hang)
import faulthandler, signal
_fh = open("@@WS@@/blender_stacks.log", "w"); faulthandler.register(signal.SIGUSR1, file=_fh, all_threads=True)
bpy = __import__("bpy"); bpy.app.driver_namespace["_fh"] = _fh
