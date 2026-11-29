import sys
for p in ("@@WS@@", "@@WS@@/py312"):
    if p not in sys.path: sys.path.insert(0, p) if p == "@@WS@@" else sys.path.append(p)
import numpy; print("ready", numpy.__version__)
