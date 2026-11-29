"""Width of the visible face (skin run through the midline) at several heights below the eye line, in IPD units.
Usage: mpenv/.venv/bin/python face_outline.py render.png ...   (the reference crop is always the first column)"""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
ROWS = (0.0, 0.3, 0.55, 0.8, 1.0, 1.2, 1.4, 1.55)
def lm(path):
    out = path + ".lm.json"
    subprocess.run([sys.executable, P("mpenv/face_detect.py"), out, path], capture_output=True)
    d = json.load(open(out))[os.path.basename(path)]; os.remove(out)
    W, H = d["size"]; return [(x * W, y * H) for x, y, z in d["lm"]]
def widths(path):
    L = lm(path); im = np.asarray(Image.open(path).convert("RGB"), float)
    (x0, y0), (x1, y1) = L[468], L[473]; ipd = math.dist(L[468], L[473]); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    skin = (r > 120) & (r > g + 8) & (g > b - 5) & ((r - b) > 18) & ((r - b) < 120)      # warm, bright pixels
    out = []
    for k in ROWS:
        y = int(cy + k * ipd); row = skin[y - 1:y + 2].mean(0) > 0.5
        xi = int(cx); l = xi
        gap = 0
        while l > 0 and gap < 4: l -= 1; gap = 0 if row[l] else gap + 1
        rr = xi; gap = 0
        while rr < len(row) - 1 and gap < 4: rr += 1; gap = 0 if row[rr] else gap + 1
        out.append(((rr - gap) - (l + gap)) / ipd)
    return out
cols = [("ref", widths(P("ref_face_crop.png")))] + [(os.path.basename(f), widths(os.path.abspath(f))) for f in sys.argv[1:]]
print("%-18s" % "below eyes (IPD)" + "".join("%14s" % n[:13] for n, _ in cols))
for i, k in enumerate(ROWS):
    print("%-18s" % ("%.2f" % k) + "".join("%14.2f" % w[i] for _, w in cols))
