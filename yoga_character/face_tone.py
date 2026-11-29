"""Skin tone (sRGB) at a few face landmarks, reference crop vs renders. Usage: mpenv/.venv/bin/python face_tone.py render.png ..."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
SPOTS = {"cheek_L": 50, "cheek_R": 280, "forehead": 151, "chin": 199, "nose_side": 129, "lip_low": 17}
def tones(path):
    out = path + ".lm.json"
    subprocess.run([sys.executable, P("mpenv/face_detect.py"), out, path], capture_output=True)
    d = json.load(open(out))[os.path.basename(path)]; os.remove(out)
    im = np.asarray(Image.open(path).convert("RGB"), float); H, W = im.shape[:2]; r = max(2, W // 120)
    res = {}
    for k, i in SPOTS.items():
        x, y = int(d["lm"][i][0] * W), int(d["lm"][i][1] * H)
        res[k] = im[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3).mean(0).round(0)
    return res
cols = [("ref", tones(P("ref_face_crop.png")))] + [(os.path.basename(f), tones(os.path.abspath(f))) for f in sys.argv[1:]]
for k in SPOTS:
    print("%-10s" % k + "".join("  %s %s" % (n[:12], t[k].astype(int)) for n, t in cols))
