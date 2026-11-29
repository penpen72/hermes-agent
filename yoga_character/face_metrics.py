"""Compare facial proportions (MediaPipe 478 landmarks) of a render with the reference crop.
Usage: mpenv/.venv/bin/python face_metrics.py render.png [more.png ...]   (all ratios are relative to the inter-pupil distance)"""
import json, math, os, subprocess, sys
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
def lm(path):
    out = path + ".lm.json"
    subprocess.run([sys.executable, P("mpenv/face_detect.py"), out, path], capture_output=True)
    d = json.load(open(out))[os.path.basename(path)]; os.remove(out)
    if d is None: return None
    W, H = d["size"]; return [(x * W, y * H) for x, y, z in d["lm"]]
def D(L, a, b): return math.dist(L[a], L[b])
def mid(L, a, b): return ((L[a][0] + L[b][0]) / 2, (L[a][1] + L[b][1]) / 2)
def metrics(L):
    ipd = math.dist(L[468], L[473])                      # iris centres
    eye_c = mid(L, 468, 473)
    M = {
        "eye_width": (D(L, 33, 133) + D(L, 362, 263)) / 2,
        "eye_open": (D(L, 159, 145) + D(L, 386, 374)) / 2,
        "iris_diam": (D(L, 469, 471) + D(L, 474, 476)) / 2,
        "inner_eye_gap": D(L, 133, 362),
        "brow_to_eye": (D(L, 105, 159) + D(L, 334, 386)) / 2,
        "nose_width": D(L, 48, 278),
        "nose_len(eye-base)": L[2][1] - eye_c[1],
        "mouth_width": D(L, 61, 291),
        "eye_to_mouth": mid(L, 13, 14)[1] - eye_c[1],
        "mouth_to_chin": L[152][1] - mid(L, 13, 14)[1],
        "upper_lip_h": D(L, 0, 13), "lower_lip_h": D(L, 14, 17),
        "face_w_cheek": D(L, 234, 454),
        "face_w_jaw": D(L, 172, 397),
        "face_w_chin": D(L, 148, 377),
        "forehead_h(brow-top)": mid(L, 105, 334)[1] - L[10][1],
    }
    return {k: v / ipd for k, v in M.items()}
ref = metrics(lm(P("ref_face_crop.png")))
cols = []
for f in sys.argv[1:]:
    L = lm(os.path.abspath(f)); cols.append((os.path.basename(f), metrics(L) if L else None))
print("%-22s %8s" % ("ratio / IPD", "ref") + "".join("%14s" % n[:13] for n, _ in cols))
for k in ref:
    print("%-22s %8.3f" % (k, ref[k]) + "".join(("%8.3f %+4.0f%%" % (m[k], 100 * (m[k] / ref[k] - 1))) if m else "%14s" % "no face" for _, m in cols))
