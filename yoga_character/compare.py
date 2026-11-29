"""Compare MediaPipe-detected joint angles (on our renders) with the exported ground truth."""
import json, math, sys
S = sys.argv[1]
gt = json.load(open(f"{S}/yoga_poses_mediapipe.json")); det = json.load(open(f"{S}/det_renders.json"))
def sub(a, b): return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]
def ang(a, b, c):
    u, v = sub(a, b), sub(c, b); nu = math.sqrt(sum(x*x for x in u)); nv = math.sqrt(sum(x*x for x in v))
    return math.degrees(math.acos(max(-1, min(1, sum(x*y for x, y in zip(u, v)) / (nu * nv)))))
def angles(W):     # W in MediaPipe world axes (y down): same definitions as mpskel.joint_angles
    P = [[p[0], p[2], -p[1]] for p in W]
    A = {}
    for s, (sh, el, wr, hp, kn, an, fi) in {"left": (11, 13, 15, 23, 25, 27, 31), "right": (12, 14, 16, 24, 26, 28, 32)}.items():
        A[s+"_elbow"] = ang(P[sh], P[el], P[wr]); A[s+"_shoulder"] = ang(P[hp], P[sh], P[el])
        A[s+"_hip"] = ang(P[sh], P[hp], P[kn]); A[s+"_knee"] = ang(P[hp], P[kn], P[an]); A[s+"_ankle"] = ang(P[kn], P[an], P[fi])
    def vang(u, v):
        nu = math.sqrt(sum(x*x for x in u)); nv = math.sqrt(sum(x*x for x in v))
        return math.degrees(math.acos(max(-1, min(1, sum(x*y for x, y in zip(u, v)) / (nu*nv)))))
    A["legs_spread"] = vang(sub(P[25], P[23]), sub(P[26], P[24])); A["arms_spread"] = vang(sub(P[13], P[11]), sub(P[14], P[12]))
    mh = [(P[23][i]+P[24][i])/2 for i in range(3)]; ms = [(P[11][i]+P[12][i])/2 for i in range(3)]; ears = [(P[7][i]+P[8][i])/2 for i in range(3)]
    A["torso_incline"] = vang(sub(ms, mh), [0, 0, 1]); A["neck"] = ang(mh, ms, ears)
    return A
rows = []
for key, img in [("tadasana","kp_tadasana.png"),("tree","kp_tree.png"),("warrior2","kp_warrior2.png"),("triangle","kp_triangle.png"),("downdog","kp_downdog.png")]:
    d = det.get(img)
    if not d: print(key, "not detected"); continue
    A = angles(d["world"]); G = gt[key]["angles_deg"]
    errs = {k: abs(A[k] - G[k]) for k in G}
    mean = sum(errs.values()) / len(errs); worst = sorted(errs.items(), key=lambda kv: -kv[1])[:3]
    print(f"{key:10s} mean |err| {mean:5.1f} deg   worst: " + ", ".join(f"{k} {v:.0f} (det {A[k]:.0f} / gt {G[k]:.0f})" for k, v in worst))

print("\n--- 2D (image plane) ---")
def angles2d(img, W, H):
    W3 = [[p[0] * W, p[1] * H, 0.0] for p in img]      # image y-down behaves like MediaPipe world y-down
    return angles(W3)
for key, img, (W, H) in [("tadasana","kp_tadasana.png",(720,900)),("tree","kp_tree.png",(720,900)),("warrior2","kp_warrior2.png",(720,900)),
                         ("triangle","kp_triangle.png",(720,900)),("downdog","kp_downdog.png",(720,900)),("downdog_side_view","kp_downdog_side.png",(900,720))]:
    d = det.get(img)
    if not d: print(key, "not detected"); continue
    A = angles2d(d["image"], W, H); G = angles2d(gt[key]["image_landmarks_front"], W, H)
    keys = [k for k in G if k != "neck"]
    errs = {k: abs(A[k] - G[k]) for k in keys}
    mean = sum(errs.values()) / len(errs); worst = sorted(errs.items(), key=lambda kv: -kv[1])[:3]
    print(f"{key:18s} mean |err| {mean:5.1f} deg   worst: " + ", ".join(f"{k} {v:.0f} (det {A[k]:.0f} / gt {G[k]:.0f})" for k, v in worst))
