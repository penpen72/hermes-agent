"""Reference pose judge for the yoga game (pure Python, easy to port to C#/Kotlin/Swift/JS).

Input : MediaPipe Pose 33 image landmarks of the player (x, y normalised 0..1), image width/height,
        and one pose entry from yoga_reference.json.
Output: per-angle result and an overall score.

Detectors often swap the player's left and right limbs (side bends, turned hips), so arms and legs are each
tried both ways and the better match is kept. For a mirrored selfie preview, pass mirrored=True.
"""
import math

ARM_PAIRS = [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
LEG_PAIRS = [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]

def _ang(a, b, c):
    ux, uy = a[0] - b[0], a[1] - b[1]; vx, vy = c[0] - b[0], c[1] - b[1]
    nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
    if nu < 1e-9 or nv < 1e-9: return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (ux * vx + uy * vy) / (nu * nv)))))

def _vang(u, v):
    nu, nv = math.hypot(*u), math.hypot(*v)
    if nu < 1e-9 or nv < 1e-9: return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (nu * nv)))))

def angles(P):
    """P: 33 points in pixels (x right, y down). Returns the angle set used by yoga_reference.json."""
    A = {}
    for s, (sh, el, wr, hp, kn, an, fi) in {"left": (11, 13, 15, 23, 25, 27, 31), "right": (12, 14, 16, 24, 26, 28, 32)}.items():
        A[s + "_elbow"] = _ang(P[sh], P[el], P[wr]); A[s + "_shoulder"] = _ang(P[hp], P[sh], P[el])
        A[s + "_hip"] = _ang(P[sh], P[hp], P[kn]); A[s + "_knee"] = _ang(P[hp], P[kn], P[an])
        A[s + "_ankle"] = _ang(P[kn], P[an], P[fi])
    d = lambda a, b: (P[b][0] - P[a][0], P[b][1] - P[a][1])
    A["legs_spread"] = _vang(d(23, 25), d(24, 26)); A["arms_spread"] = _vang(d(11, 13), d(12, 14))
    mh = ((P[23][0] + P[24][0]) / 2, (P[23][1] + P[24][1]) / 2); ms = ((P[11][0] + P[12][0]) / 2, (P[11][1] + P[12][1]) / 2)
    A["torso_incline"] = _vang((ms[0] - mh[0], ms[1] - mh[1]), (0.0, -1.0))     # 0 = upright on screen
    return A

def _swap(P, pairs):
    Q = list(P)
    for a, b in pairs: Q[a], Q[b] = P[b], P[a]
    return Q

def judge(landmarks, width, height, pose, mirrored=False):
    P = [((1 - p[0]) if mirrored else p[0]) * width for p in landmarks]
    P = [(P[i], landmarks[i][1] * height) for i in range(len(landmarks))]
    if mirrored: P = _swap(_swap(P, ARM_PAIRS), LEG_PAIRS)       # a mirrored image also mirrors left/right
    keys = pose["key_angles"]
    best = None
    for arms in (False, True):
        for legs in (False, True):
            Q = P
            if arms: Q = _swap(Q, ARM_PAIRS)
            if legs: Q = _swap(Q, LEG_PAIRS)
            A = angles(Q)
            res = {k: {"measured": round(A[k], 1), "target": v["target"], "error": round(abs(A[k] - v["target"]), 1),
                       "ok": abs(A[k] - v["target"]) <= v["tolerance"]} for k, v in keys.items()}
            score = sum(max(0.0, 1 - r["error"] / (2 * keys[k]["tolerance"])) for k, r in res.items()) / len(res)
            score -= 0.01 * (arms + legs)            # prefer the detector's own labels on ties
            if best is None or score > best[0]: best = (score, res, arms, legs)
    score, res, arms, legs = best
    return {"score": round(100 * score), "passed": all(r["ok"] for r in res.values()),
            "swapped_arms": arms, "swapped_legs": legs, "angles": res}
