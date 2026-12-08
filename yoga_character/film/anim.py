"""Pose states for the film: capture each yoga pose (built with mhpose's IK machinery) as plain per-bone local
transforms, then blend between them per frame (slerp), add breathing, and re-lay the hair for the frame."""
import bpy, math, json
from mathutils import Vector, Matrix, Quaternion
import mhpose, mhlib

def rig(): return bpy.data.objects["Rig"]

def _order():
    r = rig(); q = [b for b in r.data.bones if b.parent is None]; seq = []
    while q:
        b = q.pop(0); seq.append(b); q.extend(b.children)
    return seq

def capture():
    """Current evaluated pose (constraints included) -> {bone: [loc, quat, scale]} in local (basis) space."""
    r = rig(); bpy.context.view_layer.update(); out = {}
    for b in _order():
        pb = r.pose.bones[b.name]; P = pb.matrix.copy(); R = b.matrix_local
        if b.parent:
            pp = r.pose.bones[b.parent.name].matrix; Rp = b.parent.matrix_local
            basis = R.inverted() @ Rp @ pp.inverted() @ P
        else:
            basis = R.inverted() @ P
        loc, rot, sca = basis.decompose()
        out[b.name] = [list(loc), list(rot), list(sca)]
    return {"bones": out, "rig_loc": list(r.location), "rig_rot": list(r.rotation_euler)}

def strip():
    r = rig()
    for pb in r.pose.bones:
        for c in list(pb.constraints): pb.constraints.remove(c)
        pb.rotation_mode = "QUATERNION"
    for o in list(bpy.data.objects):
        if o.name.startswith("IKT_"): bpy.data.objects.remove(o, do_unlink=True)

def apply(st, update=True):
    r = rig()
    for n, (l, q, s) in st["bones"].items():
        pb = r.pose.bones.get(n)
        if pb is None: continue
        pb.location = l; pb.rotation_quaternion = q; pb.scale = s
    r.location = st["rig_loc"]; r.rotation_euler = st["rig_rot"]
    if update: bpy.context.view_layer.update()

def blend(a, b, u):
    out = {}
    for n, (la, qa, sa) in a["bones"].items():
        lb, qb, sb = b["bones"][n]
        qa_, qb_ = Quaternion(qa), Quaternion(qb)
        if qa_.dot(qb_) < 0: qb_ = -qb_
        out[n] = [list(Vector(la).lerp(Vector(lb), u)), list(qa_.slerp(qb_, u)), list(Vector(sa).lerp(Vector(sb), u))]
    lerp = lambda x, y: [p + (q - p) * u for p, q in zip(x, y)]
    return {"bones": out, "rig_loc": lerp(a["rig_loc"], b["rig_loc"]), "rig_rot": lerp(a["rig_rot"], b["rig_rot"])}

def path(keys, u):
    """keys: [(t, state)] with t in [0, 1] ascending; piecewise slerp with smooth timing over the whole path."""
    s = u * u * (3 - 2 * u)
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        if s <= t1 or (t1 == keys[-1][0]):
            v = (s - t0) / (t1 - t0) if t1 > t0 else 1.0
            return blend(a, b, min(max(v, 0.0), 1.0))
    return keys[-1][1]

BREATH = dict(period=5.6, spine=1.1, neck=-1.3, clav=0.9)

def breathe(st, t, amount=1.0):
    """Slow breath: the chest lifts (upper spine extends), the neck counters it so the gaze stays put, shoulders rise
    a hair. Returns a new state."""
    b = 0.5 - 0.5 * math.cos(2 * math.pi * t / BREATH["period"])          # 0 exhaled .. 1 inhaled
    k = amount * b
    out = {"bones": dict(st["bones"]), "rig_loc": st["rig_loc"], "rig_rot": st["rig_rot"]}
    def rot(n, deg, axis=(1, 0, 0)):
        if n not in out["bones"]: return
        l, q, s = out["bones"][n]
        out["bones"][n] = [l, list(Quaternion(q) @ Quaternion(axis, math.radians(deg))), s]
    rot("spine02", BREATH["spine"] * k); rot("spine01", BREATH["spine"] * 0.6 * k)
    rot("neck01", BREATH["neck"] * k)
    for side in ("L", "R"): rot("clavicle." + side, BREATH["clav"] * k * (1 if side == "L" else -1), (0, 0, 1))
    return out

def lowest_body():
    dg = bpy.context.evaluated_depsgraph_get(); ob = bpy.data.objects[mhpose.skin()].evaluated_get(dg); me = ob.to_mesh()
    import numpy as np
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); ob.to_mesh_clear()
    M = np.array(ob.matrix_world); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return float(co[:, 2].min())

def settle(ground=True):
    """After a pose change: keep the lowest point on the floor (transitions), re-lay the hair, bra panel tint."""
    if ground:
        mz = lowest_body(); r = rig(); r.location.z -= mz; bpy.context.view_layer.update()

def hair(full=True):
    if mhpose.skin() != "Body":                         # the complete model: its ponytail is a bone chain
        import full_model
        full_model.on_pose(); return
    if full: mhlib.style_ponytail()
    mhlib.relay_bound_curves()
    import ai_body
    ai_body.panel_light(rig())

# ------------------------------------------------------------------ extra key poses for the film
def tree_mid():
    """Halfway into tree: standing on the right leg, left knee lifted in front, hands together at the heart."""
    mhpose.reset(); mhpose.drop_root(0.01)
    hipR = mhpose.wpos("upperleg01.R"); hipL = mhpose.wpos("upperleg01.L")
    standR = Vector((hipR.x + 0.02, hipR.y - 0.005, hipR.z - 0.92))
    mhpose.ik("leg.R", standR, (hipR.x, -0.6, 0.45)); mhpose.flat_foot("R", (-0.1, -1.0))
    ank = Vector((hipL.x + 0.05, hipL.y - 0.30, hipL.z - 0.42))
    mhpose.ik("leg.L", ank, (hipL.x + 0.15, hipL.y - 0.8, hipL.z + 0.1))
    _prayer()
    mhpose.ground()

def tree_arms_mid():
    """Tree legs, hands passing in front of the face on the way up (elbows open)."""
    mhpose.tree()
    shL = mhpose.wpos("upperarm01.L"); shR = mhpose.wpos("upperarm01.R"); hd = mhpose.wpos("head", "tail")
    hz = shL.z + 0.22; hy = hd.y - 0.32
    for c in ("arm.L", "arm.R"):
        bn = mhpose.LIMB[c][0]; pb = rig().pose.bones[bn]
        for k in list(pb.constraints): pb.constraints.remove(k)
    mhpose.ik("arm.L", (0.03, hy, hz), (shL.x + 0.6, shL.y + 0.1, shL.z + 0.1))
    mhpose.ik("arm.R", (-0.03, hy, hz), (shR.x - 0.6, shR.y + 0.1, shR.z + 0.1))
    mhpose.aim_hand("L", (0.012, hy - 0.02, hz + 0.2), (-1, 0, 0)); mhpose.aim_hand("R", (-0.012, hy - 0.02, hz + 0.2), (1, 0, 0))
    mhpose.ground()

def _prayer(z_off=-0.20, y_off=-0.20):
    """Hands pressed together in front of the chest (anjali mudra)."""
    chest = mhpose.wpos("spine01", "tail"); shL = mhpose.wpos("upperarm01.L"); shR = mhpose.wpos("upperarm01.R")
    hz = shL.z + z_off; hy = chest.y + y_off
    mhpose.ik("arm.L", (0.035, hy, hz), (shL.x + 0.5, shL.y + 0.1, shL.z - 0.2))
    mhpose.ik("arm.R", (-0.035, hy, hz), (shR.x - 0.5, shR.y + 0.1, shR.z - 0.2))
    mhpose.aim_hand("L", (0.012, hy - 0.02, hz + 0.2), (-1, 0, 0)); mhpose.aim_hand("R", (-0.012, hy - 0.02, hz + 0.2), (1, 0, 0))

def anjali():
    """Mountain pose with the palms together at the heart: the closing pose."""
    mhpose.reset()
    for s_, sg in (("L", 1), ("R", -1)):
        hp = mhpose.wpos("upperleg01." + s_)
        ank = Vector((hp.x * 0.85, hp.y - 0.005, hp.z - 0.90))
        mhpose.ik("leg." + s_, ank, (hp.x, hp.y - 0.6, hp.z - 0.4)); mhpose.flat_foot(s_, (sg * 0.12, -1.0))
    _prayer()
    mhpose.ground()

TRI_WIDE = {}

def triangle_wide():
    """Triangle on warrior II's stance, so neither foot slides in the transition: the pelvis shifts back over the
    gap and lowers until both legs are straight (as a student does when the front knee straightens)."""
    if not TRI_WIDE:                                   # warrior II's ankles (x, y): its feet stay planted
        mhpose.warrior2()
        TRI_WIDE["L"] = tuple(mhpose.wpos("foot.L"))[:2]; TRI_WIDE["R"] = tuple(mhpose.wpos("foot.R"))[:2]
    T = mhpose.TRIANGLE
    mhpose.reset()
    mhpose.set_dirs({"spine05": (0.62, 0, 0.78), "spine04": (0.86, 0, 0.51), "spine03": (0.95, 0, 0.30),
                     "spine02": (0.98, 0, 0.18), "spine01": (0.99, 0, 0.12),
                     "neck01": (0.99, -0.05, 0.12), "neck02": (0.99, -0.05, 0.12), "neck03": (0.99, -0.05, 0.12), "head": T["head"]},
                    mhpose._pelvis_tilt((0.62, 0, 0.78), T["pelvis"]))
    b = rig().data.bones
    reach = {s: 0.992 * sum((b[n + s].tail_local - b[n + s].head_local).length
                            for n in ("upperleg01.", "upperleg02.", "lowerleg01.", "lowerleg02.")) for s in "LR"}
    hL = mhpose.wpos("upperleg01.L"); hR = mhpose.wpos("upperleg01.R")
    aL = Vector((TRI_WIDE["L"][0], TRI_WIDE["L"][1], 0.075)); aR = Vector((TRI_WIDE["R"][0], TRI_WIDE["R"][1], 0.075))
    dxL, dxR = aL.x - hL.x, aR.x - hR.x; eL, eR = (aL.y - hL.y) ** 2, (aR.y - hR.y) ** 2
    sx = (dxL ** 2 - dxR ** 2 + eL - eR - reach["L"] ** 2 + reach["R"] ** 2) / (2 * (dxL - dxR))
    hz = aL.z + math.sqrt(max(reach["L"] ** 2 - (dxL - sx) ** 2 - eL, 0.0))
    pr = rig().pose.bones["root"]
    pr.matrix = Matrix.Translation((sx, 0, hz - hL.z)) @ pr.matrix; bpy.context.view_layer.update()
    print("TRI_WIDE shift %.3f drop %.3f" % (sx, hL.z - hz))
    mhpose.ik("leg.L", aL, (aL.x * 0.6, -0.8, 0.45)); mhpose.flat_foot("L", (1.0, -0.1))
    mhpose.ik("leg.R", aR, (aR.x * 0.6, -0.8, 0.45)); mhpose.flat_foot("R", mhpose.BACK_FOOT)
    shL = mhpose.wpos("upperarm01.L"); shR = mhpose.wpos("upperarm01.R")
    kn = mhpose.wpos("lowerleg01.L"); an = mhpose.wpos("foot.L"); lo_t, hi_t = T["shin"]
    t = min(max((shL.x - an.x) / (kn.x - an.x), lo_t), hi_t); c = an + (kn - an) * t
    fy = mhpose._front_y(c.x, c.z); lo = Vector((c.x, (fy if fy is not None else c.y - 0.05) - T["palm"], c.z))
    mhpose.ik("arm.L", lo, (shL.x, shL.y + 0.4, shL.z))
    mhpose.ik("arm.R", (shR.x, shR.y - 0.02, shR.z + 0.50), (shR.x, shR.y + 0.4, shR.z + 0.2))
    mhpose.aim_hand("R", (shR.x, shR.y - 0.02, shR.z + 0.8), (0, -1, 0))
    mhpose.aim_hand("L", lo + (an - kn).normalized() * 0.2, (0, 1, 0))
    mhpose.relax_hands(0.0, 0.0)
    for f in range(2, 6):
        for j, deg in ((1, 10), (2, 25), (3, 15)):
            pb = rig().pose.bones.get("finger%d-%d.L" % (f, j))
            if pb is not None: pb.rotation_euler.x = mhpose._CURL_SIGN.get(pb.name, 1.0) * math.radians(deg)
    bpy.context.view_layer.update()
    mhpose.twist("head", (0.95, 0, 0.3), T["look"])
    mhpose.ground()

def capture_all(names, path_out):
    """Build each pose with its function and capture it, checking the round trip (captured basis, no constraints,
    must put every bone head where the constrained pose had it)."""
    states = {}; modes = {pb.name: pb.rotation_mode for pb in rig().pose.bones}
    for n in names:
        fn = globals().get(n) or mhpose.POSES[n]
        fn(); st = capture()
        ref = {b.name: (rig().matrix_world @ rig().pose.bones[b.name].head).copy() for b in rig().data.bones}
        strip(); apply(st)
        err = max((rig().matrix_world @ rig().pose.bones[k].head - v).length for k, v in ref.items())
        print("CAPTURE", n, "roundtrip err mm %.3f" % (err * 1000), flush=True)
        for pb in rig().pose.bones: pb.rotation_mode = modes[pb.name]      # the pose functions use Euler fingers
        states[n] = st
    json.dump(states, open(path_out, "w"))
    return states
