"""Pose the MakeHuman rig: directed spine/head, IK limbs with pole targets, oriented hands/feet."""
import bpy, math
from mathutils import Vector, Matrix, Quaternion

def rig(): return bpy.data.objects["Rig"]

def skin():
    """The mesh the poses are measured on: the complete model's low copy (full_model.py) or the assembled body."""
    return "HeroLow" if rig().get("model") == "Hero" and "HeroLow" in bpy.data.objects else "Body"

def _rest_curl():
    """The rest pose's own finger curl: the complete model was rigged with relax_hands(1.0) fingers."""
    if skin() == "Body": return 0.0, 0.0
    import full_model
    return full_model.REST_CURL, 0.5 * full_model.REST_CURL

def reset():
    r = rig()
    for pb in r.pose.bones:
        for c in list(pb.constraints): pb.constraints.remove(c)
        pb.matrix_basis = Matrix.Identity(4)
    for o in list(bpy.data.objects):
        if o.name.startswith("IKT_"): bpy.data.objects.remove(o, do_unlink=True)
    r.location = (0, 0, r.get("base_z", 0.0))
    bpy.context.view_layer.update()
    if SMILE_ON and skin() == "Body": smile()   # the complete model's face is sculpted with its smile

SMILE = {  # closed-mouth smile at full strength. bone: (dx outward, dy back, dz up) in metres, mirrored for .R
    "oris03": (0.0035, 0.0030, 0.0072),         # upper-lip corner
    "oris07": (0.0035, 0.0030, 0.0072),         # lower-lip corner moves with it: lips stay sealed
    "levator05": (0.0030, 0.0020, 0.0060),      # corner / nasolabial fold
    "risorius03": (0.0020, 0.0015, 0.0050),     # cheek lifts
    "risorius02": (0.0010, -0.0012, 0.0045),    # the apple of the cheek rises and comes forward: without it the smile
    "levator03": (0.0015, 0.0, 0.0040),         # stays in the lips and looks stuck on
    "levator04": (0.0025, 0.0010, 0.0055),
}
EYES = {    # soft, friendly eyes (always on): orbicularis03 = upper lid, orbicularis04 = lower lid
    "orbicularis03": (0.0, 0.0, -0.0003),       # upper lid just touches the top of the iris (no staring, not sleepy)
    "orbicularis04": (0.0, 0.0, 0.0009),        # lower lid lifts a touch (smiling eyes)
}
SMILE_AMOUNT = 0.55                             # a slight, closed-mouth smile

SMILE_ON = True

def smile(amount=None, jaw_deg=0.0):
    """Expression: a slight closed-mouth smile plus soft eyelids. Lip seal and jaw close are calibrated
    for SMILE_AMOUNT by calibrate_lip_seal() and stored on the rig."""
    r = rig(); amount = SMILE_AMOUNT if amount is None else amount
    for table, k in ((SMILE, amount), (EYES, 1.0)):
        for b, (dx, dy, dz) in table.items():
            for side, sg in (("L", 1), ("R", -1)):
                pb = r.pose.bones.get(b + "." + side)
                if pb is None: continue
                pb.matrix = Matrix.Translation(Vector((sg * dx, dy, dz)) * k) @ pb.matrix
    pb = r.pose.bones["jaw"]; h = pb.head.copy()
    pb.matrix = Matrix.Translation(h) @ Matrix.Rotation(math.radians(jaw_deg * amount - r.get("jaw_close", JAW_CLOSE)), 4, "X") @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()
    seal = tuple(r["lip_seal"]) if "lip_seal" in r else LIP_SEAL
    if seal is not None:
        for b, dz in (("oris01", seal[0]), ("oris05", seal[1])):
            pb = r.pose.bones[b]; pb.matrix = Matrix.Translation(Vector((0, 0, dz))) @ pb.matrix
        bpy.context.view_layer.update()

LIP_SEAL = None          # (oris01 dz, oris05 dz) found once per build by calibrate_lip_seal()
JAW_CLOSE = 0.0         # degrees the jaw closes so the lips meet (found by calibrate_lip_seal)
THUMB_IN = 15.0             # relaxed hands: the thumb turned in toward the index finger by this much (deg)
TREE_FINGERS = -0.5            # tree pose: relax_hands' curl for the palms pressed together overhead (the grafted hand's
                               # own curl: at 0.25 its fingers bent off the palm's plane, the hands met at the fingertips)
TREE_TOGETHER = 2.5            # ... and its `together` (1: the rest pose's spread, a fan seen from the side)
TREE_SOLE = (0.12, 0.28)    # tree pose: the raised foot's ankle, (x in from the standing hip, z up from its knee)
TREE_POLE = (0.7, 0.15, 0.50)   # ... and the point its knee bends towards (world). (At z 0.29 the thigh stood level, the
                            # shin hidden behind it and the foot hanging from the groin like a spike; at y -0.25, in
                            # front, the knee dropped forward toward the camera instead of opening to the side)

def _lip_midline(body):
    """Rest-mesh indices of the upper- and lower-lip midline vertices nearest the lip contact line."""
    r = rig()
    up = r.data.bones["oris05"].tail_local; lo = r.data.bones["oris01"].tail_local
    zc = (up.z + lo.z) / 2
    mid = [v for v in body.data.vertices if abs(v.co.x) < 0.0025 and abs(v.co.z - zc) < 0.016 and v.co.y < up.y + 0.006]
    front = sorted(mid, key=lambda v: v.co.y)[:40]
    upper = min((v for v in front if v.co.z >= zc), key=lambda v: v.co.z, default=None)
    lower = max((v for v in front if v.co.z < zc), key=lambda v: v.co.z, default=None)
    return upper.index, lower.index

def _teeth_shown():
    """Rays from the front over the mouth whose first hit is a tooth or the tongue (0 = lips sealed)."""
    from mathutils.bvhtree import BVHTree
    import bmesh
    r = rig(); dg = bpy.context.evaluated_depsgraph_get(); trees = {}
    for n in ("Body", "Teeth", "Tongue"):
        o = bpy.data.objects.get(n)
        if o is None: continue
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        bm = bmesh.new(); bm.from_mesh(me); bm.transform(oe.matrix_world); trees[n] = BVHTree.FromBMesh(bm); bm.free(); oe.to_mesh_clear()
    c3 = r.matrix_world @ r.pose.bones["oris03.L"].tail; c3r = r.matrix_world @ r.pose.bones["oris03.R"].tail
    up = r.matrix_world @ r.pose.bones["oris05"].tail; lo = r.matrix_world @ r.pose.bones["oris01"].tail
    xs = [c3r.x + (c3.x - c3r.x) * k / 12.0 for k in range(13)]
    z0, z1 = min(up.z, lo.z, c3.z) - 0.006, max(up.z, lo.z, c3.z) + 0.006
    shown = 0
    for x in xs:
        for k in range(21):
            z = z0 + (z1 - z0) * k / 20.0
            hits = {n: t.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0))) for n, t in trees.items()}
            hits = {n: h[3] for n, h in hits.items() if h[0] is not None}
            if hits and min(hits, key=hits.get) != "Body": shown += 1
    return shown

def calibrate_lip_seal():
    """Lower-lip centre must rise as much as the upper-lip centre does when the corners lift (lips stay closed)."""
    global LIP_SEAL, SMILE_ON
    body = bpy.data.objects["Body"]; r = rig()
    keep = [(m, m.show_viewport) for o in (body, bpy.data.objects.get("Teeth"), bpy.data.objects.get("Tongue")) if o
            for m in o.modifiers if m.type in ("MASK", "SUBSURF", "CORRECTIVE_SMOOTH")]
    for m, _ in keep: m.show_viewport = False                 # vertex indices stay the rest-mesh ones
    iu, il = _lip_midline(body)
    def lip_z():
        dg = bpy.context.evaluated_depsgraph_get(); me = body.evaluated_get(dg).data
        return me.vertices[iu].co.z, me.vertices[il].co.z
    for k in ("jaw_close", "lip_seal"):
        if k in r: del r[k]
    LIP_SEAL = (0.0, 0.0); old = SMILE_ON
    SMILE_ON = False; reset(); u0, l0 = lip_z()
    SMILE_ON = True; reset(); u1, l1 = lip_z()
    pb = r.pose.bones["oris01"]; pb.matrix = Matrix.Translation(Vector((0, 0, 0.001))) @ pb.matrix
    bpy.context.view_layer.update(); _, l2 = lip_z()
    gain = max((l2 - l1) / 0.001, 0.2)                        # lower-lip vertex motion per mm of bone motion
    need = (u1 - u0) - (l1 - l0)                              # how far the lower lip lags behind the upper
    LIP_SEAL = (need / gain, 0.0)
    # close the jaw just enough that no tooth is visible from the front (binary search, 0..5 deg)
    global JAW_CLOSE
    lo_a, hi_a = 0.0, 5.0
    JAW_CLOSE = 0.0; SMILE_ON = True; reset(); shown0 = _teeth_shown()
    if shown0:
        for _ in range(6):
            JAW_CLOSE = (lo_a + hi_a) / 2; reset()
            if _teeth_shown(): lo_a = JAW_CLOSE
            else: hi_a = JAW_CLOSE
        JAW_CLOSE = hi_a + 0.3
    r["jaw_close"] = JAW_CLOSE; r["lip_seal"] = list(LIP_SEAL)
    reset(); shown1 = _teeth_shown()
    for m, v in keep: m.show_viewport = v
    SMILE_ON = old; reset()
    return {"upper_rise_mm": round((u1 - u0) * 1000, 2), "lower_rise_mm": round((l1 - l0) * 1000, 2),
            "gain": round(gain, 2), "oris01_dz_mm": round(LIP_SEAL[0] * 1000, 2),
            "teeth_rays_before": shown0, "jaw_close_deg": round(JAW_CLOSE, 2), "teeth_rays_after": shown1}

def wpos(name, end="head"):
    r = rig(); pb = r.pose.bones[name]
    return r.matrix_world @ (pb.head if end == "head" else pb.tail)

def set_dirs(dirs, rots=None):
    """World directions for bones (y-axis). Others keep their pose relative to their parent. `rots`: bone -> world
    rotation (Quaternion) applied to it, and so to its children, before their directions."""
    r = rig(); arm = r.data; delta = {}; rots = rots or {}
    q = [b for b in arm.bones if b.parent is None]; seq = []
    while q:
        b = q.pop(0); seq.append(b); q.extend(b.children)
    for b in seq:
        pb = r.pose.bones[b.name]; rest = b.matrix_local
        if b.parent:
            pd = delta[b.parent.name]; head = pd @ rest.translation; Rp = pd.to_quaternion()
        else:
            head = rest.translation.copy(); Rp = Quaternion()
        R = Rp
        if b.name in rots: R = rots[b.name] @ R
        if b.name in dirs:
            cur = Rp @ (rest.to_3x3() @ Vector((0, 1, 0))).normalized()
            R = cur.rotation_difference(Vector(dirs[b.name]).normalized()) @ Rp
        new = Matrix.Translation(head) @ R.to_matrix().to_4x4() @ rest.to_3x3().to_4x4()
        pb.matrix = new; bpy.context.view_layer.update()
        delta[b.name] = new @ rest.inverted()

def twist(bone, axis_world, deg):
    """Rotate a posed bone (and its children) about a world axis through its head."""
    r = rig(); pb = r.pose.bones[bone]
    h = pb.head.copy()
    R = Matrix.Rotation(math.radians(deg), 4, Vector(axis_world).normalized())
    pb.matrix = Matrix.Translation(h) @ R @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()

def _empty(name, loc):
    e = bpy.data.objects.new("IKT_" + name, None); bpy.context.scene.collection.objects.link(e)
    e.location = loc; e.empty_display_size = 0.03
    return e

LIMB = {"arm.L": ("lowerarm02.L", 4), "arm.R": ("lowerarm02.R", 4), "leg.L": ("lowerleg02.L", 4), "leg.R": ("lowerleg02.R", 4)}
MID = {"arm.L": "lowerarm01.L", "arm.R": "lowerarm01.R", "leg.L": "lowerleg01.L", "leg.R": "lowerleg01.R"}

def ik(limb, target, pole, want_mid=None):
    """IK to `target`; the elbow/knee bends toward `pole`. If `want_mid` is given, the pole angle is chosen
    so the elbow/knee lands closest to it (bone rolls differ, so the right angle is searched in 15 deg steps)."""
    r = rig(); bone, chain = LIMB[limb]
    # the "02" bones are twist segments inside the thigh/shin/upper arm/forearm: they must not bend,
    # otherwise the IK folds the limb in the middle and it looks like an extra joint
    side = limb[-1]
    for tb in ({"arm": ("upperarm02", "lowerarm02"), "leg": ("upperleg02", "lowerleg02")}[limb[:3]]):
        pbt = r.pose.bones[tb + "." + side]
        pbt.lock_ik_x = pbt.lock_ik_y = pbt.lock_ik_z = True
    t = _empty(limb, target); p = _empty(limb + "_pole", pole)
    c = r.pose.bones[bone].constraints.new("IK"); c.target = t; c.chain_count = chain
    c.pole_target = p; c.use_tail = True
    ref = Vector(want_mid) if want_mid is not None else Vector(pole)
    best = None
    for ang in range(-180, 180, 15):
        c.pole_angle = math.radians(ang); bpy.context.view_layer.update()
        mid = wpos(MID[limb]); err = (mid - ref).length
        if best is None or err < best[0]: best = (err, ang)
    c.pole_angle = math.radians(best[1]); bpy.context.view_layer.update()
    return c

SHOULDER_SHARE = 0.15   # arms overhead: this share of the arm's lift from hanging turns the shoulder (shoulder01)

def lift_shoulder(side, target, share=SHOULDER_SHARE):
    """Part of an arm's lift toward `target` taken at the shoulder girdle, as the shoulder blade turns up when the arm
    rises overhead. (The complete model: the whole lift at the shoulder joint, ~160 degrees in downward dog, folded the
    armpit's skin down over the bra.) Call before the arm's ik()."""
    if skin() == "Body": return
    r = rig(); pb = r.pose.bones["shoulder01." + side]; j = wpos("upperarm01." + side)
    d0 = (wpos("lowerarm02." + side, "tail") - j).normalized(); d1 = (Vector(target) - j).normalized()
    axis = d0.cross(d1)
    if axis.length < 1e-6: return
    R = Matrix.Rotation(share * d0.angle(d1), 4, axis.normalized()); h = pb.head.copy()   # (rig rotation-free)
    pb.matrix = Matrix.Translation(h) @ R @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()

def aim(bone, point, up_point=None, up_axis="TRACK_Z"):
    r = rig(); pb = r.pose.bones[bone]
    e = _empty(bone + "_aim", point)
    c = pb.constraints.new("DAMPED_TRACK"); c.target = e; c.track_axis = "TRACK_Y"
    if up_point is not None:
        u = _empty(bone + "_up", up_point)
        c2 = pb.constraints.new("LOCKED_TRACK"); c2.target = u; c2.lock_axis = "LOCK_Y"; c2.track_axis = up_axis
    bpy.context.view_layer.update()

def palm_normal(side):
    """Direction the palm faces (out of the palm), from the hand's own joints: across the knuckles crossed with along the
    hand, signed so that it points the way the fingers curl."""
    w = wpos("wrist." + side); m = wpos("finger3-1." + side); i = wpos("finger2-1." + side); p = wpos("finger5-1." + side)
    tip = wpos("finger3-3." + side, "tail")
    along = (m - w).normalized(); n = along.cross((i - p).normalized()).normalized()
    curl = tip - (m + along * (tip - m).dot(along))
    return -n if curl.length > 1e-5 and n.dot(curl) < 0 else n

_PALM_AXIS = {}

def _palm_axis(side):
    """The wrist bone's local axis that points out of the palm. The left and right wrists are mirrored, so the same
    axis faces the palm on one hand and the back of the hand on the other: it has to be found per side."""
    if side not in _PALM_AXIS:                    # works in any pose: only the relation of palm and wrist axes matters
        r = rig(); fingers = [pb for pb in r.pose.bones if pb.name.startswith("finger")]
        saved = [(pb, pb.rotation_mode, tuple(pb.rotation_euler)) for pb in fingers]
        relax_hands(1.0)                          # the fingers must curl for palm_normal to know which side is the palm
        n = palm_normal(side); M = (r.matrix_world @ r.pose.bones["wrist." + side].matrix).to_3x3()
        best = max(((ax, sg) for ax in (0, 2) for sg in (1, -1)), key=lambda a: a[1] * M.col[a[0]].normalized().dot(n))
        _PALM_AXIS[side] = ("TRACK_" if best[1] > 0 else "TRACK_NEGATIVE_") + "XZ"[best[0] // 2]
        for pb, mode, rot in saved: pb.rotation_mode = mode; pb.rotation_euler = rot
        bpy.context.view_layer.update()
    return _PALM_AXIS[side]

FOREARM_TWIST_SHARE = 0.65   # share of the hand's turn taken by the forearm (pronation/supination happens along the forearm)

def aim_hand(side, finger_point, palm_dir):
    """Point the fingers toward finger_point and turn the palm to face palm_dir (a world direction).
    Most of the turn about the hand's long axis is passed to the forearm's twist bone: at the wrist alone, a 90 degree
    turn pinches the skin like a candy wrapper."""
    w = wpos("wrist." + side)
    aim("wrist." + side, finger_point, up_point=w + Vector(palm_dir).normalized(), up_axis=_palm_axis(side))
    r = rig(); pw = r.pose.bones["wrist." + side]; pf = pw.parent
    t = (pf.matrix.inverted() @ pw.matrix).to_quaternion().to_swing_twist("Y")[1]
    if abs(t) > math.radians(10) and pf.name.startswith("lowerarm02"):
        pf.matrix = pf.matrix @ Matrix.Rotation(t * FOREARM_TWIST_SHARE, 4, "Y")   # its tail (the wrist) stays put: IK unchanged
        bpy.context.view_layer.update()

def flat_hand(side, passes=2):
    """A hand flat on the floor: turned about the wrist joint until the heel of the palm and the pads under the index
    and little fingers' knuckles are level (lowest points of the grafted mesh near each). Aimed by its bones alone, the
    palm stood on its heel with the little finger's side 1-2 cm up."""
    import numpy as np
    if "HeroArms" not in bpy.data.objects: return
    r = rig(); pb = r.pose.bones["wrist." + side]
    for _ in range(passes):
        P = _points("HeroArms"); h, t = wpos("wrist." + side), wpos("wrist." + side, "tail")
        pts = []
        for c in (h + (t - h) * 0.35, wpos("finger2-1." + side), wpos("finger5-1." + side)):
            m = np.linalg.norm(P - np.array(c), axis=1) < 0.025
            if not m.any(): return
            pts.append(Vector(P[m][np.argmin(P[m, 2])]))
        n = (pts[1] - pts[0]).cross(pts[2] - pts[0]).normalized()
        if n.z < 0: n = -n
        R = n.rotation_difference(Vector((0, 0, 1))).to_matrix()
        for c in pb.constraints:                  # the hand is aimed (aim_hand): its targets turn about the wrist
            if getattr(c, "target", None) is not None: c.target.location = h + R @ (c.target.location - h)
        bpy.context.view_layer.update()

def _arm_side(P, side):
    """The points of the grafted arms' posed mesh P (vertex order, viewport: no subdivision) on one side's arm, by the
    rest mesh's x (hands pressed together, either hand's surface lies within reach of the other's bones)."""
    import numpy as np
    me = bpy.data.objects["HeroArms"].data; X = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", X)
    return P[(X[0::3] > 0) == (side == "L")] if len(X) // 3 == len(P) else P

def _finger_points(P, side, fingers=range(2, 6), rad=0.012):
    """The points of P (n, 3) within `rad` of the given fingers' bones (index to little finger by default)."""
    import numpy as np
    near = np.zeros(len(P), bool)
    for f in fingers:
        for j in (1, 2, 3):
            n = "finger%d-%d.%s" % (f, j, side); a, b = np.array(wpos(n)), np.array(wpos(n, "tail")); d = b - a
            u = np.clip(((P - a) @ d) / max(d @ d, 1e-12), 0, 1)
            near |= np.linalg.norm(P - (a + u[:, None] * d), axis=1) < rad
    return P[near]

def press_palms(passes=5):
    """Prayer hands: each hand turned about its wrist until its fingers' plane (index to little finger, the grafted
    mesh's least spread) faces the other hand, and moved sideways until those fingers meet at the midline; the thumbs
    turned out to meet there too. Aimed by their bones alone, tree's hands met at a 17 degree slant with fingertips and
    thumbs 3 cm into the other hand."""
    import numpy as np
    if "HeroArms" not in bpy.data.objects: return
    r = rig()
    def targets(s_, bones):
        return [t for b in bones for con in r.pose.bones[b].constraints
                for t in (getattr(con, "target", None), getattr(con, "pole_target", None)) if t is not None]
    inner = lambda Q, sg: Q[:, 0].min() if sg > 0 else Q[:, 0].max()
    for _ in range(passes):
        P = _points("HeroArms")
        for s_, sg in (("L", 1), ("R", -1)):                # turn: the fingers' plane square to x (rolled and leaning
                                                            # in, they crossed)
            Q = _finger_points(_arm_side(P, s_), s_); _, _, Vt = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
            n = Vector(Vt[2]); n = n if n.x * sg < 0 else -n; h = wpos("wrist." + s_)
            R = n.rotation_difference(Vector((-sg, 0, 0))).to_matrix()
            for t in targets(s_, ("wrist." + s_,)): t.location = h + R @ (t.location - h)
        bpy.context.view_layer.update(); P = _points("HeroArms")
        for s_, sg in (("L", 1), ("R", -1)):                # move: the fingers to the midline (aim and IK targets)
            d = Vector((sg * 0.001 - inner(_finger_points(_arm_side(P, s_), s_), sg), 0, 0))
            for t in targets(s_, ("wrist." + s_, LIMB["arm." + s_][0])): t.location += d
        bpy.context.view_layer.update()
    for _ in range(4):                                      # the thumbs side by side (they crossed 3 cm into the other
        P = _points("HeroArms")                             # hand): each turned out at its base
        for s_, sg in (("L", 1), ("R", -1)):
            d = sg * 0.001 - inner(_finger_points(_arm_side(P, s_), s_, fingers=(1,), rad=0.011), sg)
            if sg * d <= 0: continue
            pb = r.pose.bones["finger1-1." + s_]; h = wpos("finger1-1." + s_); tip = wpos("finger1-3." + s_, "tail")
            want = h + (tip + Vector((d, 0, 0)) - h).normalized() * (tip - h).length
            M = (tip - h).rotation_difference(want - h).to_matrix().to_4x4(); hl = pb.head.copy()
            pb.matrix = Matrix.Translation(hl) @ M @ Matrix.Translation(-hl) @ pb.matrix   # (rig rotation-free)
        bpy.context.view_layer.update()

def level_thumb(side):
    """A hand flat on the floor: the thumb, which in the rest pose points down from the palm (6 cm below the knuckles
    with the palm down: the hand stood on its tip), turned at its base to end level with the middle fingertip."""
    r = rig(); pb = r.pose.bones["finger1-1." + side]; h = wpos("finger1-1." + side)
    tip = wpos("finger1-3." + side, "tail"); want = tip.copy(); want.z = wpos("finger3-3." + side, "tail").z
    want = h + (want - h).normalized() * (tip - h).length
    R = (tip - h).rotation_difference(want - h).to_matrix().to_4x4(); hl = pb.head.copy()
    pb.matrix = Matrix.Translation(hl) @ R @ Matrix.Translation(-hl) @ pb.matrix   # (rig rotation-free: world = rig axes)
    bpy.context.view_layer.update()

def flat_foot(side, heading=None, toe_up_deg=0.0):
    """Plant a foot: keep the foot bone's rest pitch (sole flat on the floor), turn it to `heading` (x, y)."""
    r = rig(); b = r.data.bones["foot." + side]
    rest = (r.matrix_world.to_3x3() @ (b.tail_local - b.head_local)).normalized()
    hz = Vector((rest.x, rest.y, 0)); pitch = math.atan2(-rest.z, hz.length)
    h = Vector((heading[0], heading[1], 0)).normalized() if heading else hz.normalized()
    pitch -= math.radians(toe_up_deg)
    d = (h * math.cos(pitch) + Vector((0, 0, -math.sin(pitch)))).normalized()
    a = wpos("foot." + side)
    # which local axis of the foot bone points up (top of the foot) in the rest pose -> keep it up (sole flat)
    M = (r.matrix_world @ b.matrix_local).to_3x3()
    cand = {"TRACK_X": M.col[0], "TRACK_NEGATIVE_X": -M.col[0], "TRACK_Z": M.col[2], "TRACK_NEGATIVE_Z": -M.col[2]}
    up_axis = max(cand, key=lambda k: cand[k].z)
    aim("foot." + side, a + d * 0.2, up_point=a + Vector((0, 0, 1.0)), up_axis=up_axis)

_CURL_SIGN = {}

FINGER_BASE = ((1, 12.0), (2, 18.0), (3, 14.0))   # relax_hands(1): each joint's flexion (deg), x(1 + 0.12 (finger - 2))

def nominal_flex(curl, thumb):
    """Each finger joint's flexion (deg) under relax_hands(curl, thumb), by bone; the thumb's first joint is left out (it
    also turns about other axes)."""
    return {"finger%d-%d.%s" % (f, j, s): base * (1.0 + 0.12 * (f - 2)) * (thumb if f == 1 else curl)
            for s in ("L", "R") for f in range(1, 6) for j, base in FINGER_BASE if (f, j) != (1, 1)}

def _flex(n):
    """The rest pose's own flexion of finger joint `n` (deg), or None (the assembled body's fingers rest straight)."""
    if skin() == "Body": return None
    v = rig().get("rest_flex", {}).get(n)
    return None if v is None else float(v)

def curl_finger(n, deg):
    """Finger joint `n` flexed `deg` toward the palm (absolute: the rest pose's own curl taken off). Its sign must be
    known (relax_hands() finds it)."""
    pb = rig().pose.bones.get(n)
    if pb is not None: pb.rotation_euler.x = _CURL_SIGN.get(n, 1.0) * math.radians(deg - (_flex(n) or 0.0))

def relax_hands(curl=1.0, thumb=0.5, together=None):
    """Natural relaxed fingers: each finger joint flexes toward the palm (sign found per bone once), `curl` times the
    nominal angles (the thumb: `thumb` times); fingers drawn together and the thumb in as at `together` (default: as
    at `curl`, at most 1; straightened past 0 the fingers fan out further than at rest, past 1 they close further)."""
    if together is None: together = min(1.0, curl)
    r = rig(); c0, t0 = _rest_curl()
    for side in ("L", "R"):
        for f in range(1, 6):
            for j, base in FINGER_BASE:
                n = "finger%d-%d.%s" % (f, j, side)
                if n not in r.pose.bones: continue
                pb = r.pose.bones[n]; pb.rotation_mode = "XYZ"
                k = base * (1.0 + 0.12 * (f - 2)); rf = None if (f, j) == (1, 1) else _flex(n)
                if rf is None: ang = math.radians(k * ((thumb - t0) if f == 1 else (curl - c0)))
                else: ang = math.radians(k * (thumb if f == 1 else curl) - rf)      # the model's own rest curl off
                if n not in _CURL_SIGN:
                    # palm side = toward the middle of the hand's own palm normal: test which sign closes the hand
                    tip0 = r.matrix_world @ pb.tail
                    wrist = wpos("wrist." + side)
                    pb.rotation_euler.x = math.radians(20); bpy.context.view_layer.update()
                    d_pos = (r.matrix_world @ pb.tail - wrist).length
                    pb.rotation_euler.x = math.radians(-20); bpy.context.view_layer.update()
                    d_neg = (r.matrix_world @ pb.tail - wrist).length
                    pb.rotation_euler.x = 0.0
                    # flexion brings the fingertip closer to the wrist when the whole chain curls; decide on the proximal bone
                    _CURL_SIGN[n] = 1.0 if d_pos < d_neg else -1.0
                pb.rotation_euler.x = _CURL_SIGN[n] * ang
    # fingers together: the rest pose has them fanned out, which reads as a tense, clawed hand when the arm hangs
    for side in ("L", "R"):
        mid = r.pose.bones.get("finger3-3." + side)
        for f, deg in ((2, 5.0), (4, 5.0), (5, 10.0)):
            pb = r.pose.bones.get("finger%d-1.%s" % (f, side)); tip = r.pose.bones.get("finger%d-3.%s" % (f, side))
            if pb is None or tip is None or mid is None: continue
            key = pb.name + ":z"
            if key not in _CURL_SIGN:
                def gap(a):
                    pb.rotation_euler.z = math.radians(a); bpy.context.view_layer.update()
                    return (tip.tail - mid.tail).length
                _CURL_SIGN[key] = 1.0 if gap(8) < gap(-8) else -1.0
            pb.rotation_euler.z = _CURL_SIGN[key] * math.radians(deg) * (together - min(1.0, c0))
    # the thumb in by the index finger: in the rest pose it stands well off it, and the hanging hand read as a claw
    for side in ("L", "R"):
        pb = r.pose.bones.get("finger1-1." + side); tip = r.pose.bones.get("finger1-3." + side)
        idx = r.pose.bones.get("finger2-2." + side)
        if pb is None or tip is None or idx is None: continue
        key = pb.name + ":in"
        if key not in _CURL_SIGN:
            def gap(ax, a):
                old = getattr(pb.rotation_euler, ax); setattr(pb.rotation_euler, ax, math.radians(a))
                bpy.context.view_layer.update(); d = (tip.tail - idx.head).length
                setattr(pb.rotation_euler, ax, old); return d
            _CURL_SIGN[key] = min(((ax, sg) for ax in "yz" for sg in (1.0, -1.0)), key=lambda t: gap(t[0], 10 * t[1]))
        ax, sg = _CURL_SIGN[key]; setattr(pb.rotation_euler, ax, sg * math.radians(THUMB_IN) * (together - min(1.0, c0)))
    bpy.context.view_layer.update()

def _points(name):
    import numpy as np
    dg = bpy.context.evaluated_depsgraph_get(); ob = bpy.data.objects[name].evaluated_get(dg); me = ob.to_mesh()
    P = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    M = ob.matrix_world; P = P @ np.array(M.to_3x3()).T + np.array(M.translation); ob.to_mesh_clear()
    if name == "HeroLow" and "HeroArms" in bpy.data.objects:      # the low copy's arms are masked: the grafted ones
        P = np.r_[P, _points("HeroArms")]
    return P

def ground():
    r = rig(); bpy.context.view_layer.update()
    mz = float(_points(skin())[:, 2].min())
    r.location.z -= mz
    for o in bpy.data.objects:
        if o.name.startswith("IKT_"): o.location.z -= mz
    bpy.context.view_layer.update()
    if skin() != "Body":
        import full_model
        full_model.on_pose()                # the ponytail hangs for this pose
        return mz
    import mhlib
    mhlib.style_ponytail()                 # every pose ends here: let the ponytail hang for this pose
    mhlib.relay_bound_curves()             # and lay the hair bound to the AI head's surface onto it
    import ai_body
    ai_body.panel_light(r)                 # the bra panel's colour for how the arms lie over it
    return mz

def lowest(names=None):
    return {n: float(_points(n)[:, 2].min()) for n in (names or (skin(),))}

def drop_root(dz):
    r = rig(); pb = r.pose.bones["root"]
    pb.matrix = Matrix.Translation((0, 0, -dz)) @ pb.matrix; bpy.context.view_layer.update()

# ------------------------------------------------------------------ poses
def mountain():
    reset(); ground()

def tree():
    reset()
    drop_root(0.01)
    set_dirs({"root": (0.0, -1, 0.0)})
    hipR = wpos("upperleg01.R"); hipL = wpos("upperleg01.L")
    standR = Vector((hipR.x + 0.02, hipR.y - 0.005, hipR.z - 0.92))          # beyond reach -> straight standing leg
    ik("leg.R", standR, (hipR.x, -0.6, 0.45))
    flat_foot("R", (-0.1, -1.0))
    # left foot sole on the inner right thigh, knee open to the side
    kneeR = wpos("lowerleg01.R")
    # the ankle high on the inner right thigh (heel by the groin, toes well above the knee: at knee + 0.17, and on the
    # thigh's surface, the foot sank into the thigh and its toes showed at the knee, the placement teachers warn against)
    sole = Vector((hipR.x + TREE_SOLE[0], -0.03, kneeR.z + TREE_SOLE[1]))
    ik("leg.L", sole, TREE_POLE)
    # toes down, the sole turned to the thigh: the top of the foot faces out (+x). The ankle sits a foot's depth off
    # the thigh (with the ankle on its surface the foot went into the thigh, heel and toes poking out by the knee)
    r_ = rig(); b = r_.data.bones["foot.L"]; M = (r_.matrix_world @ b.matrix_local).to_3x3()
    cand = {"TRACK_X": M.col[0], "TRACK_NEGATIVE_X": -M.col[0], "TRACK_Z": M.col[2], "TRACK_NEGATIVE_Z": -M.col[2]}
    aim("foot.L", (sole.x - 0.01, sole.y - 0.02, sole.z - 0.15), up_point=sole + Vector((0.3, 0, 0)),
        up_axis=max(cand, key=lambda k: cand[k].z))
    shL = wpos("upperarm01.L"); shR = wpos("upperarm01.R")
    top = max(shL.z, shR.z) + 0.43
    lift_shoulder("L", (0.022, -0.03, top)); lift_shoulder("R", (-0.022, -0.03, top))
    ik("arm.L", (0.022, -0.03, top), (0.55, 0.05, shL.z + 0.25))
    ik("arm.R", (-0.022, -0.03, top), (-0.55, 0.05, shR.z + 0.25))
    aim_hand("L", (0.022, -0.03, top + 0.2), (-1, 0, 0)); aim_hand("R", (-0.022, -0.03, top + 0.2), (1, 0, 0))   # palms together
    relax_hands(TREE_FINGERS, TREE_FINGERS, TREE_TOGETHER)   # straight, side by side (the rest pose's curl read as
                                                                 # fists, its spread as a fan)
    press_palms()
    ground()

def warrior2():
    reset()
    drop = 0.36; drop_root(drop)
    hipL = wpos("upperleg01.L"); hipR = wpos("upperleg01.R")
    ankleL = Vector((hipL.x + 0.42, -0.02, 0.075)); ankleR = _within_reach("R", Vector((hipR.x - 0.72, 0.0, 0.075)))
    ik("leg.L", ankleL, (ankleL.x + 0.35, ankleL.y - 0.05, 0.55), want_mid=(ankleL.x, ankleL.y - 0.01, ankleL.z + 0.43))   # knee over the front foot, bending sideways
    flat_foot("L", (1.0, -0.05))
    ik("leg.R", ankleR, (ankleR.x * 0.5, -0.8, 0.45))
    flat_foot("R", BACK_FOOT)
    shL = wpos("upperarm01.L"); shR = wpos("upperarm01.R")
    ik("arm.L", (shL.x + 0.62, shL.y, shL.z + 0.01), (shL.x + 0.25, shL.y + 0.3, shL.z - 0.1))
    ik("arm.R", (shR.x - 0.62, shR.y, shR.z + 0.01), (shR.x - 0.25, shR.y + 0.3, shR.z - 0.1))
    aim_hand("L", (shL.x + 0.9, shL.y, shL.z), (0, 0, -1)); aim_hand("R", (shR.x - 0.9, shR.y, shR.z), (0, 0, -1))   # palms down
    relax_hands(*WARRIOR2_FINGERS)         # long, straight fingers (the rest pose's read as mittens at the arm's end)
    for s_ in ("L", "R"): level_thumb(s_)  # palms down: the rest pose's thumb hung 45 degrees under the hand (a crab's claw)
    twist("neck01", (0, 0, 1), 35); twist("head", (0, 0, 1), 30)   # gaze over the front (left) hand
    ground()

def downdog():
    best = None
    def gap(tilt):
        reset(); _downdog(tilt)
        P = _points(skin())
        hand = float(P[P[:, 1] < -0.45, 2].min()); foot = float(P[P[:, 1] > 0.15, 2].min())
        return abs(hand - foot), tilt
    for tilt in range(34, 62, 2): best = min(best or (1e9, 0), gap(tilt))
    for d in (-1.5, -1.0, -0.5, 0.5, 1.0, 1.5): best = min(best, gap(best[1] + d))   # 2 degrees left the hands ~7 mm
    reset(); _downdog(best[1]); ground()                                            # off the floor
    return best

def _downdog(tilt):
    a = math.radians(tilt)
    spine = (0, -math.cos(a), -math.sin(a))
    along = lambda deg: (0, -math.cos(a + math.radians(deg)), -math.sin(a + math.radians(deg)))
    n1, n2, n3, hd = DOWNDOG["neck"]          # the neck and head in line with the arms: the head between them, the crown
    rots = _pelvis_tilt(spine, DOWNDOG["pelvis"])
    low = _lower_spine(spine, DOWNDOG["pelvis"]) if rots else spine    # the waist's share bends over two joints
    set_dirs({"spine05": low, "spine04": spine, "spine03": spine, "spine02": spine, "spine01": spine,     # to the floor
              "neck01": along(n1), "neck02": along(n2), "neck03": along(n3), "head": along(hd)}, rots)
    shL = wpos("upperarm01.L"); shR = wpos("upperarm01.R"); hipL = wpos("upperleg01.L"); hipR = wpos("upperleg01.R")
    arm_dir = Vector(spine).normalized()
    reach = 0.56
    hL = shL + arm_dir * reach + Vector((0.03, 0, 0)); hR = shR + arm_dir * reach + Vector((-0.03, 0, 0))
    lift_shoulder("L", hL); lift_shoulder("R", hR)
    ik("arm.L", hL, (shL.x + 0.4, shL.y, shL.z + 0.3)); ik("arm.R", hR, (shR.x - 0.4, shR.y, shR.z + 0.3))
    lift = DOWNDOG["hand_lift"]                # palms flat on the floor, fingers forward (pointing down, the hands stood
    aim_hand("L", hL + Vector((0.03, -0.15, lift)), (0, 0, -1)); aim_hand("R", hR + Vector((-0.03, -0.15, lift)), (0, 0, -1))   # on their fingertips)
    relax_hands(DOWNDOG["fingers"], DOWNDOG["fingers"])   # and the rest pose's curled fingers straightened and spread
    for s_ in ("L", "R"): flat_hand(s_); level_thumb(s_)
    leg_dir = Vector((0, 0.40, -0.92)).normalized()
    fL = hipL + leg_dir * 0.86; fR = hipR + leg_dir * 0.86
    ik("leg.L", fL, (hipL.x, hipL.y - 0.6, hipL.z - 0.3)); ik("leg.R", fR, (hipR.x, hipR.y - 0.6, hipR.z - 0.3))
    flat_foot("L", (0.05, -1.0), -DOWNDOG["heel_lift"]); flat_foot("R", (-0.05, -1.0), -DOWNDOG["heel_lift"])   # heels to the floor

def _torso_turn(target):
    """The rotation taking the torso's rest axis (lower spine to neck) onto `target`. (spine05 itself leans back with
    the lumbar curve: its own direction is no measure of how far the torso turned.)"""
    bones = rig().data.bones; M = rig().matrix_world
    rest = (M @ bones["neck01"].head_local - M @ bones["spine05"].head_local).normalized()
    return rest.rotation_difference(Vector(target).normalized())

def _pelvis_tilt(spine, share):
    """The pelvis turned with the torso (the complete model only): `share` of the torso's turn goes to the root, so the
    hips flex at the hip joints. The assembled body's poses were tuned without it; on the complete model the torso
    folding over an upright pelvis tore the buttocks' cleft and the groin open."""
    if skin() == "Body" or not share: return None
    return {"root": Quaternion().slerp(_torso_turn(spine), share)}

def _lower_spine(spine, share):
    """spine05's direction halfway between the tilted pelvis and the torso line (its lumbar lean kept)."""
    b = rig().data.bones["spine05"]; rest = (rig().matrix_world.to_3x3() @ b.matrix_local.col[1].xyz).normalized()
    return tuple(Quaternion().slerp(_torso_turn(spine), share + (1 - share) / 2) @ rest)

DOWNDOG = dict(neck=(4.0, 8.0, 12.0, 16.0), hand_lift=0.02, heel_lift=0.0, fingers=-0.6, pelvis=0.6)
# neck: its bones' and the head's degrees past the spine's line; hand_lift: the point the hand aims at, above the wrist,
# 15 cm ahead (m: 0 sloped the palm 15 degrees down, 0.05 stood it on its heel with the knuckles 12 mm up); heel_lift: degrees; fingers: relax_hands' curl (0: straight);
# pelvis: _pelvis_tilt's share (1.0: the whole fold at the hips, ~110 degrees, folded the buttocks over; 0.6 bends the
# waist and the hips ~55 degrees each)

TRIANGLE = dict(head=(0.985, -0.1, 0.12), shin=(0.12, 0.5), palm=0.018, look=-38.0, shin_curl=((1, 4), (2, 10), (3, 6)),
                back_foot=(0.7, -1.0))
# head: the head bone's direction; shin: how far up the shin (ankle 0, knee 1) the lower hand may rest, the arms in one
# line where they can be; palm: the hand bone this far in front of the shin's surface; look: head turn toward the top
# hand (deg); shin_curl: the lower hand's finger joints' flexion (joint, deg; at 10/25/15 the fingers clawed into the
# leggings); back_foot: the back foot's heading
WARRIOR2_FINGERS = (-0.35, 0.2, 1.2)   # warrior II: relax_hands' curl, thumb and together: the fingers reaching out straight
                                       # (at curl 0.15 and the thumb's 0 the hands hung limp at the arms' ends)
BACK_FOOT = (0.62, -1.0)   # warrior II's back foot heading: turned in ~32 degrees (at 15 and 24 it pointed at the
                           # front camera, foreshortened to its toes, and read as standing on tiptoe; at 40 it pointed at
                           # the front foot, a lunge's back foot)

def _within_reach(side, ankle, slack=0.995):
    """Pull a straight leg's ankle target in along x until the leg can reach it (out of reach, IK stops short and
    the whole foot hangs above the floor: warrior II's back foot floated 2 cm)."""
    b = rig().data.bones; hip = wpos("upperleg01." + side)
    reach = slack * sum((b[n + side].tail_local - b[n + side].head_local).length
                        for n in ("upperleg01.", "upperleg02.", "lowerleg01.", "lowerleg02."))
    dy, dz = ankle.y - hip.y, ankle.z - hip.z
    dx = math.sqrt(max(reach * reach - dy * dy - dz * dz, 0.0))
    if abs(ankle.x - hip.x) <= dx: return ankle
    return Vector((hip.x + math.copysign(dx, ankle.x - hip.x), ankle.y, ankle.z))

def _front_y(x, z):
    """y of the first visible surface hit from the front (-y) at (x, z)."""
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    hit, loc, *_ = bpy.context.scene.ray_cast(dg, Vector((x, -2.0, z)), Vector((0, 1, 0)))
    return loc.y if hit else None

def triangle_torso():
    """The torso bent sideways over the front leg. The complete model: each bone turned about the front-to-back axis
    to TRI_BEND's angle, its own forward/back lean kept. (Aiming its spine bones at the old directions, which have no
    lean, twisted every lordotic bone about the vertical too: the chest wrung toward the floor like a candy wrapper.)"""
    if skin() == "Body":
        set_dirs({"spine05": (0.62, 0, 0.78), "spine04": (0.86, 0, 0.51), "spine03": (0.95, 0, 0.30),
                  "spine02": (0.98, 0, 0.18), "spine01": (0.99, 0, 0.12),
                  "neck01": (0.99, -0.05, 0.12), "neck02": (0.99, -0.05, 0.12), "neck03": (0.99, -0.05, 0.12),
                  "head": TRIANGLE["head"]})
        return
    rots = {}; prev = 0.0
    for b, a in TRI_BEND:
        rots[b] = Quaternion((0, 1, 0), math.radians(a - prev)); prev = a
    set_dirs({"head": TRIANGLE["head"]}, rots)

TRI_BEND = (("root", 30.0), ("spine05", 42.0), ("spine04", 58.0), ("spine03", 70.0), ("spine02", 77.0),
            ("spine01", 82.0), ("neck01", 84.0), ("neck02", 85.0), ("neck03", 86.0))
# triangle, the complete model: each bone's sideways bend from upright (deg, cumulative down the chain; root is the
# pelvis, which tilts with the torso so the hips take part of the fold)

_W2_ANKLES = {}
LEG_STRAIGHT = 0.992    # triangle: each leg reaches this share of its length (straight, the knee not locked back)

def triangle():
    """Triangle on warrior II's stance, so neither foot slides between them (the film flows from one to the other): the
    pelvis shifts back over the gap and lowers until both legs are straight, as a student's does when the front knee
    straightens. (A fixed 50 cm stance left the back foot 7 cm off the floor once the pelvis tilted with the torso.)"""
    if not _W2_ANKLES:
        warrior2()
        for s_ in "LR": _W2_ANKLES[s_] = tuple(wpos("foot." + s_))[:2]
    reset()
    triangle_torso()
    b = rig().data.bones
    reach = {s_: LEG_STRAIGHT * sum((b[n + s_].tail_local - b[n + s_].head_local).length
                                    for n in ("upperleg01.", "upperleg02.", "lowerleg01.", "lowerleg02.")) for s_ in "LR"}
    hL = wpos("upperleg01.L"); hR = wpos("upperleg01.R")
    aL = Vector((*_W2_ANKLES["L"], 0.075)); aR = Vector((*_W2_ANKLES["R"], 0.075))
    def lift(sx, s_, h, a):                       # the pelvis's rise (z) at which leg s_ just reaches its ankle
        return a.z - h.z + math.sqrt(max(reach[s_] ** 2 - (a.x - h.x - sx) ** 2 - (a.y - h.y) ** 2, 0.0))
    lo, hi = aL.x - hL.x - reach["L"] * 0.999, aR.x - hR.x + reach["R"] * 0.999   # both legs reach: the pelvis's shift
    for _ in range(60):                           # (x) at which they need the same rise (the tilted pelvis holds the
        sx = (lo + hi) / 2                        # back hip higher: one rise for both left the back foot 5 cm up)
        if lift(sx, "L", hL, aL) < lift(sx, "R", hR, aR): lo = sx    # (shifting toward the front foot raises the
        else: hi = sx                                                 # front leg's rise, lowers the back's)
    pr = rig().pose.bones["root"]
    pr.matrix = Matrix.Translation((sx, 0, lift(sx, "L", hL, aL))) @ pr.matrix; bpy.context.view_layer.update()
    ik("leg.L", aL, (aL.x * 0.6, -0.8, 0.45)); flat_foot("L", (1.0, -0.1))
    ik("leg.R", aR, (aR.x * 0.6, -0.8, 0.45)); flat_foot("R", TRIANGLE["back_foot"])
    shL = wpos("upperarm01.L"); shR = wpos("upperarm01.R")
    kn = wpos("lowerleg01.L"); an = wpos("foot.L"); lo_t, hi_t = TRIANGLE["shin"]      # the lower hand rests on the front
    t = min(max((shL.x - an.x) / (kn.x - an.x), lo_t), hi_t); c = an + (kn - an) * t    # of the shin, under the shoulder
    fy = _front_y(c.x, c.z); lo = Vector((c.x, (fy if fy is not None else c.y - 0.05) - TRIANGLE["palm"], c.z))   # (it hung
    ik("arm.L", lo, (shL.x, shL.y + 0.4, shL.z))                                                     # in the air beside it)
    ik("arm.R", (shR.x, shR.y - 0.02, shR.z + 0.50), (shR.x, shR.y + 0.4, shR.z + 0.2))
    aim_hand("R", (shR.x, shR.y - 0.02, shR.z + 0.8), (0, -1, 0))                # top hand: palm faces forward, like the chest
    aim_hand("L", lo + (an - kn).normalized() * 0.2, (0, 1, 0))                # fingers down the shin, the palm on it
    relax_hands(0.0, 0.0)
    for f in range(2, 6):                         # the lower hand's fingers curl round the shin
        for j, deg in TRIANGLE["shin_curl"]: curl_finger("finger%d-%d.L" % (f, j), deg)
    bpy.context.view_layer.update()
    twist("head", (0.95, 0, 0.3), TRIANGLE["look"])   # look up toward the raised hand
    ground()

def tadasana():
    """Mountain pose: standing tall, arms by the sides, palms facing the thighs."""
    reset()
    for s_, sg in (("L", 1), ("R", -1)):
        hp = wpos("upperleg01." + s_)
        ank = Vector((hp.x * 0.85, hp.y - 0.005, hp.z - 0.90))            # straight leg, foot under the hip
        ik("leg." + s_, ank, (hp.x, hp.y - 0.6, hp.z - 0.4))
        flat_foot(s_, (sg * 0.12, -1.0))
    for s_, sg in (("L", 1), ("R", -1)):
        sh = wpos("upperarm01." + s_); hp = wpos("upperleg01." + s_)
        wr = Vector((hp.x + sg * 0.075, sh.y + 0.005, hp.z - 0.07))
        ik("arm." + s_, wr, (sh.x + sg * 0.1, sh.y + 0.3, (sh.z + wr.z) / 2))
        aim_hand(s_, wr + Vector((sg * 0.005, 0, -0.2)), (-sg, 0.15, 0))          # palms toward the thighs
    relax_hands(1.0)
    ground()

def drop_shoulders(deg):
    """Let the shoulders down: rotate each clavicle about whichever local axis lowers the shoulder joint most."""
    r = rig()
    for side in ("L", "R"):
        pb = r.pose.bones.get("clavicle." + side)
        if pb is None: continue
        pb.rotation_mode = "XYZ"; key = pb.name + ":drop"
        if key not in _CURL_SIGN:
            best = None
            for axis in range(3):
                for sg in (1.0, -1.0):
                    pb.rotation_euler = (0, 0, 0); pb.rotation_euler[axis] = sg * math.radians(6); bpy.context.view_layer.update()
                    z = wpos("upperarm01." + side).z
                    if best is None or z < best[0]: best = (z, axis, sg)
            pb.rotation_euler = (0, 0, 0); _CURL_SIGN[key] = best[1:]
        axis, sg = _CURL_SIGN[key]; pb.rotation_euler = (0, 0, 0); pb.rotation_euler[axis] = sg * math.radians(deg)
    bpy.context.view_layer.update()

def stand():
    """Relaxed stand for turnarounds (as on the reference sheet): feet hip-width apart and slightly turned out, shoulders
    down, arms hanging a little away from the body with a soft bend at the elbow, fingers curled."""
    reset(); drop_shoulders(STAND["shoulder_drop"])
    for s_, sg in (("L", 1), ("R", -1)):
        hp = wpos("upperleg01." + s_)
        ank = Vector((sg * STAND["foot_x"], hp.y - 0.005, hp.z - 0.90))
        ik("leg." + s_, ank, (sg * STAND["foot_x"], hp.y - 0.6, hp.z - 0.4))
        flat_foot(s_, (sg * STAND["toe_out"], -1.0))
    for s_, sg in (("L", 1), ("R", -1)):
        sh = wpos("upperarm01." + s_); hp = wpos("upperleg01." + s_)
        wr = Vector((sg * STAND["hand_x"], sh.y - 0.015, hp.z - STAND["hand_drop"]))
        ik("arm." + s_, wr, (sh.x + sg * 0.15, sh.y + 0.3, (sh.z + wr.z) / 2))
        aim_hand(s_, wr + Vector((sg * 0.02, -0.03, -0.2)), (-sg, 0.3, 0))        # palms toward the thighs, a little back
    relax_hands(*STAND["fingers"])
    ground()

STAND = dict(foot_x=0.100, toe_out=0.20, hand_x=0.215, hand_drop=0.045, shoulder_drop=5.0, fingers=(0.9, 0.0, 2.0))
# fingers: relax_hands' (curl, thumb, together); the thumb at 0.5 hooked under the index finger like a claw, the fingers
# at the rest pose's spread fanned

POSES = {"stand": stand, "tadasana": tadasana, "mountain": mountain, "tree": tree, "warrior2": warrior2, "downdog": downdog, "triangle": triangle}

def frame_and_render(path, ang, elev=4, pad=1.12, res=(900, 900), samples=96):
    sc = bpy.context.scene
    if skin() != "Body":
        P = _points(skin()); lo = Vector(P.min(0)); hi = Vector(P.max(0))
    else:
        lo, hi = _assembled_bounds()
    _frame_render(path, lo, hi, ang, elev, pad, res, samples)

def _assembled_bounds():
    pts = []; body = bpy.data.objects["Body"]
    off = [(m, m.show_viewport) for m in body.modifiers if m.type == "MASK"]
    for m, _ in off: m.show_viewport = False    # the whole body: masked where clothes or the AI model cover it (in
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()     # downward dog the hips were cut off)
    for n in ("Body", "Hair", "Bun"):
        o = bpy.data.objects.get(n)
        if o is None or (n != "Body" and o.hide_render): continue
        ob = o.evaluated_get(dg); me = ob.to_mesh()
        pts += [ob.matrix_world @ v.co for v in list(me.vertices)[::5]]; ob.to_mesh_clear()
    for m, v in off: m.show_viewport = v
    bpy.context.view_layer.update()
    tail = bpy.data.objects.get("Ponytail")     # its points, laid in the rig's space for this pose (style_ponytail): a
    if tail is not None and not tail.hide_render:                 # curves object hidden in the viewport is never evaluated,
        import numpy as np                                        # its bound box and matrix_world are stale
        P = np.empty(len(tail.data.points) * 3); tail.data.position_data.foreach_get("vector", P); R = rig().matrix_world
        pts += [R @ Vector(p) for p in P.reshape(-1, 3)[::97]]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi

def _frame_render(path, lo, hi, ang, elev, pad, res, samples):
    sc = bpy.context.scene
    c = (lo + hi) / 2
    a, e = math.radians(ang), math.radians(elev)
    view = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    right = Vector((math.cos(a), math.sin(a), 0)); up = right.cross(view).normalized()
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    w_ = max(abs((p - c).dot(right)) for p in corners) * 2; h_ = max(abs((p - c).dot(up)) for p in corners) * 2
    ar = res[0] / res[1]; need = max(h_, w_ / ar) if ar <= 1 else max(w_, h_ * ar)
    cam = sc.camera; cam.data.lens = 85; cam.data.sensor_fit = "AUTO"
    sensor_span = 36 if ar <= 1 else 36 / ar
    dist = need * pad * cam.data.lens / 36
    cam.location = c + view * dist
    cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = res; sc.cycles.samples = samples
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
