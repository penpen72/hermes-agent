"""Build a realistic rigged human from MakeHuman (CC0) data shipped with MPFB2."""
import bpy, bmesh, gzip, json, math, os
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dl/mpfb2/src/mpfb/data")
ASSETS = os.path.join(HERE, "dl/mhsys/a")
_cache = {}
LIKENESS = False           # True: stretch the lower face to the photo's proportions (warp_face) and apply face_fit layers.
                           # Off: the MakeHuman proportions give a shorter, softer lower face.
PHOTO_DETAIL = False       # also project the reference photo's colour detail onto the face (off: it caused blotches)

def mh2bl(v): return Vector((v[0] * 0.1, -v[2] * 0.1, v[1] * 0.1))

# ------------------------------------------------------------------ base mesh
def load_base():
    if "base" in _cache: return _cache["base"]
    V, VT, F, groups = [], [], [], {}
    g = None
    with open(os.path.join(DATA, "3dobjs/base.obj")) as fh:
        for line in fh:
            if line.startswith("v "): V.append(tuple(map(float, line.split()[1:4])))
            elif line.startswith("vt "): VT.append(tuple(map(float, line.split()[1:3])))
            elif line.startswith("g "): g = line.split()[1]; groups.setdefault(g, [])
            elif line.startswith("f "):
                vs, ts = [], []
                for tok in line.split()[1:]:
                    p = tok.split("/"); vs.append(int(p[0]) - 1); ts.append(int(p[1]) - 1 if len(p) > 1 and p[1] else None)
                groups[g].append((vs, ts))
    _cache["base"] = (V, VT, groups)
    return _cache["base"]

def read_target(rel):
    out = []
    with gzip.open(os.path.join(DATA, "targets", rel), "rt") as fh:
        for line in fh:
            if line[:1].isdigit():
                p = line.split(); out.append((int(p[0]), float(p[1]), float(p[2]), float(p[3])))
    return out

def morph(targets):
    V, _, _ = load_base()
    P = [list(v) for v in V]
    for rel, w in targets:
        if not w: continue
        for i, dx, dy, dz in read_target(rel):
            P[i][0] += dx * w; P[i][1] += dy * w; P[i][2] += dz * w
    return P

MOUTH_WIDE = 0.35          # the second reference smiles with a wider mouth (measured: ours was 17 % narrower)
HEAD_SMALL = 0.25          # slightly smaller head: nearer the 7.5-8 heads tall of the reference
LEG_LONG = 0.5             # MakeHuman "ideal proportions": 1.0 put the crotch 2.6 % of the height higher than on the reference
SHOULDER_WIDE = 0.4
ARM_SLIM = 0.5            # slimmer arms and less deltoid: the shoulders read rounded and bulky otherwise
CALF_SHAPE = 0.3
BUST = 0.50                # cup size (0.22 before the second reference, which is curvier)
WAIST_SLIM = 0.35         # (0.8 read as a wasp waist: 0.58 of the hips from the front)
HIPS_FULL = 0.35
THIGH_SLIM = 1.0           # slimmer thighs: with the feet hip-width apart the legs separate below the crotch, as on the reference
EYE_SCALE = 0.8
EYE_APART = 0.35           # eyes further apart (MakeHuman's default pupil distance is ~53 mm; this adds ~3 mm). The face then
                           # reads narrower: face width / pupil distance drops from +6 % to +2 % of the reference
EYE_TILT = 0.5             # outer corners a little higher
EYE_LONG = 0.3             # outer corners further out: almond rather than round
EYE_AEGYO = 0.25           # slight fullness of the lower lid
NOSE_REFINE = 1.0          # narrower bridge, tip and wings, slightly higher bridge between the eyes (scales the whole set)
EYE_ROUND = 0.45           # taller eye opening: the second reference has open, round eyes (measured 15 % more open)
EYE_FOLD = 0.35            # above ~0.6 the crease cuts into the lid
BROW_ANGLE = 0.2
MOUTH_SMALL = 0.0          # narrower mouth (user request: a smaller mouth); 0.35 already reads as pouting
CHEEK_SLIM = 0.0           # the reference has full cheeks; slimming them made the face gaunt
NECK_SLIM = 0.0            # slimming the neck made it look long and thin under a full face
MIDFACE_SHORT = 0.4        # shorter nose and a higher mouth: a compact, youthful mid-face
FACE_SLIM = 0.45           # less facial fat: defined jawline
V_LINE = 0.15              # forehead-to-chin taper. Keep it small: at 0.7 (with slim cheeks and a narrowed jaw) the face
                           # became a triangle that no longer looked human; the reference is a full oval
CHEEKBONE_NARROW = 0.7     # narrower cheekbones and temples
FACE_OVAL = 0.5
FACE_ROUND = 0.2
FACE_YOUNG = 0.2           # softer, more youthful head shape
MOUTH_CORNERS_UP = 0.2     # corners of the mouth turn up at rest: a friendly face even without a smile
DEFAULT_TARGETS = [
    ("macrodetails/universal-female-young-averagemuscle-averageweight.target.gz", 0.85),
    ("macrodetails/universal-female-young-averagemuscle-minweight.target.gz", 0.15),
    ("macrodetails/asian-female-young.target.gz", 1.0),
    ("macrodetails/proportions/female-young-averagemuscle-averageweight-idealproportions.target.gz", LEG_LONG),
    ("torso/measure-shoulder-dist-incr.target.gz", SHOULDER_WIDE),
    ("arms/l-upperarm-shoulder-muscle-decr.target.gz", ARM_SLIM), ("arms/r-upperarm-shoulder-muscle-decr.target.gz", ARM_SLIM),
    ("arms/l-upperarm-fat-decr.target.gz", ARM_SLIM), ("arms/r-upperarm-fat-decr.target.gz", ARM_SLIM),
    ("arms/l-lowerarm-fat-decr.target.gz", ARM_SLIM * 0.6), ("arms/r-lowerarm-fat-decr.target.gz", ARM_SLIM * 0.6),
    ("legs/l-lowerleg-muscle-incr.target.gz", CALF_SHAPE), ("legs/r-lowerleg-muscle-incr.target.gz", CALF_SHAPE),
    ("breast/female-young-averagemuscle-averageweight-maxcup-averagefirmness.target.gz", BUST * 0.5),
    ("breast/female-young-averagemuscle-averageweight-maxcup-maxfirmness.target.gz", BUST * 0.5),          # rounder, held by the bra
    ("torso/measure-waist-circ-decr.target.gz", WAIST_SLIM), ("torso/measure-hips-circ-incr.target.gz", HIPS_FULL),
    ("buttocks/buttocks-volume-incr.target.gz", 0.0),
    ("breast/breast-point-decr.target.gz", 1.0), ("breast/breast-volume-vert-up.target.gz", 0.35),     # lifted, as in a sports bra
    ("breast/nipple-point-decr.target.gz", 1.0),
    # neck: shorter and a little fuller, like the reference
    # eyes a little larger (the face fit leaves the eye area untouched)
    ("eyes/l-eye-scale-incr.target.gz", EYE_SCALE), ("eyes/r-eye-scale-incr.target.gz", EYE_SCALE),
    ("eyebrows/eyebrows-trans-up.target.gz", 0.6),
    ("eyebrows/eyebrows-angle-up.target.gz", BROW_ANGLE),
    # the reference smiles broadly; with a neutral mouth its full cheeks read as jowls, so take some volume back
    ("cheek/l-cheek-volume-decr.target.gz", CHEEK_SLIM), ("cheek/r-cheek-volume-decr.target.gz", CHEEK_SLIM),
    ("mouth/mouth-scale-horiz-decr.target.gz", MOUTH_SMALL), ("mouth/mouth-scale-vert-decr.target.gz", 0.0),
    ("mouth/mouth-scale-horiz-incr.target.gz", MOUTH_WIDE), ("mouth/mouth-lowerlip-height-decr.target.gz", 0.0),
    ("head/head-scale-horiz-decr.target.gz", HEAD_SMALL), ("head/head-scale-vert-decr.target.gz", HEAD_SMALL), ("head/head-scale-depth-decr.target.gz", HEAD_SMALL),
    ("head/head-fat-decr.target.gz", FACE_SLIM), ("head/head-invertedtriangular.target.gz", V_LINE),
    ("head/head-age-decr.target.gz", FACE_YOUNG), ("mouth/mouth-angles-up.target.gz", MOUTH_CORNERS_UP),
    ("cheek/l-cheek-bones-decr.target.gz", CHEEKBONE_NARROW), ("cheek/r-cheek-bones-decr.target.gz", CHEEKBONE_NARROW),
    ("forehead/forehead-temple-decr.target.gz", CHEEKBONE_NARROW),
    ("head/head-oval.target.gz", FACE_OVAL), ("head/head-round.target.gz", FACE_ROUND),
    ("ears/l-ear-wing-decr.target.gz", 1.0), ("ears/r-ear-wing-decr.target.gz", 1.0),   # ears close to the head
    ("ears/l-ear-shape-round.target.gz", 0.5), ("ears/r-ear-shape-round.target.gz", 0.5),
    ("ears/l-ear-lobe-incr.target.gz", 0.6), ("ears/r-ear-lobe-incr.target.gz", 0.6),
    ("ears/l-ear-scale-decr.target.gz", 0.35), ("ears/r-ear-scale-decr.target.gz", 0.35),
    ("eyes/l-eye-height2-incr.target.gz", EYE_ROUND), ("eyes/r-eye-height2-incr.target.gz", EYE_ROUND),
    ("eyes/l-eye-trans-out.target.gz", EYE_APART), ("eyes/r-eye-trans-out.target.gz", EYE_APART),
    ("eyes/l-eye-corner1-up.target.gz", EYE_TILT), ("eyes/r-eye-corner1-up.target.gz", EYE_TILT),       # corner1 = outer corner
    ("eyes/l-eye-push1-out.target.gz", EYE_LONG), ("eyes/r-eye-push1-out.target.gz", EYE_LONG),
    ("eyes/l-eye-bag-incr.target.gz", EYE_AEGYO), ("eyes/r-eye-bag-incr.target.gz", EYE_AEGYO),
    # nose: width1 = bridge between the eyes, width2 = mid bridge, width3 = wings
    ("nose/nose-width1-decr.target.gz", 0.3 * NOSE_REFINE), ("nose/nose-width2-decr.target.gz", 0.8 * NOSE_REFINE),
    ("nose/nose-width3-decr.target.gz", 0.3 * NOSE_REFINE), ("nose/nose-point-width-decr.target.gz", 0.7 * NOSE_REFINE),
    ("nose/nose-nostrils-width-decr.target.gz", 0.3 * NOSE_REFINE), ("nose/nose-greek-incr.target.gz", 0.1 * NOSE_REFINE), ("nose/nose-flaring-decr.target.gz", 0.3 * NOSE_REFINE),
    # a cleaner jaw and chin: less fullness under the chin, chin slightly forward, cheek volume a little higher
    ("chin/chin-jaw-drop-decr.target.gz", 0.6), ("chin/chin-prominent-incr.target.gz", 0.2),
    ("cheek/l-cheek-trans-up.target.gz", 0.3), ("cheek/r-cheek-trans-up.target.gz", 0.3),
    ("mouth/mouth-cupidsbow-incr.target.gz", 0.15), ("mouth/mouth-upperlip-height-incr.target.gz", 0.15),
    ("mouth/mouth-upperlip-volume-incr.target.gz", 0.1), ("mouth/mouth-lowerlip-volume-incr.target.gz", 0.15),   # more and the lips pout in profile
    ("eyes/l-eye-eyefold-concave.target.gz", EYE_FOLD), ("eyes/r-eye-eyefold-concave.target.gz", EYE_FOLD),   # double-eyelid crease
    ("neck/measure-neck-height-decr.target.gz", 0.15),
    ("nose/nose-scale-vert-decr.target.gz", MIDFACE_SHORT * 0.6), ("mouth/mouth-trans-up.target.gz", MIDFACE_SHORT),
    ("neck/measure-neck-circ-decr.target.gz", NECK_SLIM),
    # legs: continuous thigh-knee-calf line (no "extra joint" at the knee), less knock-kneed
    ("legs/measure-knee-circ-incr.target.gz", 0.7),
    ("legs/measure-thigh-circ-incr.target.gz", 0.0),
    ("legs/l-upperleg-fat-decr.target.gz", THIGH_SLIM), ("legs/r-upperleg-fat-decr.target.gz", THIGH_SLIM),
    ("legs/l-upperleg-scale-horiz-decr.target.gz", THIGH_SLIM * 0.45), ("legs/r-upperleg-scale-horiz-decr.target.gz", THIGH_SLIM * 0.45),
    ("legs/measure-calf-circ-decr.target.gz", 0.0),
    ("legs/l-leg-valgus-decr.target.gz", 0.35),
    ("legs/r-leg-valgus-decr.target.gz", 0.35),
]

# ------------------------------------------------------------------ materials
def img(path):
    n = os.path.basename(path)
    return bpy.data.images.get(n) or bpy.data.images.load(path)

def principled(m):
    return next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

def tex_material(name, path, alpha=False, rough=0.5, sss=0.0, tint=None):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = principled(m)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img(path)
    col = t.outputs["Color"]
    if tint:
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0; nt.links.new(col, mix.inputs[6]); mix.inputs[7].default_value = (*tint, 1)
        col = mix.outputs[2]
    nt.links.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 0.012
    if alpha:
        nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"]); m.blend_method = "HASHED"
    return m

# ------------------------------------------------------------------ mesh creation
def make_mesh(name, P, faces_groups, VT, keep_all_verts=True):
    verts = [mh2bl(p) for p in P]
    faces, uvs = [], []
    for vs, ts in faces_groups:
        faces.append(vs); uvs.append(ts)
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    uv = me.uv_layers.new(name="UVMap")
    li = 0
    for poly, ts in zip(me.polygons, uvs):
        for k, loop in enumerate(poly.loop_indices):
            t = ts[k]
            uv.data[loop].uv = VT[t] if t is not None else (0, 0)
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def group_center(P, groups, name):
    idx = {i for vs, _ in groups[name] for i in vs}
    c = Vector((0, 0, 0))
    for i in idx: c += Vector(P[i])
    return mh2bl(c / len(idx))

def build_rig(P, groups, name="Rig"):
    R = json.load(open(os.path.join(DATA, "rigs/standard/rig.default.json")))
    def pos(spec):
        s = spec["strategy"]
        if s == "CUBE": return group_center(P, groups, spec["cube_name"])
        if s == "VERTEX": return mh2bl(P[spec["vertex_index"]])
        if s == "MEAN":
            c = Vector((0, 0, 0))
            for i in spec["vertex_indices"]: c += Vector(P[i])
            return mh2bl(c / len(spec["vertex_indices"]))
        raise ValueError(s)
    ad = bpy.data.armatures.new(name); rig = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.selected_objects: o.select_set(False)
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bn, b in R.items():
        eb = ad.edit_bones.new(bn); eb.head = pos(b["head"]); eb.tail = pos(b["tail"]); eb.roll = b["roll"]
    for bn, b in R.items():
        if b.get("parent"):
            eb = ad.edit_bones[bn]; eb.parent = ad.edit_bones[b["parent"]]; eb.use_connect = b.get("use_connect", False)
    bpy.ops.object.mode_set(mode="OBJECT")
    ad.display_type = "STICK"
    return rig

def base_weights():
    if "w" not in _cache:
        W = json.load(open(os.path.join(DATA, "rigs/standard/weights.default.json")))["weights"]
        _cache["w"] = W
    return _cache["w"]

def skin_to_rig(obj, rig, vweights):
    """vweights: {bone: [(vi, w)]} in obj vertex indices."""
    for bn, lst in vweights.items():
        g = obj.vertex_groups.get(bn) or obj.vertex_groups.new(name=bn)
        for vi, w in lst: g.add([vi], w, "REPLACE")
    obj.parent = rig
    md = obj.modifiers.new("Armature", "ARMATURE"); md.object = rig
    md.use_deform_preserve_volume = True
    return md

# ------------------------------------------------------------------ proxies (.mhclo)
def read_mhclo(path):
    info = {"verts": [], "scale": {}, "delete": [], "obj": None, "material": None}
    mode = None
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"): continue
            p = s.split()
            if p[0] in ("x_scale", "y_scale", "z_scale"): info["scale"][p[0][0]] = (int(p[1]), int(p[2]), float(p[3])); continue
            if p[0] == "obj_file": info["obj"] = p[1]; continue
            if p[0] == "material": info["material"] = p[1]; continue
            if p[0] == "verts": mode = "verts"; continue
            if p[0] == "delete_verts": mode = "delete"; continue
            if mode == "verts" and p[0][0].isdigit():
                if len(p) >= 9: info["verts"].append((tuple(map(int, p[:3])), tuple(map(float, p[3:6])), tuple(map(float, p[6:9]))))
                elif len(p) == 1: info["verts"].append(((int(p[0]),), (1.0,), (0.0, 0.0, 0.0)))
                continue
            if mode == "delete":
                toks = s.replace("-", " - ").split(); k = 0
                while k < len(toks):
                    if k + 2 < len(toks) and toks[k + 1] == "-":
                        info["delete"] += list(range(int(toks[k]), int(toks[k + 2]) + 1)); k += 3
                    else:
                        if toks[k].isdigit(): info["delete"].append(int(toks[k]))
                        k += 1
                continue
            if mode == "verts": mode = None
    return info

def read_obj(path):
    V, VT, F = [], [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "): V.append(line)
            elif line.startswith("vt "): VT.append(tuple(map(float, line.split()[1:3])))
            elif line.startswith("f "):
                vs, ts = [], []
                for tok in line.split()[1:]:
                    q = tok.split("/"); vs.append(int(q[0]) - 1); ts.append(int(q[1]) - 1 if len(q) > 1 and q[1] else None)
                F.append((vs, ts))
    return len(V), VT, F

def fit_proxy(name, folder, P, rig, material, face_filter=None):
    d = os.path.join(ASSETS, folder); base = os.path.basename(folder)
    info = read_mhclo(os.path.join(d, base + ".mhclo"))
    sc = {}
    for ax, k in (("x", 0), ("y", 1), ("z", 2)):
        if ax in info["scale"]:
            a, b, ref = info["scale"][ax]; sc[k] = abs(P[a][k] - P[b][k]) / ref
        else: sc[k] = 1.0
    PP = []
    for idx, w, off in info["verts"]:
        x = y = z = 0.0
        for i, wi in zip(idx, w): x += P[i][0] * wi; y += P[i][1] * wi; z += P[i][2] * wi
        PP.append((x + off[0] * sc[0], y + off[1] * sc[1], z + off[2] * sc[2]))
    nv, VT, F = read_obj(os.path.join(d, info["obj"]))
    if face_filter: F = [f for f in F if face_filter([mh2bl(PP[i]) for i in f[0]])]
    o = make_mesh(name, PP, F, VT)
    if material: o.data.materials.append(material)
    # weights: barycentric blend of the base vertex weights
    W = base_weights(); inv = {}
    for bn, lst in W.items():
        for vi, w in lst: inv.setdefault(vi, []).append((bn, w))
    vw = {}
    for pi, (idx, w, _) in enumerate(info["verts"]):
        acc = {}
        for i, wi in zip(idx, w):
            for bn, bw in inv.get(i, []): acc[bn] = acc.get(bn, 0) + bw * wi
        for bn, val in acc.items():
            if val > 1e-4: vw.setdefault(bn, []).append((pi, val))
    skin_to_rig(o, rig, vw)
    return o, info

# ------------------------------------------------------------------ assemble
def clear_scene():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.images, bpy.data.lights, bpy.data.cameras, bpy.data.curves):
        for d in list(coll):
            if d.users == 0 or coll is not bpy.data.images: coll.remove(d)

def build(targets=None):
    clear_scene()
    V, VT, groups = load_base()
    P = morph(targets or DEFAULT_TARGETS)
    slim_jaw(P, groups)
    if LIKENESS: warp_face(P, groups)
    if LIKENESS:
        import face_fit, importlib; importlib.reload(face_fit)
        eyes = [mh2bl(sum((Vector(P[i]) for vs, _ in groups[g] for i in vs), Vector()) / sum(len(vs) for vs, _ in groups[g]))
                for g in ("joint-l-eye", "joint-r-eye")]
        print("face-fit verts moved", face_fit.apply_layers(P, eyes))
    body = make_mesh("Body", P, groups["body"], VT)
    rig = build_rig(P, groups)
    skin_to_rig(body, rig, base_weights())
    # drop vertices that belong only to helpers/joints (keeps indices valid until here)
    bm = bmesh.new(); bm.from_mesh(body.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(body.data); bm.free()
    spine_groove(body, rig)
    skin = tex_material("Skin", os.path.join(ASSETS, "skins/young_asian_female/young_lightskinned_female_diffuse3.png"), rough=0.45, sss=0.15)
    body.data.materials.append(skin)
    if LIKENESS and PHOTO_DETAIL: photo_uv_and_mask(body, rig, P, groups)
    sub = body.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    _cache["P"] = P
    return body, rig, P

SPINE_GROOVE = (0.0035, 0.0018, 0.011)   # depth at the lower back, depth between the shoulder blades, half width (m)

def spine_groove(body, rig):
    """The groove of the spine down the middle of the back: the erector muscles stand either side of it. MakeHuman's
    back is smooth, which reads as a doll from behind. Deepest at the small of the back, shallow between the shoulders."""
    lo, up, w = SPINE_GROOVE
    B = rig.data.bones; z_low = B["spine04"].head_local.z; z_high = B["neck01"].head_local.z - 0.02
    z_waist = B["spine03"].head_local.z
    vs = body.data.vertices
    back_y = {}                                                   # the back's midline, per 1 cm of height
    for v in vs:
        c = v.co
        if abs(c.x) < 0.006 and z_low - 0.02 < c.z < z_high + 0.02:
            k = int(c.z * 100); back_y[k] = max(back_y.get(k, -9.0), c.y)
    n = 0
    for v in vs:
        c = v.co
        if not (z_low < c.z < z_high) or abs(c.x) > 3 * w: continue
        by = back_y.get(int(c.z * 100))
        if by is None or c.y < by - 0.035: continue               # back surface only
        t = (c.z - z_low) / (z_high - z_low)
        fade = math.sin(math.pi * min(1.0, t / 0.12)) if t < 0.12 else (1.0 if t < 0.85 else math.cos(0.5 * math.pi * (t - 0.85) / 0.15))
        depth = (lo + (up - lo) * min(1.0, max(0.0, (c.z - z_waist) / (z_high - z_waist)))) * max(0.0, fade)
        c.y -= depth * math.exp(-(c.x / w) ** 2); n += 1
    body.data.update()
    return n

# ------------------------------------------------------------------ full character
def _islands_keep(obj, keep):
    """Delete mesh islands for which keep(list_of_world_coords) is False."""
    bm = bmesh.new(); bm.from_mesh(obj.data); bm.verts.ensure_lookup_table()
    seen = set(); drop = []
    for v in bm.verts:
        if v.index in seen: continue
        stack = [v]; isl = []
        seen.add(v.index)
        while stack:
            a = stack.pop(); isl.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b.index not in seen: seen.add(b.index); stack.append(b)
        if not keep([x.co for x in isl]): drop += isl
    bmesh.ops.delete(bm, geom=drop, context="VERTS"); bm.to_mesh(obj.data); bm.free()

def hair_material():
    m = tex_material("Hair", os.path.join(ASSETS, "hair/ponytail01/ponytail01_diffuse.png"), alpha=True, rough=0.5,
                     tint=(0.50, 0.34, 0.24))
    b = principled(m); b.inputs["Specular IOR Level"].default_value = 0.25
    b.inputs["Coat Weight"].default_value = 0.0
    return m

def build_full(targets=None, height=0.35):
    tg = list(targets or DEFAULT_TARGETS)
    tg.append(("macrodetails/height/female-young-averagemuscle-averageweight-maxheight.target.gz", height))
    body, rig, P = build(tg)
    # eyes / lashes / brows
    import mhface
    eyes_obj, _ = fit_proxy("Eyes", "eyes/high-poly", P, rig, mhface.eyeball_material())
    mhface.add_cornea(eyes_obj)
    lash = tex_material("Lashes", os.path.join(ASSETS, "eyelashes/eyelashes01/eyelashes01.png"), alpha=True, rough=0.6)
    lash_obj, _ = fit_proxy("Eyelashes", "eyelashes/eyelashes01", P, rig, lash)
    mhface.soften_lashes(lash_obj, body)
    mhface.lash_line(body, lash_obj)
    mhface.make_lashes(body, rig, lash_obj)
    mhface.gloss_zone(body, rig)
    mhface.skin_zones(body, rig)
    mhface.mouth_inner(body, rig)
    teeth = tex_material("Teeth", os.path.join(ASSETS, "teeth/teeth_base/teeth.png"), rough=0.22, sss=0.2)
    tb = principled(teeth); tsrc = tb.inputs["Base Color"].links[0].from_socket
    tw = teeth.node_tree.nodes.new("ShaderNodeMix"); tw.data_type = "RGBA"; tw.inputs[0].default_value = 0.55
    tw.inputs[7].default_value = (0.86, 0.82, 0.74, 1)
    teeth.node_tree.links.new(tsrc, tw.inputs[6]); teeth.node_tree.links.new(tw.outputs[2], tb.inputs["Base Color"])
    fit_proxy("Teeth", "teeth/teeth_base", P, rig, teeth)
    tongue = tex_material("Tongue", os.path.join(ASSETS, "tongue/tongue01/tongue01_diffuse.png"), rough=0.35, sss=0.3)
    fit_proxy("Tongue", "tongue/tongue01", P, rig, tongue)
    mhface.make_brows(body, rig)
    # hair
    hmat = hair_material()
    hair, _ = fit_proxy("Hair", "hair/ponytail01", P, rig, hmat)
    make_bun_and_bangs(body, rig, hair, hmat)
    make_outfit(body, rig)
    hide_under_clothes(body, ["Leggings", "Bra", "BraBand"])
    add_corrective_smooth(["Body", "Leggings", "Bra", "BraBand", "StrapL", "StrapR"])
    realism_materials()
    mhface.skin_shading()
    for o in (hair,):
        s = o.modifiers.new("Sub", "SUBSURF"); s.levels = 0; s.render_levels = 1
    # feet on the ground
    zmin = min(v.co.z for v in body.data.vertices)
    rig.location.z = -zmin
    rig["base_z"] = -zmin
    return body, rig, P


# ------------------------------------------------------------------ outfit shells cut from the body
def _fabric(name, rgb, rough=0.6, sheen=0.3):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = principled(m)
    b.inputs["Base Color"].default_value = (*[(c / 255) ** 2.2 for c in rgb], 1)
    b.inputs["Roughness"].default_value = rough; b.inputs["Sheen Weight"].default_value = sheen
    return m

def _islands_bm_keep_largest(bm):
    seen = set(); isl_all = []
    for v in bm.verts:
        if v in seen: continue
        stack = [v]; isl = []; seen.add(v)
        while stack:
            a = stack.pop(); isl.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen: seen.add(b); stack.append(b)
        isl_all.append(isl)
    if len(isl_all) > 1:
        big = max(len(i) for i in isl_all)
        drop = [v for i in isl_all if len(i) < big * 0.05 for v in i]
        bmesh.ops.delete(bm, geom=drop, context="VERTS")

def shell(body, name, mat, zlo, zhi, top_fn=None, xmax=0.26, push=0.003, thick=0.0025, exclude=(), smooth=0, free_spots=(), rim_keep=0.0):
    o = body.copy(); o.data = body.data.copy(); o.name = name
    bpy.context.scene.collection.objects.link(o)
    for md in list(o.modifiers):
        if md.type != "ARMATURE": o.modifiers.remove(md)
    o.data.materials.clear(); o.data.materials.append(mat)
    bm = bmesh.new(); bm.from_mesh(o.data)
    for z in (zlo, zhi):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1))
    dl = bm.verts.layers.deform.active
    ex_idx = {o.vertex_groups[g].index for g in exclude if g in o.vertex_groups}
    def armish(f):
        if not ex_idx or dl is None: return False
        tot = 0.0
        for v in f.verts:
            d = v[dl]; tot += sum(w for gi, w in d.items() if gi in ex_idx)
        return tot / len(f.verts) > 0.45
    def keep(f):
        c = f.calc_center_median()
        if top_fn and any(v.co.z > top_fn(v.co) + 0.002 for v in f.verts): return False
        return zlo < c.z < zhi and abs(c.x) < xmax and not armish(f)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    _islands_bm_keep_largest(bm)
    if top_fn:
        from mathutils.bvhtree import BVHTree
        bmb = bmesh.new(); bmb.from_mesh(body.data); surf = BVHTree.FromBMesh(bmb); bmb.free()
        rim = [v for v in bm.verts if v.is_boundary and zlo + 0.01 < v.co.z < zhi - rim_keep]
        for _ in range(6):
            upd = {}
            for v in rim:
                nb_ = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
                if len(nb_) == 2:
                    upd[v] = v.co * 0.5 + (nb_[0].co + nb_[1].co) * 0.25
            for v, c in upd.items():
                hit = surf.find_nearest(c); v.co = hit[0] if hit[0] is not None else c
    bm.normal_update()
    for v in bm.verts: v.co += v.normal * push
    if smooth:
        # fabric stretched over the body: Laplacian smoothing that may only move outward
        n0 = {v: v.normal.copy() for v in bm.verts}
        for _ in range(smooth):
            new_co = {}
            for v in bm.verts:
                if v.is_boundary or not v.link_edges: continue
                avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
                d = avg - v.co
                out = d.dot(n0[v])
                if out > 0: new_co[v] = v.co + d * 0.6
                else: new_co[v] = v.co + (d - n0[v] * out) * 0.3      # slide tangentially only
            for v, c in new_co.items(): v.co = c
    for spot, rad in free_spots:            # unconstrained smoothing over flattened spots (nipples)
        loc = [v for v in bm.verts if (v.co - spot).length < rad and not v.is_boundary]
        from mathutils.bvhtree import BVHTree
        bmb = bmesh.new(); bmb.from_mesh(body.data); bsurf = BVHTree.FromBMesh(bmb); bmb.free()
        for _ in range(80):
            upd = {v: sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) for v in loc}
            for v, c in upd.items():
                w = 0.6 * max(0.0, 1 - (v.co - spot).length / rad) ** 0.7
                c = v.co * (1 - w) + c * w
                hit, nrm, _i, dist = bsurf.find_nearest(c)
                if hit is not None:
                    off = (c - hit).dot(nrm)
                    if off < 0.004: c = c + nrm * (0.004 - off)       # never closer than 4 mm to the skin
                v.co = c
    from mathutils.bvhtree import BVHTree
    bmt = bmesh.new(); bmt.from_mesh(body.data); tsurf = BVHTree.FromBMesh(bmt); bmt.free()
    for v in bm.verts:
        if v.is_boundary:
            hit = tsurf.find_nearest(v.co)
            if hit[0] is not None: v.co = hit[0] + hit[1] * max(push * 0.6, 0.0015)
    bm.to_mesh(o.data); bm.free()
    sol = o.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = thick; sol.offset = 1
    sub = o.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    return o

def landmarks(body, rig):
    B = rig.data.bones
    L = dict(bt=B["breast.L"].tail_local.z, nb=B["neck01"].head_local.z, nv=B["spine04"].tail_local.z,
             ft=B["foot.L"].head_local.z, ua=B["upperarm01.L"].head_local.z)
    sl = [v.co.y for v in body.data.vertices if abs(v.co.z - (L["bt"] - 0.1)) < 0.006 and abs(v.co.x) < 0.1]
    L["yc"] = (min(sl) + max(sl)) / 2
    return L

def bridge_bra(bra, rig, bt, recess=0.007):
    """A sports bra does not follow the cleavage or the fold under the bust: its fabric is stretched across both.
    Front vertices of the shell are pulled forward onto (1) a level line between the fullest points of the two cups and
    (2) a soft run from the fullest point of each cup down to the band. Near the neckline the pull fades, so the edge
    stays on the skin. The fullest points are found on the shell itself (the breast bones' tips sit well outside them)."""
    from mathutils.bvhtree import BVHTree
    z_band = bt - 0.071                                           # top of the band: the fold under the bust
    me = bra.data
    def tree():
        bm = bmesh.new(); bm.from_mesh(me); t = BVHTree.FromBMesh(bm); bm.free(); return t
    def front_y(t, x, z):
        h = t.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0))); return h[0].y if h[0] is not None else None
    front = [v for v in me.vertices if v.normal.y < -0.2 and abs(v.co.x) < 0.17 and z_band - 0.01 < v.co.z < bt + 0.09]
    xs = [0.030 + 0.003 * i for i in range(31)]
    t = tree(); rows = {}
    for v in front:                                               # (1) across the cleavage, per height
        k = round(v.co.z, 3)
        if k not in rows:
            best = None
            for x in xs:
                yl, yr = front_y(t, x, k), front_y(t, -x, k)
                if yl is None or yr is None: continue
                y = (yl + yr) / 2
                if best is None or y < best[1]: best = (x, y)
            rows[k] = best
        if rows[k] is None or abs(v.co.x) >= rows[k][0]: continue
        xa, ya = rows[k]; u = abs(v.co.x) / xa; edge = bt + 0.030                  # edge: the neckline's lowest point
        fade = max(0.0, min(1.0, (edge - v.co.z) / 0.03)); fade = 0.6 + 0.4 * fade * fade * (3 - 2 * fade)   # the neckline spans the
        # cleavage too (a little in front of it): following it down made the neckline a V
        target = ya + recess * (1 - u * u)
        if v.co.y > target: v.co.y += (target - v.co.y) * fade
    me.update(); t = tree(); cols = {}
    zs = [z_band + 0.003 * i for i in range(int((bt + 0.04 - z_band) / 0.003))]
    for v in front:                                               # (2) from the fullest point down to the band, per column
        k = round(v.co.x, 3)
        if k not in cols:
            ys = [(z, front_y(t, k, z)) for z in zs]; ys = [(z, y) for z, y in ys if y is not None]
            if not ys: cols[k] = None; continue
            za, ya = min(ys, key=lambda q: q[1]); yb = front_y(t, k, z_band)
            cols[k] = (za, ya, yb) if yb is not None and za > z_band + 0.01 else None
        if cols[k] is None or v.co.z >= cols[k][0]: continue
        za, ya, yb = cols[k]; s_ = min(1.0, max(0.0, (za - v.co.z) / (za - z_band)))
        target = ya + (yb - ya) * s_ ** 1.6                       # a soft curve, not a crease
        if v.co.y > target: v.co.y = target
    # (3) above the fullest point the fabric runs straight up to the top edge (the skin under it is hollow there)
    me.update(); t = tree(); tops = {}
    for v in front:
        k = round(v.co.x, 3)
        if cols.get(k) is None or v.co.z <= cols[k][0]: continue
        if k not in tops:
            zt_ = max((u.co.z for u in front if abs(u.co.x - v.co.x) < 0.004), default=None)
            tops[k] = (zt_, front_y(t, k, zt_ - 0.002)) if zt_ is not None else None
        if tops[k] is None or tops[k][1] is None: continue
        za, ya, _ = cols[k]; zt_, yt = tops[k]
        if zt_ - za < 0.01: continue
        s_ = (v.co.z - za) / (zt_ - za); target = ya + (yt - ya) * s_ ** 1.3
        if v.co.y > target: v.co.y = target
    me.update()


def cover(obj, under, gap=0.002, normal_y=-0.2):
    """Pull the front of obj forward so that it lies at least gap in front of the object under it (the band over the bra)."""
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(under.data); t = BVHTree.FromBMesh(bm); bm.free()
    for v in obj.data.vertices:
        if v.normal.y > normal_y: continue
        h = t.ray_cast(Vector((v.co.x, -1.0, v.co.z)), Vector((0, 1, 0)))
        if h[0] is not None and v.co.y > h[0].y - gap: v.co.y = h[0].y - gap
    obj.data.update()


def make_outfit(body, rig):
    L = landmarks(body, rig); bt, nb, nv, ft, ua, yc = (L[k] for k in ("bt", "nb", "nv", "ft", "ua", "yc"))
    bra_m = _fabric("Bra", (176, 108, 120), 0.7, 0.35)
    leg_m = _fabric("Leggings", (62, 60, 68), 0.55, 0.3)
    ARM = ("upperarm01.L", "upperarm01.R", "upperarm02.L", "upperarm02.R")
    neck_y = rig.data.bones["neck01"].head_local.y
    SX = 0.078                                   # strap centre line, distance from the midline
    def bra_top(c):
        ax = abs(c.x); front = c.y < (yc if c.z < bt + 0.06 else neck_y)
        if front:
            xin, xout = SX + 0.002, SX + 0.030                                                    # the strap's two edges where it meets the cup
            if ax < xin: return (bt + 0.030) + ((nb - 0.075) - (bt + 0.030)) * (ax / xin) ** 1.9     # round scoop up to the strap
            if ax < xout: return nb - 0.075
            return max(nb - 0.075 - (ax - xout) * 2.4, ua - 0.092)                              # armhole
        # racerback: a narrow centre column, then a deep rounded cut-out over each shoulder blade, rising to the armpit
        col, low_x, side_x, low = 0.019, 0.064, 0.125, bt + 0.008
        if ax < col: return bt + 0.165
        if ax < low_x: t_ = (ax - col) / (low_x - col); return low + (bt + 0.165 - low) * math.sqrt(max(0.0, 1 - t_ * t_))
        if ax < side_x: t_ = (ax - low_x) / (side_x - low_x); return low + (ua - 0.092 - low) * t_ * t_ * (3 - 2 * t_)
        return ua - 0.092
    # smooth the nipples out of the body surface (always under the bra)
    bmn = bmesh.new(); bmn.from_mesh(body.data)
    for side in ("L", "R"):
        tip = rig.data.bones["breast." + side].tail_local
        loc = [v for v in bmn.verts if (v.co - tip).length < 0.04]
        for _ in range(80):
            upd = {v: sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) for v in loc}
            for v, c in upd.items():
                w = 0.8 * max(0.0, 1 - (v.co - tip).length / 0.04) ** 0.5
                v.co = v.co * (1 - w) + c * w
    bmn.to_mesh(body.data); bmn.free()
    tips = [(rig.data.bones["breast." + k].tail_local.copy(), 0.075) for k in "LR"]
    shell(body, "Bra", bra_m, bt - 0.100, nb - 0.05, bra_top, xmax=0.19, push=0.004, exclude=ARM, smooth=90, free_spots=tips)
    bridge_bra(bpy.data.objects["Bra"], rig, bt)
    for sgn in (1, -1): strap(body, rig, bra_m, sgn, SX, bt, nb, yc, neck_y)
    shell(body, "BraBand", bra_m, bt - 0.104, bt - 0.071, None,      # its top edge sits at the fold under the bust
           xmax=0.19, push=0.0085, thick=0.003, exclude=ARM, smooth=3)
    cover(bpy.data.objects["BraBand"], bpy.data.objects["Bra"], gap=0.0045)   # in front of the cups' 2.5 mm thick fabric: with less,
                                                                                   # the cups' lower curves showed through the band
    from mathutils.bvhtree import BVHTree
    hips = (rig.data.bones["upperleg01.L"].head_local + rig.data.bones["upperleg01.R"].head_local) / 2
    crotch = hips + Vector((0, 0, -0.07))
    # the leggings followed the skin into the front of the crotch (a camel toe) and into the top of the cleft between
    # the buttocks (a dark hole under the waistband): fabric bridges both
    bmc = bmesh.new(); bmc.from_mesh(body.data); tc = BVHTree.FromBMesh(bmc); bmc.free()
    front = tc.ray_cast(hips + Vector((0, -0.5, -0.04)), Vector((0, 1, 0)))[0]
    back = tc.ray_cast(hips + Vector((0, 0.5, -0.03)), Vector((0, -1, 0)))[0]          # (cleft 25 mm deep -> 10)
    shell(body, "Leggings", leg_m, ft + 0.033, nv + 0.03, None, xmax=0.26, push=0.003,
          free_spots=[(crotch, 0.055), (front, 0.04), (back, 0.08)], smooth=25)   # a wider crotch zone bridged the gap
                                                                                    # between the upper thighs
    lg = bpy.data.objects["Leggings"]
    # the waistband hugs the waist: its top WAIST_HUG[0] draws in to WAIST_HUG[1] over the skin (3-7 mm out, plus the
    # fabric's 2.5 mm, its top edge stood off the waist as a cuff, most of all bent forward in downward dog)
    bmw = bmesh.new(); bmw.from_mesh(body.data); skin = BVHTree.FromBMesh(bmw); bmw.free()
    top = max(v.co.z for v in lg.data.vertices)
    for v in lg.data.vertices:
        t = min(max(1.0 - (top - v.co.z) / WAIST_HUG[0], 0.0), 1.0)
        hit, n_, _, d_ = skin.find_nearest(v.co)
        if t > 0 and hit is not None and d_ > WAIST_HUG[1]:
            v.co = v.co.lerp(hit + n_.normalized() * WAIST_HUG[1], t * t * (3 - 2 * t))
    band = lg.data.attributes.new("waistband", "FLOAT", "POINT")
    for v in lg.data.vertices:                      # 1 above the waistband seam, 0 below (rest pose, follows deformation)
        seam = nv - 0.045 - 0.022 * max(0.0, 1.0 - abs(v.co.x) / 0.11)       # dips to a V at the centre, front and back
        band.data[v.index].value = min(max((v.co.z - seam) / 0.004 + 0.5, 0.0), 1.0)

WAIST_HUG = (0.025, 0.0008)

def shot(path, target, dist, ang=0.0, elev=0.0, res=(700, 700), lens=85, samples=64):
    """Render from an orbit angle (0 = front) around a world-space target point."""
    sc = bpy.context.scene; cam = sc.camera
    a, e = math.radians(ang), math.radians(elev)
    view = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = Vector(target) + view * dist
    cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens; cam.data.sensor_fit = "AUTO"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.cycles.samples = samples; sc.render.filepath = path
    bpy.ops.render.render(write_still=True)

def head_point(rig):
    b = rig.data.bones["head"]
    return rig.matrix_world @ ((b.head_local + b.tail_local) / 2)


# ------------------------------------------------------------------ hairstyle: bun + see-through bangs
NAPE_DROP = 0.072          # nape hairline: this far below the eye line at the centre, rising toward the ears

def scalp_cap(body, rig, cap):
    """Under-layer for the strand hair: a copy of the scalp itself (the body faces the fitted MakeHuman hair covers),
    1.2 mm above the skin. The MakeHuman cap is too coarse for the job: between its vertices it dips under the skin,
    its ponytail leaves a hole at the back of the head, it reaches far down the neck and some of its faces point
    inward (strands rooted there grew into the head). The object keeps its name and material; only the mesh changes."""
    from mathutils.bvhtree import BVHTree
    ez, ey = eye_level(body); me = body.data
    bmo = bmesh.new(); bmo.from_mesh(cap.data); cover = BVHTree.FromBMesh(bmo); bmo.free()
    bm = bmesh.new(); bm.from_mesh(me); bm.normal_update(); bm.verts.ensure_lookup_table(); skin = BVHTree.FromBMesh(bm)
    def nape(x): return ez - NAPE_DROP + 0.020 * min(1.0, abs(x) / 0.055) ** 2
    def is_ear(c):          # from an ear vertex a ray toward the head crosses open air before it meets skin again
        if not (ez - 0.08 < c.z < ez + 0.02 and abs(c.x) > 0.05 and ey + 0.04 < c.y < ey + 0.12): return False
        d = Vector((-1.0 if c.x > 0 else 1.0, 0, 0)); h = skin.ray_cast(c + d * 0.0005, d)
        return h[0] is not None and 0.001 < h[3] < 0.03
    keep = set(); barred = set()
    for v in bm.verts:
        c = v.co
        if c.z < ez - 0.09: barred.add(v.index); continue
        q = cover.find_nearest(c, 0.012)[0]; ok = False
        if q is not None:                                             # covered: the old cap lies just above this vertex
            off = q - c; up = off.dot(v.normal); ok = abs(up) < 0.006 and (off - v.normal * up).length < 0.003
        if c.y > ey + 0.135 and c.z > ez - 0.03: ok = True            # back of the skull (the ponytail hole)
        if (c.y > ey + 0.09 and c.z < nape(c.x)) or is_ear(c): barred.add(v.index); continue     # nape hairline, ears
        if ok: keep.add(v.index)
    # close the gaps between the old cap's separate sheets (grow two rings, shrink two rings): they showed as bare wedges
    def ring(sel): return {e.other_vert(bm.verts[i]).index for i in sel for e in bm.verts[i].link_edges}
    grown = set(keep)
    for _ in range(2): grown |= ring(grown) - barred
    for _ in range(2): grown -= ring({v.index for v in bm.verts} - grown - barred)
    print("scalp cap: closing added", len(grown - keep), "verts")
    keep |= grown
    faces = [f for f in bm.faces if all(v.index in keep for v in f.verts)]
    # largest connected patch only (stray faces on the neck or behind the ears are dropped)
    fset = set(faces); seen = set(); best = []
    for f in faces:
        if f in seen: continue
        comp = []; stack = [f]; seen.add(f)
        while stack:
            a = stack.pop(); comp.append(a)
            for e in a.edges:
                for b in e.link_faces:
                    if b in fset and b not in seen: seen.add(b); stack.append(b)
        if len(comp) > len(best): best = comp
    used = sorted({v.index for f in best for v in f.verts}); remap = {i: k for k, i in enumerate(used)}
    nm = bpy.data.meshes.new("HairCap")
    nm.from_pydata([bm.verts[i].co + bm.verts[i].normal * 0.0012 for i in used], [], [[remap[v.index] for v in f.verts] for f in best])
    bm.free(); nm.update()
    for poly in nm.polygons: poly.use_smooth = True
    old = cap.data
    for m in old.materials: nm.materials.append(m)
    cap.data = nm; bpy.data.meshes.remove(old)
    cap.vertex_groups.clear()                                         # skinned exactly like the scalp it copies
    for i in used:
        for ge in me.vertices[i].groups:
            name = body.vertex_groups[ge.group].name
            (cap.vertex_groups.get(name) or cap.vertex_groups.new(name=name)).add([remap[i]], ge.weight, "REPLACE")
    bsub = next(m for m in body.modifiers if m.type == "SUBSURF")
    for m in cap.modifiers:
        if m.type == "SUBSURF": m.levels, m.render_levels = bsub.levels, bsub.render_levels     # same limit surface as the skin
    print("scalp cap", len(nm.vertices), "verts", len(nm.polygons), "faces")
    return cap


HAIR_STYLE = "ponytail"    # "ponytail" (high, wavy, as in the second reference sheet) or "bun"
PONYTAIL = dict(elev_deg=30.0, length=0.38, point=0.32, locks=90, strands=64000, spread=0.14, stiff=0.01, bend=(0.35, 0.35), margin=0.030,
                girth=0.022, widen=1.35, cohesion=0.35, wave=0.007, wavelength=0.13, phase=0.35, radius=0.00007, lift=-0.70, flick=0.05,
                lock=(0.005, 0.011), keep=0.75)
# spread / lift / stiff decide the silhouette: with spread 0.48, lift 0.45 and stiff 0.10 the tail stood up like a fountain;
# with spread 0.38 and girth 0.030 it read from behind as a wide veil over the head, not a tail. lock: a lock's width at
# the tie and its widest; keep: the shortest strand's share of its lock; point: how much shorter the tail's outer locks
# are than its middle ones (all one length, the tail ended in a straight cut). Strands are about twice real hair's radius: at
# real thickness and this count the tail rendered as a grey haze. bend: gravity's pull per step at the tie and the
# extra it gains over `stiff` metres -- the tail arcs over within ~6 cm of the tie (with 0.05 + 0.30 * (run / 0.09)^2 it
# ran out 10 cm level, a flat-topped block, then dropped at a right angle; with lift -0.10, stiff 0.05 and bend 0.10 at the
# tie it rose over the tie and curled down, a hollow loop from the side with the sky through it). widen: the tail's width across the back
# where it falls (from behind it read as a thin strip); phase: how far the locks' waves drift apart (at 0.6 the tail
# split into separate wavy ropes); cohesion: how much of each lock's own way it keeps past the tie

PONY_FLOOR = 0.004   # the ponytail's strands stay this far over the ground (z = 0)

def make_ponytail(rig, tie, direction):
    """Hair tie plus the tail. The tail is laid out by style_ponytail() for the pose the character is in."""
    rig["pony_tie"] = tuple(tie); rig["pony_dir"] = tuple(direction)             # rest (armature) space
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0165, minor_radius=0.0042, major_segments=32, minor_segments=10)
    t = bpy.context.object; t.name = "HairTie"
    R = direction.to_track_quat("Z", "Y").to_matrix().to_4x4(); R.translation = tie + direction * 0.016
    for v in t.data.vertices: v.co = R @ v.co
    for poly in t.data.polygons: poly.use_smooth = True
    m = bpy.data.materials.new("HairTie"); m.use_nodes = True; b = principled(m)
    b.inputs["Base Color"].default_value = (0.035, 0.016, 0.012, 1); b.inputs["Roughness"].default_value = 0.85
    t.data.materials.append(m)
    g = t.vertex_groups.new(name="head"); g.add(list(range(len(t.data.vertices))), 1.0, "REPLACE")
    t.parent = rig; md = t.modifiers.new("Armature", "ARMATURE"); md.object = rig
    return style_ponytail()


AI_HAIR_MARGIN = 0.008    # clearance from an AI head's hair surface (it is already the outside of the hair, not the scalp)

def style_ponytail(seed=17):
    """(Re)lay the ponytail for the pose the character is in. Locks leave the tie along its direction, stay stiff
    for a few centimetres, then bend under gravity and rest on the head, neck and back; strands fill each lock and
    fall in loose waves. Parented to the head, so it must be laid again after every pose change: mhpose.ground()
    does that. A tail laid for one pose and merely carried by the head would stick out stiffly in an inverted pose."""
    import random
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]; P = PONYTAIL; rnd = random.Random(seed)
    if "pony_tie" not in rig.keys(): return None
    off = [(m, m.show_viewport) for m in body.modifiers if m.type in ("MASK", "SUBSURF")]
    for m, _ in off: m.show_viewport = False                    # collide with the whole body, also where clothes hide it
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get(); be = body.evaluated_get(dg); me = be.to_mesh()
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(be.matrix_world); bvh = BVHTree.FromBMesh(bm); bm.free(); be.to_mesh_clear()
    for m, v in off: m.show_viewport = v
    pb = rig.pose.bones["head"]; rest = rig.data.bones["head"]
    M = rig.matrix_world @ pb.matrix @ rest.matrix_local.inverted()             # rest space -> world, for things on the head
    tie = M @ Vector(rig["pony_tie"]); d0 = (M.to_3x3() @ Vector(rig["pony_dir"])).normalized(); tie = tie + d0 * 0.016
    ai_kd = None; ai = bpy.data.objects.get("AIBody")           # the AI model's head (ai_body.py): collide with it too
    if ai is not None and not ai.hide_render and "headrigid" in ai.data.attributes:
        from mathutils import kdtree
        import numpy as np
        n = len(ai.data.vertices); co = np.empty(n * 3); nr = np.empty(n * 3); hr = np.empty(n)
        ai.data.vertices.foreach_get("co", co); ai.data.vertices.foreach_get("normal", nr)
        ai.data.attributes["headrigid"].data.foreach_get("value", hr)
        Mh = np.array(M); co = co.reshape(-1, 3) @ Mh[:3, :3].T + Mh[:3, 3]; nr = nr.reshape(-1, 3) @ Mh[:3, :3].T
        ids = np.nonzero(hr > 0.5)[0][::3]                       # only what moves with the head bone (rest space -> M)
        hc = (np.array(rig.matrix_world @ pb.head) + np.array(rig.matrix_world @ pb.tail)) / 2
        nr *= np.where(((co - hc) * nr).sum(1) < 0, -1.0, 1.0)[:, None]     # a third of its faces face inward: away
        ai_kd = kdtree.KDTree(len(ids))                          # from the head, or the tail was pulled onto it
        for i in ids: ai_kd.insert(co[i], int(i))
        ai_kd.balance(); ai_n = nr
    def collide(p):                                              # under the floor (downward dog: the tail reached the
        q, n = collide_body(p)                                   # mat and went through it): onto it
        return (Vector((q.x, q.y, PONY_FLOOR)), Vector((0, 0, 1))) if q.z < PONY_FLOOR else (q, n)
    def collide_body(p):                                         # inside the body or too close: onto its surface
        hit = bvh.find_nearest(p); margin = P["margin"]
        if ai_kd is not None:
            c_, i_, d_ = ai_kd.find(p)
            if hit[0] is None or d_ < hit[3]: hit = (c_, Vector(ai_n[i_]).normalized(), i_, d_); margin = AI_HAIR_MARGIN
        if hit[0] is not None:
            away = p - hit[0]
            if away.dot(hit[1]) < 0 or away.length < margin: return hit[0] + hit[1] * margin, hit[1]
        return p, None
    up_h = (M.to_3x3() @ Vector((0, 0, 1))).normalized(); d0 = (d0 + up_h * P["lift"]).normalized()      # leaves the tie rising a little
    g = Vector((0, 0, -1)); steps = 32
    def side_of(d):                                              # two unit vectors across the direction d
        u = d.cross(Vector((1, 0, 0)))
        if u.length < 0.2: u = d.cross(Vector((0, 1, 0)))
        u.normalize(); return u, d.cross(u).normalized()
    import numpy as np
    back = Vector((d0.x, d0.y, 0.0)); back = back.normalized() if back.length > 1e-4 else Vector((0, 1, 0))     # away from the head, level
    K = P["locks"]; LP = np.zeros((K, steps + 1, 3)); LD = np.zeros((K, steps + 1, 3)); LU = np.zeros((K, steps + 1, 3)); LV = np.zeros((K, steps + 1, 3))
    meta = np.zeros((K, 4))                                      # length, wave phase, wave amplitude, wavelength
    phase0 = rnd.uniform(0, 6.28); place = np.zeros((K, 2))
    for j in range(K):
        u0, v0 = side_of(d0); a = rnd.uniform(0, 2 * math.pi); r = math.sqrt(rnd.random())
        d = (d0 + (u0 * math.cos(a) + v0 * math.sin(a)) * r * P["spread"]).normalized()
        p = tie + (u0 * math.cos(a) + v0 * math.sin(a)) * r * 0.009
        L = P["length"] * rnd.uniform(0.88, 1.0) * (1 - P["point"] * r * r); ds = L / steps; pts = [p.copy()]; dirs = [d.copy()]
        for k in range(steps):
            run = (k + 1) * ds
            bend = P["bend"][0] + P["bend"][1] * min(1.0, run / P["stiff"])    # held by the tie, then gravity takes over
            d = (d + g * bend).normalized()
            if run > 0.75 * L: d = (d + back * P["flick"] * ((run / L - 0.75) / 0.25)).normalized()   # the ends turn out a little
            p = p + d * ds; p, n_ = collide(p)
            if n_ is not None: d = (d - n_ * min(0.0, d.dot(n_))).normalized()
            pts.append(p.copy()); dirs.append(d.copy())
        for k in range(steps + 1):
            u, v = side_of(dirs[k]); LP[j, k] = pts[k]; LD[j, k] = dirs[k]; LV[j, k] = v
            wd = back - dirs[k] * back.dot(dirs[k])                              # the whole tail waves front to back together,
            LU[j, k] = (wd.normalized() * 0.85 + u * rnd.uniform(-0.5, 0.5)).normalized() if wd.length > 0.2 else u   # each lock a little off
        meta[j] = (L, phase0 + rnd.gauss(0, P["phase"]), rnd.uniform(0.6, 1.0) * P["wave"], P["wavelength"] * rnd.uniform(0.9, 1.1))
        place[j] = (math.cos(a) * r, math.sin(a) * r)             # where this lock sits in the tail (unit disc)
    # the locks hold together as one tail: past the tie they draw in towards their mean path (laid apart on the back of
    # the head, they slid off it to either side and the tail fell as two ropes)
    x_ = np.minimum(1.0, np.arange(steps + 1) / steps / 0.3); ck = 1.0 - (1.0 - P["cohesion"]) * x_ * x_ * (3 - 2 * x_)
    mean = LP.mean(0); LP = mean + (LP - mean) * ck[None, :, None]
    for j in range(K):
        for k in range(1, steps + 1): LP[j, k] = collide(Vector(LP[j, k]))[0]
    # strands: each belongs to a lock, sits somewhere in its cross-section and shares its wave (vectorised)
    rs = np.random.default_rng(seed); N = P["strands"]; n_pts = 22
    lk = rs.integers(0, K, N); ang = rs.uniform(0, 2 * np.pi, N); rr = np.sqrt(rs.uniform(0, 1, N)); keep = rs.uniform(P["keep"], 1.0, N)
    Ls, ph, amp, wl = (meta[lk, c] for c in range(4)); ph2 = ph + rs.normal(0, 0.2, N)
    R3 = np.array(rig.matrix_world.inverted())[:3]; out = np.zeros((N, n_pts, 3)); radii = np.zeros((N, n_pts))
    for k in range(n_pts):
        s_ = keep * k / (n_pts - 1); f = s_ * steps; i = np.minimum(f.astype(int), steps - 1); fr = (f - i)[:, None]
        c = LP[lk, i] * (1 - fr) + LP[lk, i + 1] * fr; wdir = LU[lk, i]; v = LV[lk, i]; u = np.cross(v, LD[lk, i])
        width = P["lock"][0] + P["lock"][1] * np.sin(np.pi * np.minimum(1.0, s_ * 1.6) ** 0.7) * (1 - 0.5 * s_)     # lock: thin at the tie, full, thin tip
        w = amp * np.minimum(1.0, s_ * 3.0) * np.sin(2 * np.pi * s_ * Ls / wl + ph2)
        gs = np.minimum(1.0, s_ / 0.38); girth = P["girth"] * gs * gs * (3 - 2 * gs) * (1 - 0.55 * np.maximum(0.0, s_ - 0.45) / 0.55)   # gathered at the tie, full, tapering
        ws = np.minimum(1.0, s_ / 0.5); wide = 1.0 + (P["widen"] - 1.0) * ws * ws * (3 - 2 * ws)          # v: across the back
        q = (c + (u * place[lk, 0][:, None] + v * (place[lk, 1] * wide)[:, None]) * girth[:, None]
             + (u * np.cos(ang)[:, None] + v * np.sin(ang)[:, None]) * (rr * width)[:, None] + wdir * w[:, None])
        out[:, k] = q @ R3[:, :3].T + R3[:, 3]; radii[:, k] = P["radius"] * (1 - 0.6 * k / (n_pts - 1))
    pos = out.reshape(-1).tolist(); rad = radii.reshape(-1).tolist(); sizes = [n_pts] * N
    old = bpy.data.objects.get("Ponytail")
    if old is not None:
        od = old.data; bpy.data.objects.remove(old); bpy.data.hair_curves.remove(od)
    return _curves("Ponytail", sizes, pos, rad, bpy.data.materials.get("PonyHair") or hair_bsdf_material("PonyHair"), rig)


def make_bun_and_bangs(body, rig, hair, hmat):
    hb = rig.data.bones["head"]; hz0, hz1 = hb.head_local.z, hb.tail_local.z; hy = hb.head_local.y
    # 1) cut the ponytail tail: hair far from the scalp, behind and below the crown
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(body.data); scalp = BVHTree.FromBMesh(bmb); bmb.free()
    bm = bmesh.new(); bm.from_mesh(hair.data)
    drop = []
    for v in bm.verts:
        if v.co.y > hy + 0.02 and v.co.z < hz0 + 0.13:
            near = scalp.find_nearest(v.co)
            if near[0] is not None and near[3] > 0.022: drop.append(v)
    bmesh.ops.delete(bm, geom=drop, context="VERTS"); bm.to_mesh(hair.data); bm.free()
    _islands_keep(hair, lambda pts: len(pts) > 40 and max(c.z for c in pts) > hz0 + 0.05
                  and not (min(c.y for c in pts) > hy + 0.03 and max(c.z for c in pts) < hz0 + 0.14))
    # the cap becomes a tight under-layer 1.5 mm above the scalp, so its edges never stick out at the hairline
    for v in hair.data.vertices:
        hit, nrm, _i, _d = scalp.find_nearest(v.co)
        if hit is not None: v.co = hit + nrm * 0.0015
    scalp_cap(body, rig, hair)
    # 2) where the combed-back hair gathers: the bun, or the small knot under the ponytail's tie (object "Bun" either way)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=1, location=(0, 0, 0))
    bun = bpy.context.object; bun.name = "Bun"
    if HAIR_STYLE == "ponytail":
        ez_, ey_ = eye_level(body); a_ = math.radians(PONYTAIL["elev_deg"])
        tie_dir = Vector((0, math.cos(a_), math.sin(a_)))                       # from the middle of the head, up and back
        centre = scalp.ray_cast(Vector((0, ey_ + 0.090, ez_ + 0.03)), tie_dir)[0] + tie_dir * 0.010
        radii = (0.019, 0.017, 0.019)
    else:
        centre = Vector((0, hy + 0.085, hz0 + 0.105)); radii = (0.042, 0.036, 0.038)
    for v in bun.data.vertices:
        v.co = centre + Vector((v.co.x * radii[0], v.co.y * radii[1], v.co.z * radii[2]))
    uvl = bun.data.uv_layers.active.data
    for poly in bun.data.polygons:
        for li in poly.loop_indices:
            u, vv = uvl[li].uv
            uvl[li].uv = (0.12 + 0.22 * u, 0.40 + 0.35 * vv)         # brown strand area of the cap
    bun.data.materials.append(hmat)
    for p in bun.data.polygons: p.use_smooth = True
    g = bun.vertex_groups.new(name="head"); g.add(list(range(len(bun.data.vertices))), 1.0, "REPLACE")
    bun.parent = rig; md = bun.modifiers.new("Armature", "ARMATURE"); md.object = rig
    # 3) bangs: real strand hair grown from the front hairline
    make_curve_bangs(body, rig)
    if HAIR_STYLE == "ponytail": make_ponytail(rig, centre, tie_dir)
    else: make_bun_strands(rig, bpy.data.objects["Bun"])
    make_side_wisps(body, rig)
    groom_scalp(body, rig, hair, bpy.data.objects["Bun"])


def eye_level(body):
    eyes = bpy.data.objects["Eyes"]
    zs = [v.co.z for v in eyes.data.vertices]; ys = [v.co.y for v in eyes.data.vertices]
    return sum(zs) / len(zs), min(ys)


def relay_bound_curves():
    """Hair bound to a mesh's surface (_nape_hair in ai_body.py) is laid onto that mesh as it is posed now. Such a
    curves object names the mesh in its property 'bind_surface' and carries, per point, a triangle of it (bind_v0-2),
    barycentric weights (bind_w) and a height above it (bind_off), all from the rest pose. It has no parent: world
    space. Its strands cross the head and neck bones' weights, so neither bone could carry it."""
    import numpy as np
    for ob in bpy.data.objects:
        surf = bpy.data.objects.get(ob.get("bind_surface", "")) if ob.type == "CURVES" else None
        if surf is None: continue
        hidden = surf.hide_viewport; surf.hide_viewport = False; bpy.context.view_layer.update()
        ev = surf.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
        X = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", X); ev.to_mesh_clear(); surf.hide_viewport = hidden
        M = np.array(surf.matrix_world); X = X.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        at = ob.data.attributes; n = len(ob.data.points)
        v = np.empty((3, n), np.int64); w = np.empty(n * 3); off = np.empty(n)
        for k in range(3): at["bind_v%d" % k].data.foreach_get("value", v[k])
        at["bind_w"].data.foreach_get("vector", w); at["bind_off"].data.foreach_get("value", off); w = w.reshape(-1, 3)
        A, B, C = X[v[0]], X[v[1]], X[v[2]]
        nn = np.cross(B - A, C - A); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
        P = A * w[:, :1] + B * w[:, 1:2] + C * w[:, 2:] + nn * off[:, None]
        ob.matrix_world = Matrix.Identity(4); ob.data.position_data.foreach_set("vector", P.ravel()); ob.data.update_tag()


def _bone_follow(ob, rig, bone):
    pb = rig.pose.bones[bone]
    ob.parent = rig; ob.parent_type = "BONE"; ob.parent_bone = bone
    bone_world = rig.matrix_world @ pb.matrix @ Matrix.Translation((0, pb.length, 0))
    ob.matrix_parent_inverse = bone_world.inverted() @ rig.matrix_world

def make_bun_strands(rig, bun, n=3200, seed=5):
    """A twisted rope of hair coiled from the outside in: reads as a real chignon, not a ball."""
    import random
    rnd = random.Random(seed)
    vs = [v.co for v in bun.data.vertices]
    c = sum(vs, Vector()) / len(vs)
    br = max((v - c).length for v in vs)
    head = rig.data.bones["head"]
    axis = (c - (head.head_local + head.tail_local) / 2); axis.normalize()      # points away from the skull
    t1 = axis.cross(Vector((0, 0, 1))); t1.normalize(); t2 = axis.cross(t1)
    rope = br * 0.42; turns = 2.2; steps = 70
    pos, rad = [], []
    for _ in range(n):
        phi0 = rnd.uniform(0, 2 * math.pi); rr = rope * math.sqrt(rnd.random()); start = rnd.uniform(0, 0.25)
        for k in range(steps):
            t = start + (1 - start) * k / (steps - 1)
            th = t * turns * 2 * math.pi
            R = br * 0.85 * (1 - 0.92 * t)
            depth = math.sqrt(max(br * br - R * R, 0)) * 0.92 + rope * 0.25 - br * 0.12
            centre = c + (t1 * math.cos(th) + t2 * math.sin(th)) * R + axis * depth
            radial = (t1 * math.cos(th) + t2 * math.sin(th))
            phi = phi0 + th * 1.6                                   # twist of the rope
            off = (radial * math.cos(phi) + axis * math.sin(phi)) * rr
            pos.extend(centre + off); rad.append(0.000045)
    hc = bpy.data.hair_curves.new("BunStrands"); hc.add_curves([steps] * n)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(hair_bsdf_material("BunHair"))
    ob = bpy.data.objects.new("BunStrands", hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, "head")
    # the sphere becomes a dark core
    m = bun.data.materials[0]
    return ob

# ------------------------------------------------------------------ likeness: match the reference face
REF = os.path.join(HERE, "ref_delit.png")
# vertical face proportions measured on the reference (pixels); mouth = lip line of a relaxed mouth (eye-to-mouth = 1.0 IPD)
PHOTO = dict(W=1048, H=1562, cx=525, eye=204, E=58.0, nose=240, mouth=262, chin=306)

def _bl2mh(v): return [v.x * 10, v.z * 10, -v.y * 10]

def face_landmarks(P, groups):
    R = json.load(open(os.path.join(DATA, "rigs/standard/rig.default.json")))
    el = group_center(P, groups, "joint-l-eye"); er = group_center(P, groups, "joint-r-eye")
    def bpos(name, end):
        spec = R[name][end]
        if spec["strategy"] == "CUBE": return group_center(P, groups, spec["cube_name"])
        if spec["strategy"] == "VERTEX": return mh2bl(P[spec["vertex_index"]])
        c = Vector()
        for i in spec["vertex_indices"]: c += Vector(P[i])
        return mh2bl(c / len(spec["vertex_indices"]))
    mouth = (bpos("oris05", "tail").z + bpos("oris01", "tail").z) / 2
    V = [mh2bl(p) for p in P]
    ez = (el.z + er.z) / 2; E = (el - er).length; eyf = min(el.y, er.y)
    mid = [v for v in V if abs(v.x) < 0.004 and ez - 0.16 < v.z < ez - 0.02 and v.y < eyf]
    nose = min((v for v in mid if v.z > ez - 0.06), key=lambda v: v.y).z
    chin = min((v for v in mid if v.y < eyf + 0.01), key=lambda v: v.z).z
    return dict(ez=ez, E=E, nose=nose, mouth=mouth, chin=chin, eyf=eyf)

JAW_NARROW = 0.05          # the lower face narrows by this fraction toward the chin; negative = fuller jaw and cheeks

def slim_jaw(P, groups):
    """Narrow (or, with a negative amount, fill out) the face smoothly from below the cheekbones to the chin;
    fades out toward the ears and into the neck."""
    if not JAW_NARROW: return
    lm = face_landmarks(P, groups); ez, eyf, chin = lm["ez"], lm["eyf"], lm["chin"]
    def sm(x, a, b):
        t = max(0.0, min(1.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)
    for i, p in enumerate(P):
        v = mh2bl(p)
        if v.z > ez - 0.02 or v.z < chin - 0.035 or v.y > eyf + 0.125: continue
        w = sm(ez - 0.022 - v.z, 0.0, 0.045) * (1 - sm(chin - v.z, 0.0, 0.035)) * (1 - sm(v.y, eyf + 0.085, eyf + 0.125))
        v.x *= 1 - JAW_NARROW * w
        P[i] = _bl2mh(v)

def warp_face(P, groups):
    """Shorten/lengthen the lower face so nose, mouth and chin sit where the photo has them."""
    lm = face_landmarks(P, groups); ez, E = lm["ez"], lm["E"]
    k = E / PHOTO["E"]
    src = [0.0, lm["nose"] - ez, lm["mouth"] - ez, lm["chin"] - ez]
    dst = [0.0] + [-(PHOTO[n] - PHOTO["eye"]) * k for n in ("nose", "mouth", "chin")]
    def f(dz):
        if dz >= 0: return dz
        for (a0, b0), (a1, b1) in zip(zip(src, dst), list(zip(src, dst))[1:]):
            if a1 <= dz <= a0: return b0 + (b1 - b0) * (dz - a0) / (a1 - a0)
        return dz + (dst[-1] - src[-1])
    fade_lo = lm["chin"] - 0.09
    for i, p in enumerate(P):
        v = mh2bl(p); dz = v.z - ez
        if dz >= 0 or v.z < fade_lo or abs(v.x) > 0.11: continue
        w = 1.0 if v.z >= lm["chin"] else max(0.0, 1 - (lm["chin"] - v.z) / 0.09)
        nz = ez + f(dz) if v.z >= lm["chin"] else v.z + (dst[-1] - src[-1]) * w
        v.z = nz if v.z >= lm["chin"] else nz
        P[i] = _bl2mh(v)
    return lm, dict(src=src, dst=dst)

def photo_uv_and_mask(body, rig, P, groups):
    lm = face_landmarks(P, groups)
    k = PHOTO["E"] / lm["E"]
    me = body.data
    uvl = me.uv_layers.new(name="photo")
    mask = me.attributes.new("photomask", "FLOAT", "POINT")
    mouth = me.attributes.new("mouthzone", "FLOAT", "POINT")
    vals = []
    for v in me.vertices:
        px = PHOTO["cx"] + v.co.x * k
        py = PHOTO["eye"] - (v.co.z - lm["ez"]) * k
        # ellipse around the face, feathered; above the brows the real bangs take over
        e = ((px - PHOTO["cx"]) / 50.0) ** 2 + ((py - 246) / 62.0) ** 2
        m = max(0.0, min(1.0, (1.0 - e) / 0.45))
        m *= max(0.0, min(1.0, (py - 182) / 10.0))
        facing = max(0.0, min(1.0, (-v.normal.y - 0.35) / 0.35))
        em_ = ((px - PHOTO["cx"]) / 46.0) ** 2 + ((py - PHOTO["mouth"]) / 12.0) ** 2
        if em_ < 1.0: facing = 1.0                # lips and the slit between them take the photo too
        m *= facing
        m *= 1.0 if v.co.y < lm["eyf"] + 0.05 else 0.0
        vals.append((px, py, m))
        mask.data[v.index].value = m
        em2 = ((px - PHOTO["cx"]) / 38.0) ** 2 + ((py - PHOTO["mouth"]) / 13.0) ** 2
        mouth.data[v.index].value = 0.0
        keep = min(1.0, max(0.0, (em2 - 0.7) / 0.6))                          # lips: 3D + skin texture
        for ex in (496, 554):                                                  # eyes and lids: 3D eyes
            ee = ((px - ex) / 17.0) ** 2 + ((py - PHOTO["eye"]) / 10.0) ** 2
            keep = min(keep, max(0.0, min(1.0, (ee - 0.8) / 0.7)))
        mask.data[v.index].value = m * keep
    for poly in me.polygons:
        for li, vi in zip(poly.loop_indices, poly.vertices):
            px, py, _ = vals[vi]
            uvl.data[li].uv = (px / PHOTO["W"], 1 - py / PHOTO["H"])
    me.uv_layers.active = me.uv_layers["UVMap"]
    # material: MH skin (tinted toward the photo's tone) mixed with the photo by the mask
    m = me.materials[0]; nt = m.node_tree; b = principled(m)
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    uvs = nt.nodes.new("ShaderNodeUVMap"); uvs.uv_map = "UVMap"; nt.links.new(uvs.outputs[0], tex.inputs[0])
    tint = nt.nodes.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs[0].default_value = 1
    tint.inputs[7].default_value = (1.04, 1.03, 1.10, 1)
    nt.links.new(tex.outputs["Color"], tint.inputs[6])
    ph = nt.nodes.new("ShaderNodeTexImage"); ph.image = img(REF); ph.extension = "EXTEND"
    uvp = nt.nodes.new("ShaderNodeUVMap"); uvp.uv_map = "photo"; nt.links.new(uvp.outputs[0], ph.inputs[0])
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "photomask"
    dt = nt.nodes.new("ShaderNodeTexImage"); dt.image = img(os.path.join(HERE, "ref_detail.png")); dt.extension = "EXTEND"
    nt.links.new(uvp.outputs[0], dt.inputs[0])
    dstr = nt.nodes.new("ShaderNodeMix"); dstr.data_type = "RGBA"; dstr.inputs[0].default_value = 0.6
    dstr.inputs[6].default_value = (0.5, 0.5, 0.5, 1); nt.links.new(dt.outputs["Color"], dstr.inputs[7])
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
    nt.links.new(tint.outputs[2], mul.inputs[6]); nt.links.new(dstr.outputs[2], mul.inputs[7])
    x2 = nt.nodes.new("ShaderNodeVectorMath"); x2.operation = "SCALE"; x2.inputs[3].default_value = 2.0
    nt.links.new(mul.outputs[2], x2.inputs[0])
    mz = nt.nodes.new("ShaderNodeAttribute"); mz.attribute_name = "mouthzone"
    fm = nt.nodes.new("ShaderNodeMix"); fm.data_type = "RGBA"; fm.name = "FaceColor"
    nt.links.new(mz.outputs["Fac"], fm.inputs[0]); nt.links.new(x2.outputs[0], fm.inputs[6]); nt.links.new(ph.outputs["Color"], fm.inputs[7])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.name = "FaceMix"
    nt.links.new(at.outputs["Fac"], mix.inputs[0]); nt.links.new(tint.outputs[2], mix.inputs[6]); nt.links.new(fm.outputs[2], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return lm


# ------------------------------------------------------------------ realism: skin and fabric shading
def _bump_chain(nt, bsdf, layers):
    """layers: list of (scale, strength, distance, detail, coords_socket). Chains Bump nodes into the normal."""
    prev = None
    for scale, strength, dist, detail, coords in layers:
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail; nz.inputs["Roughness"].default_value = 0.6
        if coords is not None: nt.links.new(coords, nz.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = strength; bp.inputs["Distance"].default_value = dist
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        if prev is not None: nt.links.new(prev.outputs["Normal"], bp.inputs["Normal"])
        prev = bp
    nt.links.new(prev.outputs["Normal"], bsdf.inputs["Normal"])
    return prev

def realism_materials():
    # skin: pores + unevenness, varied roughness, stronger subsurface
    m = bpy.data.materials["Skin"]; nt = m.node_tree; b = principled(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _bump_chain(nt, b, [(55.0, 0.05, 0.002, 4.0, tc.outputs["UV"]), (900.0, 0.06, 0.0004, 2.0, tc.outputs["UV"])])   # stronger pores sparkled along the silhouette
    rn = nt.nodes.new("ShaderNodeTexNoise"); rn.inputs["Scale"].default_value = 40.0; nt.links.new(tc.outputs["UV"], rn.inputs["Vector"])
    rr = nt.nodes.new("ShaderNodeMapRange"); rr.inputs[3].default_value = 0.38; rr.inputs[4].default_value = 0.58
    nt.links.new(rn.outputs["Fac"], rr.inputs[0]); nt.links.new(rr.outputs[0], b.inputs["Roughness"])
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.008; ao.samples = 8
    aor = nt.nodes.new("ShaderNodeMapRange"); aor.inputs[3].default_value = 0.86; aor.inputs[4].default_value = 1.0
    nt.links.new(ao.outputs["AO"], aor.inputs[0])
    src = b.inputs["Base Color"].links[0].from_socket
    aom = nt.nodes.new("ShaderNodeMix"); aom.data_type = "RGBA"; aom.blend_type = "MULTIPLY"; aom.inputs[0].default_value = 1.0
    nt.links.new(src, aom.inputs[6]); nt.links.new(aor.outputs[0], aom.inputs[7]); nt.links.new(aom.outputs[2], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 0.22          # more would wash out the shading that models the face
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.4, 0.25)
    b.inputs["Subsurface Scale"].default_value = 0.006
    b.inputs["Specular IOR Level"].default_value = 0.38
    # tone down the de-lit photo's extra warmth
    mixn = nt.nodes.get("FaceMix")
    if mixn is not None:
        hs = nt.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 0.9; hs.inputs["Value"].default_value = 0.92
        src = mixn.inputs[7].links[0].from_socket if mixn.inputs[7].links else None
        if src is not None:
            gain = nt.nodes.new("ShaderNodeMix"); gain.data_type = "RGBA"; gain.blend_type = "MULTIPLY"; gain.name = "PhotoGain"
            gain.inputs[0].default_value = 1.0; gain.inputs[7].default_value = (1, 1, 1, 1)
            nt.links.new(src, hs.inputs["Color"]); nt.links.new(hs.outputs["Color"], gain.inputs[6]); nt.links.new(gain.outputs[2], mixn.inputs[7])
    # leggings / waistband: vertical knit ribs + fuzz, soft sheen
    for name, ribs in (("Leggings", 2200.0), ):
        m = bpy.data.materials[name]; nt = m.node_tree; b = principled(m)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wv = nt.nodes.new("ShaderNodeTexWave"); wv.wave_type = "BANDS"; wv.bands_direction = "X"
        wv.inputs["Scale"].default_value = ribs; wv.inputs["Distortion"].default_value = 0.6
        nt.links.new(tc.outputs["UV"], wv.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.08; bp.inputs["Distance"].default_value = 0.0003
        nt.links.new(wv.outputs["Fac"], bp.inputs["Height"])
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 1500.0; nt.links.new(tc.outputs["UV"], nz.inputs["Vector"])
        bp2 = nt.nodes.new("ShaderNodeBump"); bp2.inputs["Strength"].default_value = 0.06; bp2.inputs["Distance"].default_value = 0.0002
        nt.links.new(nz.outputs["Fac"], bp2.inputs["Height"]); nt.links.new(bp.outputs["Normal"], bp2.inputs["Normal"])
        at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "waistband"
        seam = nt.nodes.new("ShaderNodeMapRange"); seam.inputs[1].default_value = 0.2; seam.inputs[2].default_value = 0.8
        nt.links.new(at.outputs["Fac"], seam.inputs[0])
        groove = nt.nodes.new("ShaderNodeMath"); groove.operation = "PINGPONG"; groove.inputs[1].default_value = 0.5
        nt.links.new(seam.outputs[0], groove.inputs[0])
        bp3 = nt.nodes.new("ShaderNodeBump"); bp3.inputs["Strength"].default_value = 0.6; bp3.inputs["Distance"].default_value = 0.002
        bp3.invert = True
        nt.links.new(groove.outputs[0], bp3.inputs["Height"]); nt.links.new(bp2.outputs["Normal"], bp3.inputs["Normal"])
        nt.links.new(bp3.outputs["Normal"], b.inputs["Normal"])
        sd = nt.nodes.new("ShaderNodeMapRange"); sd.inputs[1].default_value = 0.0; sd.inputs[2].default_value = 0.5      # the seam is a shade darker,
        sd.inputs[3].default_value = 1.0; sd.inputs[4].default_value = 0.6                                           # so its V shape reads from a distance
        nt.links.new(groove.outputs[0], sd.inputs[0])
        sm = nt.nodes.new("ShaderNodeMix"); sm.data_type = "RGBA"; sm.blend_type = "MULTIPLY"; sm.inputs[0].default_value = 1.0
        sm.inputs[6].default_value = b.inputs["Base Color"].default_value
        nt.links.new(sd.outputs[0], sm.inputs[7]); nt.links.new(sm.outputs[2], b.inputs["Base Color"])
        rg = nt.nodes.new("ShaderNodeMapRange"); rg.inputs[3].default_value = 0.72; rg.inputs[4].default_value = 0.6
        nt.links.new(at.outputs["Fac"], rg.inputs[0]); nt.links.new(rg.outputs[0], b.inputs["Roughness"])
        b.inputs["Sheen Weight"].default_value = 0.6
        b.inputs["Sheen Roughness"].default_value = 0.4; b.inputs["Sheen Tint"].default_value = (0.55, 0.55, 0.6, 1)
        b.inputs["Specular IOR Level"].default_value = 0.3
    m = bpy.data.materials["Bra"]; nt = m.node_tree; b = principled(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _bump_chain(nt, b, [(1800.0, 0.07, 0.0002, 2.0, tc.outputs["UV"])])
    b.inputs["Roughness"].default_value = 0.78; b.inputs["Sheen Weight"].default_value = 0.7
    b.inputs["Sheen Roughness"].default_value = 0.35; b.inputs["Specular IOR Level"].default_value = 0.3


# ------------------------------------------------------------------ realism: groomed strand hair over the scalp


def strap(body, rig, mat, sgn, sx, bt, nb, yc, neck_y, width=0.028, push=0.0045, samples=110):
    """A clean racerback strap: a ribbon that follows the skin from the cup over the shoulder to the back centre."""
    from mathutils.bvhtree import BVHTree
    from mathutils import kdtree, geometry
    bmb = bmesh.new(); bmb.from_mesh(body.data); surf = BVHTree.FromBMesh(bmb); bmb.free()
    def onskin(x, z, front):
        o = Vector((x, -0.6 if front else 0.6, z)); d = Vector((0, 1 if front else -1, 0))
        h = surf.ray_cast(o, d); return h[0]
    top_z = nb + 0.005
    # wide apart at the cups, closer together over the shoulders (measured on the reference: about 11 cm and 8.4 cm from
    # the centre line). Closer to the neck than that and the strap climbs the neck like a halter.
    guide = [onskin(sgn * (sx + 0.022), nb - 0.135, True), onskin(sgn * (sx + 0.012), nb - 0.06, True),
             None,
             onskin(sgn * (sx - 0.010), nb - 0.025, False), onskin(sgn * 0.034, bt + 0.155, False), onskin(sgn * 0.016, bt + 0.115, False)]
    # over the shoulder: drop a ray from above between front and back
    h = surf.ray_cast(Vector((sgn * (sx + 0.004), (guide[1].y + guide[3].y) / 2, nb + 0.05)), Vector((0, 0, -1)))   # start below the jaw, so the ray cannot land on the head
    guide[2] = h[0]
    pts = []
    for i in range(samples):
        t = i / (samples - 1) * (len(guide) - 1); k = min(int(t), len(guide) - 2); f = t - k
        p0 = guide[max(k - 1, 0)]; p1 = guide[k]; p2 = guide[k + 1]; p3 = guide[min(k + 2, len(guide) - 1)]
        q = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
        hit = surf.find_nearest(q); pts.append((hit[0], hit[1]))
    verts = []
    for i, (c, n) in enumerate(pts):
        tng = (pts[min(i + 1, samples - 1)][0] - pts[max(i - 1, 0)][0]).normalized()
        side = n.cross(tng).normalized()
        for sw in (-0.5, 0.5):
            q = c + side * width * sw
            hh = surf.find_nearest(q); verts.append(hh[0] + hh[1] * push)
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(samples - 1)]
    me = bpy.data.meshes.new("Strap"); me.from_pydata(verts, [], faces); me.update()
    for poly in me.polygons: poly.use_smooth = True
    me.materials.append(mat)
    ob = bpy.data.objects.new("Strap" + ("L" if sgn > 0 else "R"), me); bpy.context.scene.collection.objects.link(ob)
    # skin weights interpolated from the body surface (smooth, so the strap does not crumple)
    for g in body.vertex_groups: ob.vertex_groups.new(name=g.name)
    dt = ob.modifiers.new("WeightsFromBody", "DATA_TRANSFER"); dt.object = body
    dt.use_vert_data = True; dt.data_types_verts = {"VGROUP_WEIGHTS"}; dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"; dt.layers_vgroup_select_dst = "NAME"
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    arm_mods = [m for m in body.modifiers if m.type == "ARMATURE"]
    for m in arm_mods: m.show_viewport = False          # transfer from the rest shape
    bpy.context.view_layer.update()
    bpy.ops.object.modifier_apply(modifier=dt.name)
    for m in arm_mods: m.show_viewport = True
    ob.parent = rig; md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig
    md.use_deform_preserve_volume = True
    ob.modifiers.move(ob.modifiers.find("Armature"), 0)
    # keep the strap on the skin over the shoulder in every pose: skinning alone let it lift off the top of the shoulder
    # (the backdrop showed through the gap). Only the stretch over the shoulder is wrapped: nearer the bra the body is
    # masked, and snapping to the edge of that hole put steps into the strap's outline.
    wg = ob.vertex_groups.new(name="wrap")
    for i in range(samples):
        t = i / (samples - 1); a = min(1.0, max(0.0, (t - 0.20) / 0.15)); b = min(1.0, max(0.0, (0.80 - t) / 0.15))
        wg.add([2 * i, 2 * i + 1], a * a * (3 - 2 * a) * b * b * (3 - 2 * b), "REPLACE")
    sw = ob.modifiers.new("OnSkin", "SHRINKWRAP"); sw.target = body; sw.vertex_group = "wrap"
    sw.wrap_method = "PROJECT"; sw.use_negative_direction = True; sw.use_positive_direction = True      # along the strap's own
    sw.project_limit = 0.02; sw.offset = 0.0020     # normals: the outline keeps its shape (nearest-point wrapping shifted it sideways)
    sol = ob.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = 0.0025; sol.offset = 1
    sub = ob.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    return ob

# ------------------------------------------------------------------ realism: image-based studio lighting
KEY_WATTS = 62.0
EYE_LIGHT_WATTS = 5.0
PORTRAIT_LIGHTS = {   # name: (position, watts, size). Beauty ("butterfly") lighting: a soft key in front, well above the
    "Key": ((-0.35, -2.6, 3.2), KEY_WATTS, 1.8),     # face, shapes nose, cheekbones and jaw; a low fill in front lifts the
    "Fill": ((0.9, -2.8, 1.0), 18.0, 2.5),           # shadows. Further to the side one cheek goes dark and the skin looks blotchy;
                                                     # much higher and the brows shade the eyes.
    "Rim": ((0.5, 2.5, 2.5), 60.0, 2.0),
    "Back": ((-1.5, 2.5, 1.8), 30.0, 2.5),
}

def studio_lighting(strength=0.28, rotate_deg=110.0):
    """Studio HDRI as soft fill plus a key light; the camera sees a clean light-grey backdrop like the reference."""
    path = os.path.join(HERE, "dl/hdri/monochrome_studio_03_2k.hdr")
    hdr = bpy.data.images.get(os.path.basename(path)) or bpy.data.images.load(path)
    sc = bpy.context.scene; w = sc.world; nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rotate_deg)
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = hdr
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    light = nt.nodes.new("ShaderNodeBackground"); light.inputs["Strength"].default_value = strength
    nt.links.new(env.outputs["Color"], light.inputs["Color"])
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Color"].default_value = (0.93, 0.93, 0.92, 1); bg.inputs["Strength"].default_value = 1.45
    lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(light.outputs[0], mix.inputs[1]); nt.links.new(bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for name, (loc, watts, size) in PORTRAIT_LIGHTS.items():
        o = bpy.data.objects.get(name)
        if o is None: continue
        o.location = loc; o.data.energy = watts; o.data.size = size
        o.rotation_euler = (Vector((0, 0, 1.35)) - o.location).to_track_quat("-Z", "Y").to_euler()
    eye = bpy.data.objects.get("EyeLight")          # small light beside the lens: reflections only, for the catchlight in the eyes
    if eye is None:
        ld = bpy.data.lights.new("EyeLight", "AREA"); eye = bpy.data.objects.new("EyeLight", ld); sc.collection.objects.link(eye)
    eye.data.energy = EYE_LIGHT_WATTS; eye.data.size = 0.12; eye.parent = sc.camera
    eye.location = (-0.55, 0.65, 0.0); eye.rotation_euler = (0, 0, 0); eye.visible_diffuse = False   # small and off-axis:
    # a crisp catchlight at ten o'clock on the iris. On the lens axis it sat on the pupil and clouded it.
    sc.view_settings.view_transform = "Standard"      # photographic contrast and colour; Filmic/AgX looked washed out on skin
    sc.view_settings.look = "None"
    print("view", sc.view_settings.view_transform, "/", sc.view_settings.look)
    return True


def calibrate_face(out_png, iters=2):
    """Match the photo-mapped face to the surrounding skin as rendered (same light, same camera)."""
    import numpy as np
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    m = bpy.data.materials["Skin"]; gain = m.node_tree.nodes.get("PhotoGain")
    if gain is None: return None                      # no photo layer on the face: nothing to match
    ez, ey = eye_level(body)
    lm = face_landmarks(_cache["P"], load_base()[2])
    def front_point(x, z):
        from mathutils.bvhtree import BVHTree
        bm = bmesh.new(); bm.from_mesh(body.data); t = BVHTree.FromBMesh(bm); bm.free()
        h = t.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0))); return body.matrix_world @ h[0] if h[0] is not None else None
    cheek = [q for q in (front_point(sx * 0.036, ez - 0.035) for sx in (1, -1)) if q is not None]
    jaw = [q for q in [front_point(sx * 0.038, lm["chin"] + 0.018) for sx in (1, -1)] + [front_point(sx * 0.025, lm["chin"] - 0.035) for sx in (1, -1)] if q is not None]
    print("samples", len(cheek), len(jaw))
    hp = head_point(rig)
    for it in range(iters):
        shot(out_png, hp + Vector((0, 0, -0.04)), 0.7, 0, 0, res=(400, 480), samples=24)
        img_ = np.asarray(bpy.data.images.load(out_png, check_existing=False).pixels[:]).reshape(480, 400, 4)[..., :3]
        def sample(pts):
            vals = []
            for p_ in pts:
                c = world_to_camera_view(sc, sc.camera, p_); x = int(c.x * 400); y = int(c.y * 480)
                vals.append(img_[max(y - 4, 0):y + 4, max(x - 4, 0):x + 4].reshape(-1, 3).mean(0))
            return np.mean(vals, 0)
        a, b = sample(cheek), sample(jaw)
        g = list(gain.inputs[7].default_value)
        ratio = np.clip(b / np.maximum(a, 1e-4) * 1.04, 0.6, 1.4)      # cheeks a touch lighter than the jaw/neck
        g = [float(g[i] * ratio[i]) for i in range(3)] + [1.0]
        gain.inputs[7].default_value = g
        print("calib", it, "cheek", np.round(a, 3), "jaw", np.round(b, 3), "gain", np.round(g[:3], 3))
    return gain.inputs[7].default_value[:]


def _mask_without_loose_edges(body, hidden):
    """Adjust the hidden set so the mask leaves no edge or vertex without a face.

    Blender 4.0 deadlocks at random when a Subdivision Surface modifier receives loose edges (it builds a
    vertex-to-edge map under a lock using nested multithreading). A vertex mask leaves such edges wherever
    both ends are kept but every face next to the edge is removed, so those faces are kept instead."""
    hid = set(hidden)
    bm = bmesh.new(); bm.from_mesh(body.data)
    kept = lambda f: all(v.index not in hid for v in f.verts)
    for _ in range(50):
        changed = False
        for e in bm.edges:
            if e.verts[0].index in hid or e.verts[1].index in hid or not e.link_faces: continue
            if not any(kept(f) for f in e.link_faces):
                f = min(e.link_faces, key=lambda f: sum(v.index in hid for v in f.verts))
                hid.difference_update(v.index for v in f.verts); changed = True
        if not changed: break
    for v in bm.verts:                                   # kept vertex with no kept face: nothing to show
        if v.index not in hid and v.link_faces and not any(kept(f) for f in v.link_faces): hid.add(v.index)
    bm.free()
    return sorted(hid)


def loose_edges_before_subsurf():
    """{object: loose edge count} for the mesh each Subdivision Surface modifier receives (must be empty)."""
    bad = {}
    subs = [(o, m) for o in bpy.data.objects if o.type == "MESH" for m in o.modifiers if m.type == "SUBSURF"]
    shown = [(m, m.show_viewport) for _, m in subs]
    for _, m in subs: m.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    for o, _ in subs:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
        bm = bmesh.new(); bm.from_mesh(me)
        n = sum(1 for e in bm.edges if not e.link_faces)
        bm.free(); bpy.data.meshes.remove(me)
        if n: bad[o.name] = n
    for m, v in shown: m.show_viewport = v
    return bad


def hide_under_clothes(body, shell_names, near=0.012, edge_margin=0.03):
    """Game-style: body faces fully covered by clothing are masked, so skin can never poke through."""
    hidden = _mask_without_loose_edges(body, covered_by(body, shell_names, near, edge_margin))
    g = body.vertex_groups.get("covered") or body.vertex_groups.new(name="covered")
    g.add(hidden, 1.0, "REPLACE")
    mk = body.modifiers.new("HideCovered", "MASK"); mk.vertex_group = "covered"; mk.invert_vertex_group = True
    body.modifiers.move(body.modifiers.find("HideCovered"), 1)          # after the armature, before subdivision
    print("hidden body verts", len(hidden), "of", len(body.data.vertices))


def covered_by(body, shell_names, near=0.012, edge_margin=0.03):
    """Body vertices within `near` of a clothing shell and further than `edge_margin` from the shell's edges."""
    from mathutils.bvhtree import BVHTree
    from mathutils import kdtree
    trees, edges = [], []
    for n in shell_names:
        o = bpy.data.objects[n]; bm = bmesh.new(); bm.from_mesh(o.data)
        trees.append(BVHTree.FromBMesh(bm))
        edges.append([v.co.copy() for v in bm.verts if v.is_boundary])
        bm.free()
    edges = [c for pts in edges for c in pts]
    kd = kdtree.KDTree(len(edges))
    for i, c in enumerate(edges): kd.insert(c, i)
    kd.balance()
    hidden = []
    for v in body.data.vertices:
        d = min((t.find_nearest(v.co)[3] or 1.0) for t in trees)
        if d < near and kd.find(v.co)[2] > edge_margin: hidden.append(v.index)
    return hidden


def add_corrective_smooth(names, iterations=8, factor=0.5):
    """Smooth away skinning folds after the armature, relative to the rest shape (keeps the sculpted form)."""
    for n in names:
        o = bpy.data.objects.get(n)
        if o is None: continue
        cs = o.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
        cs.rest_source = "ORCO"; cs.smooth_type = "LENGTH_WEIGHTED"; cs.iterations = iterations; cs.factor = factor
        cs.use_only_smooth = False; cs.use_pin_boundary = True
        ai = next(i for i, m in enumerate(o.modifiers) if m.type == "ARMATURE")
        o.modifiers.move(o.modifiers.find(cs.name), ai + 1)




# ====================================================================== hairstyle v2 (soft, voluminous, like the reference)
HAIR_MELANIN, HAIR_REDNESS = 0.62, 0.88      # auburn, as in the second reference
THIN_HAIR = dict(melanin=0.86, redness=0.48)   # bangs and wisps: thin layers over skin transmit light and turn ginger otherwise

def hair_bsdf_material(name="HairStrands", melanin=None, redness=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL": nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    try: h.parametrization = "MELANIN"
    except Exception: pass
    h.inputs["Melanin"].default_value = HAIR_MELANIN if melanin is None else melanin
    h.inputs["Melanin Redness"].default_value = HAIR_REDNESS if redness is None else redness
    h.inputs["Roughness"].default_value = 0.33; h.inputs["Radial Roughness"].default_value = 0.4
    h.inputs["Random Color"].default_value = 0.12; h.inputs["Random Roughness"].default_value = 0.2
    h.inputs["Coat"].default_value = 0.1
    nt.links.new(h.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    return m

def _curves(name, sizes, pos, rad, mat, rig, bone="head"):
    hc = bpy.data.hair_curves.new(name); hc.add_curves(sizes)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(mat)
    ob = bpy.data.objects.new(name, hc); bpy.context.scene.collection.objects.link(ob)
    if bone is not None: _bone_follow(ob, rig, bone)
    ob.hide_viewport = True      # evaluated for rendering only: keeps Python-triggered scene updates fast
    return ob

FRINGE = dict(half_width=0.064, depth_deg=7.0, clear_deg=0.0)      # depth: how far behind the hairline the bangs are rooted;
                                                                     # clear: how much of that the combed-back hair leaves free      # the strip of scalp behind the front hairline that falls forward as bangs

def _sagittal_deg(p, ey, ez):
    """Angle of a head point in the sagittal plane: 0 = straight forward, 90 = straight up."""
    return math.degrees(math.atan2(p.z - (ez + 0.03), -(p.y - (ey + 0.090))))

def _hairline_deg(cap, ey, ez, side=0):
    """Sagittal angle of the front hairline (front edge of the hair cap) for each 1 cm column of |x|.
    side = +1 / -1 looks at that half only: the cap is not symmetric, the two hairlines differ by a degree or two."""
    cols = {}
    for v in cap.data.vertices:
        if v.co.y < ey + 0.09 and v.co.z > ez + 0.02 and v.co.x * side >= 0:
            k = int(abs(v.co.x) / 0.01); cols[k] = min(cols.get(k, 180.0), _sagittal_deg(v.co, ey, ez))
    return cols

_cap_vnormals = {}          # cap mesh name -> per-triangle vertex normals, for _smooth_normal

def _cap_tree(cap):
    from mathutils.bvhtree import BVHTree
    bmc = bmesh.new(); bmc.from_mesh(cap.data); bmesh.ops.triangulate(bmc, faces=bmc.faces[:])
    bmc.normal_update(); bmc.faces.index_update()
    tris = [(f.verts[0].co.copy(), f.verts[1].co.copy(), f.verts[2].co.copy()) for f in bmc.faces]
    _cap_vnormals[cap.name] = (tris, [tuple(v.normal.copy() for v in f.verts) for f in bmc.faces])
    tree = BVHTree.FromBMesh(bmc); bmc.free()
    areas = [((b - a).cross(c - a)).length / 2 for a, b, c in tris]
    cum, acc = [], 0.0
    for a in areas: acc += a; cum.append(acc / sum(areas))
    return tris, cum, tree

def _smooth_normal(cap, hit):
    """Normal at a BVH hit on the cap, interpolated from the vertex normals. The flat face normal the BVH returns tilts
    away from the centre line on both sides of the head; hair lifted along it left an empty slit over the midline."""
    from mathutils.interpolate import poly_3d_calc
    tris, vn = _cap_vnormals[cap.name]
    if hit[2] is None: return hit[1]
    w = poly_3d_calc(tris[hit[2]], hit[0]); na, nb, nc = vn[hit[2]]
    n = na * w[0] + nb * w[1] + nc * w[2]
    return n.normalized() if n.length > 1e-9 else hit[1]

def _sample(tris, cum, rnd):
    import bisect
    t = tris[min(bisect.bisect_left(cum, rnd.random()), len(tris) - 1)]
    u, v = rnd.random(), rnd.random()
    if u + v > 1: u, v = 1 - u, 1 - v
    return t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v

HAIR_VOLUME = 0.7          # how far the combed-back hair stands off the scalp (1 = close to the head)

def groom_scalp(body, rig, cap, bun, n=30000, seed=21):
    """Soft updo: strands combed from the hairline toward the bun, lifted off the scalp for volume,
    gathered into clumps with a gentle wave."""
    import random
    rnd = random.Random(seed)
    hm = cap.data.materials[0]; hb_ = principled(hm)
    for l in list(hb_.inputs["Base Color"].links): hm.node_tree.links.remove(l)
    hb_.inputs["Base Color"].default_value = (0.080, 0.028, 0.015, 1)   # the hair colour in shade: where the strands thin out it reads as hair, not as a dark band; hb_.inputs["Roughness"].default_value = 0.9
    hb_.inputs["Specular IOR Level"].default_value = 0.1
    # opaque under-layer (the strand texture's alpha made it look like wires) that fades out toward the front hairline
    for l in list(hb_.inputs["Alpha"].links): hm.node_tree.links.remove(l)
    from mathutils import kdtree
    bmc = bmesh.new(); bmc.from_mesh(cap.data); rim = [v.co.copy() for v in bmc.verts if v.is_boundary]; bmc.free()
    edge = kdtree.KDTree(len(rim))
    for i, c in enumerate(rim): edge.insert(c, i)
    edge.balance()
    fade = cap.data.attributes.new("capfade", "FLOAT", "POINT")
    for v in cap.data.vertices:                                       # the under-layer fades out over the last 6 mm
        t = max(0.0, min(1.0, (edge.find(v.co)[2] - 0.0005) / 0.003))
        fade.data[v.index].value = t * t * (3 - 2 * t)
    fa = hm.node_tree.nodes.new("ShaderNodeAttribute"); fa.attribute_name = "capfade"
    hm.node_tree.links.new(fa.outputs["Fac"], hb_.inputs["Alpha"])
    tris, cum, surf = _cap_tree(cap)
    bv = [v.co for v in bun.data.vertices]; bc = sum(bv, Vector()) / len(bv); br = max((v - bc).length for v in bv)
    ez, ey = eye_level(body)
    clumps = [(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * 0.18, rnd.uniform(0, 6.28)) for _ in range(500)]
    hairline = _hairline_deg(cap, ey, ez)
    pos, rad, sizes = [], [], []; made = tries = 0; edge_n = int(n * 0.30)
    while made < n + edge_n and tries < (n + edge_n) * 12:
        tries += 1
        p0 = _sample(tris, cum, rnd)
        if made >= n:        # hairline pass: only roots in the first centimetre inside the hairline (soft, dense edge all round)
            if edge.find(p0)[2] > 0.011: continue
        if p0.y < ey + 0.035 and p0.z < ez + 0.06 and abs(p0.x) < 0.034: continue   # forehead belongs to the bangs
        taper = 1.0 - max(0.0, min(1.0, (abs(p0.x) - 0.034) / 0.022))      # toward the temples the combed-back hair starts at the hairline
        if (p0.y < ey + 0.09 and abs(p0.x) < FRINGE["half_width"]          # front of the head only: behind and below the centre the
                and _sagittal_deg(p0, ey, ez) < hairline.get(int(abs(p0.x) / 0.01), 0.0) + FRINGE["clear_deg"] * taper * rnd.uniform(0.5, 1.5)):
            continue                                                       # angle is negative, which used to leave the nape bare
        hit = surf.find_nearest(p0)
        if hit[0] is None: continue
        p, nrm = hit[0], _smooth_normal(cap, hit)
        jit, phase = clumps[rnd.randrange(len(clumps))]
        crown = 1.0 + 1.5 * max(0.0, min(1.0, (p.z - (ez + 0.07)) / 0.06))  # more volume on top
        lift = rnd.uniform(0.0025, 0.0060) * crown * HAIR_VOLUME
        pts = [p + nrm * 0.0003]; k = 0                      # rooted on the scalp, rising into the lifted volume
        while k < 45:
            to_bun = bc - p
            if to_bun.length < br * 1.05: break
            h = surf.find_nearest(p); nrm = _smooth_normal(cap, h) if h[0] is not None else Vector((0, 0, 1))
            d = to_bun - nrm * to_bun.dot(nrm)
            if d.length < 1e-6: break
            d = (d.normalized() + jit * 0.3).normalized()
            side = d.cross(nrm).normalized()
            p = p + d * 0.011
            h = surf.find_nearest(p)
            if h[0] is not None: p, nrm = h[0], _smooth_normal(cap, h)
            wave = side * 0.0011 * math.sin(k * 0.75 + phase)
            pts.append(p + nrm * (lift + 0.0011 * HAIR_VOLUME * k) * crown * min(1.0, (k + 1) / 3.0) + wave)
            k += 1
        if len(pts) < 3: continue
        a0 = rnd.uniform(0, 2 * math.pi); tilt = rnd.uniform(-0.6, 0.6)
        for j in (1, 2):
            a = a0 + j * 0.45
            pts.append(bc + Vector((math.cos(a), math.sin(tilt) * 0.6, math.sin(a))).normalized() * br * rnd.uniform(0.95, 1.05))
        sizes.append(len(pts))
        for j, q in enumerate(pts): pos.extend(q); rad.append(0.000038 * (1 - 0.5 * j / len(pts)))
        made += 1
    ob = _curves("ScalpHair", sizes, pos, rad, hair_bsdf_material("ScalpHairMat"), rig)
    make_flyaways(body, rig, cap, bun)
    return ob

def make_flyaways(body, rig, cap, bun, n=260, seed=31):
    """Stray hairs over the crown, hairline and bun: what makes hair read as real, not sculpted."""
    import random
    rnd = random.Random(seed)
    tris, cum, surf = _cap_tree(cap)
    ez, ey = eye_level(body)
    pos, rad, sizes = [], [], []
    for _ in range(n):
        p0 = _sample(tris, cum, rnd); h = surf.find_nearest(p0)
        if h[0] is None or p0.z < ez + 0.075 or p0.y < ey + 0.05: continue      # crown and back only: stray hairs at the temples read as wires
        p, nrm = h[0], h[1]
        t = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))); t = (t - nrm * t.dot(nrm)).normalized()
        L = rnd.uniform(0.012, 0.035); rise = rnd.uniform(0.10, 0.4); pts = []
        for k in range(8):
            s_ = k / 7
            pts.append(p + nrm * (0.003 + L * rise * math.sin(s_ * 1.6)) + t * L * s_)
        sizes.append(8)
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000022 * (1 - 0.6 * k / 7))
    return _curves("Flyaways", sizes, pos, rad, hair_bsdf_material("FlyawayMat"), rig)

def _face_polar(bvh, ey):
    """Skin lookup by azimuth around the vertical axis through the head (0 = straight ahead, 90 = the side).
    Strands laid out in (azimuth, height) follow the forehead round to the temple and cheek without leaving the head."""
    cy = ey + 0.085
    def at(phi_deg, z):
        a = math.radians(phi_deg); d = Vector((math.sin(a), -math.cos(a), 0.0))
        h = bvh.ray_cast(Vector((0, cy, z)) + d * 0.3, -d)
        return (h[0], d) if h[0] is not None else (None, d)
    def phi_of(x, y): return math.degrees(math.atan2(x, -(y - cy)))
    return at, phi_of, cy


def make_curve_bangs(body, rig, n=6000, seed=3):
    """Curtain "air" bangs. Thin see-through pieces in the middle end at the brows; toward the temples the pieces
    grow longer and sweep outward across the corners of the forehead, down to the cheekbones.
    Each strand is rooted in the strip of scalp just behind the hairline (the combed-back hair leaves that strip
    free), arcs forward over the hairline and then lies on the face, following it in (azimuth, height)."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body); at, phi_of, _cy = _face_polar(bvh, ey)
    cap = bpy.data.objects["Hair"]; capbvh = _cap_tree(cap)[2]
    hairlines = {1: _hairline_deg(cap, ey, ez, 1), -1: _hairline_deg(cap, ey, ez, -1)}
    def scalp(x, deg):
        """Outer surface of the hair cap at lateral x and sagittal angle deg; the skin where the cap has no surface.
        A ray that slips past the front edge of the cap would only hit it again at the back of the head, so a
        cap hit counts only next to the skin point."""
        a = math.radians(deg); d = Vector((0, -math.cos(a), math.sin(a))); c = Vector((x, ey + 0.090, ez + 0.03))
        hs = bvh.ray_cast(c, d)[0]
        if hs is None: return None, d
        hc = capbvh.ray_cast(c + d * 0.3, -d)[0]
        return (hc if hc is not None and (hc - hs).length < 0.006 else hs), d
    hl_cache = {}
    def hairline_at(x):
        """Sagittal angle of the hairline at exactly this x (to the millimetre). The 1 cm columns of _hairline_deg are
        too coarse at the temples, where the hairline drops steeply: strands ended up rooted on bare skin in front of it."""
        key = round(x, 3)
        if key not in hl_cache:
            deg = hairlines[1 if x >= 0 else -1].get(int(abs(x) / 0.01), 22.0) - 3.0
            for _ in range(60):
                a = math.radians(deg); d = Vector((0, -math.cos(a), math.sin(a))); c = Vector((key, ey + 0.090, ez + 0.03))
                hs = bvh.ray_cast(c, d)[0]; hc = capbvh.ray_cast(c + d * 0.3, -d)[0]
                if hs is not None and hc is not None and (hc - hs).length < 0.006: break
                deg += 1.0
            hl_cache[key] = deg
        return hl_cache[key]
    half, mid = FRINGE["half_width"], 0.034          # |x| < mid: brow-length air bangs; beyond: the side curtains
    guides = []                                       # (root x, tip height, outward sweep in degrees, density, is_side)
    for side in (1, -1):
        for i in range(15):
            gx = 0.004 + (half - 0.004) * (i + rnd.uniform(-0.35, 0.35)) / 14.5
            if gx < mid:
                f = gx / mid
                guides.append((side * gx, ez + 0.014 + rnd.uniform(-0.010, 0.008), side * (4.0 + 8.0 * f + rnd.uniform(-2.0, 2.0)),
                               rnd.uniform(0.35, 0.90), False))
            else:
                f = (gx - mid) / (half - mid)
                guides.append((side * gx, ez + 0.012 - 0.058 * f ** 1.2 + rnd.uniform(-0.006, 0.006), side * (7.0 + 21.0 * f + rnd.uniform(-2, 2)),
                               rnd.uniform(0.55, 1.0), True))
    pos, rad, sizes = [], [], []; over, steps = 5, 12; made = tries = 0
    while made < n and tries < n * 8:
        tries += 1
        gx, tip, sweep, dens, is_side = guides[rnd.randrange(len(guides))]
        if rnd.random() > dens: continue
        x0 = gx + rnd.gauss(0, 0.0040)
        if abs(x0) > half + 0.004: continue
        f_out = min(1.0, abs(x0) / half)
        # 1) rooted in the strip just behind the hairline; a short arc forward over the hairline
        hl = hairline_at(x0)
        if is_side:      # side pieces: rooted right behind where they cross the hairline. Rooted further in, they ran
            root_deg = hl + rnd.uniform(0.5, 4.0); xr = x0 * rnd.uniform(0.95, 1.0)      # diagonally across the combed-back hair as a pale band
        else:
            root_deg = hl + rnd.uniform(0.5, FRINGE["depth_deg"] * 1.6); xr = x0 * rnd.uniform(0.72, 0.85)
        top_lift = rnd.uniform(0.002, 0.0038) * (1.0 - 0.55 * f_out); join_lift = rnd.uniform(0.0025, 0.004) * (1.0 - 0.45 * f_out)
        pts = []; ok = True; join = None
        for k in range(over):
            u = k / (over - 1); deg = root_deg + (hl + 0.5 - root_deg) * u
            hit, d = scalp(xr + (x0 - xr) * u, deg)
            if hit is None: ok = False; break
            join = hit + d * (0.0012 + (top_lift - 0.0012) * math.sin(math.pi * u) + join_lift * u * u)
            pts.append((join.x, join.y, join.z))
        if not ok or join is None or join.z <= tip + 0.02: continue
        # 2) down the face in (azimuth, height): the strand joins its piece and the piece sweeps outward
        phi0 = phi_of(join.x, join.y); phig = phi_of(gx, join.y); L = join.z - tip + rnd.uniform(-0.004, 0.004)
        fluff = rnd.gauss(0, 0.8); power = 1.0 if is_side else 1.4; layer = rnd.uniform(0.0, 0.0024)   # the piece has thickness: without it bangs are flat ribbons
        for k in range(1, steps):
            t = k / (steps - 1)
            clump = 0.62 * t ** 1.2                              # strands gather into separate wispy pieces toward the tips
            phi = phi0 + (phig - phi0) * clump + sweep * t ** power + fluff * t
            hit, d = at(phi, join.z - L * t)
            if hit is None: break
            lift = 0.0015 + 0.0045 * math.sin(math.pi * t ** 0.85) * (1 - 0.25 * t) + join_lift * (1 - t) ** 2     # rounded: out at mid-length, tips curl back in
            q = hit + d * (lift + layer * min(1.0, t * 3.0)); pts.append((q.x, q.y, q.z))
        if len(pts) < over + 4: continue
        sizes.append(len(pts)); m_ = len(pts) - 1
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000026 * (1 - 0.7 * k / m_))
        made += 1
    return _curves("Bangs", sizes, pos, rad, hair_bsdf_material("BangsHair", **THIN_HAIR), rig)

def make_side_wisps(body, rig, n=700, seed=11):
    """Thin face-framing tendrils in front of the ears. They start on the skin at the temple hairline, follow the
    temple and cheekbone, and below the cheekbone hang nearly straight instead of following the jaw inward."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body); at, _phi_of, cy = _face_polar(bvh, ey)
    pieces = []                                       # (side, root azimuth, root height, length, wave phase, density)
    for side in (1, -1):
        for i in range(3):
            pieces.append((side, 60.0 + 6.0 * i + rnd.uniform(-1.5, 1.5), ez + 0.032 + 0.009 * i + rnd.uniform(-0.003, 0.003),
                           rnd.uniform(0.095, 0.135), rnd.uniform(0, 6.28), rnd.uniform(0.5, 1.0)))
    pos, rad, sizes = [], [], []; steps = 18; made = tries = 0
    while made < n and tries < n * 8:
        tries += 1
        side, phi_r, z_r, L, ph, dens = pieces[rnd.randrange(len(pieces))]
        if rnd.random() > dens: continue
        phi_s = phi_r + rnd.gauss(0, 1.6); z_s = z_r + rnd.gauss(0, 0.003); Ls = L * rnd.uniform(0.85, 1.05); spread = rnd.gauss(0, 0.9)
        pts = []; r_prev = None
        for k in range(steps):
            t = k / (steps - 1); z = z_s - Ls * t
            phi = phi_s - 9.0 * t + 1.6 * math.sin(t * 4.5 + ph) + spread * t
            hit, d = at(side * phi, z)
            if hit is None: break
            r = math.hypot(hit.x, hit.y - cy) + 0.0012 + 0.0030 * min(1.0, t * 3.0)
            if r_prev is not None: r = max(r, r_prev - 0.0007)        # hangs: never swings inward quickly
            r_prev = r; pts.append((d.x * r, cy + d.y * r, z))
        if len(pts) < 6: continue
        sizes.append(len(pts)); m_ = len(pts) - 1
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000032 * (1 - 0.6 * k / m_))
        made += 1
    return _curves("SideWisps", sizes, pos, rad, hair_bsdf_material("WispHair", **THIN_HAIR), rig)
