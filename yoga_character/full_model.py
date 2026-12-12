"""The complete character from one AI-generated model (ai_ref/full_result.glb: head to toe in one closed, textured mesh,
about 525k triangles and one 4K texture, no skeleton), skinned to the MakeHuman rig. It replaces the assembled character
(MakeHuman body and cloth shells, the AI upper body, curve hair), which stays in the file, hidden.

build():
1. Import, scale and place it (`_place`): uniform scale from MediaPipe Pose's eyes-to-ankles height on both characters
   (front and side orthographic renders), feet on the floor, hips over ours. A racerback is painted into the texture
   (`_paint_racerback`: the model's bra has no back above its band).
2. Joints (`_targets`): MediaPipe on the model plus, per joint, the offset between our rig's bone and MediaPipe's landmark on
   our own character (on ours, MediaPipe's knee is 4 cm above the rig's knee). Knees, ankles, elbows and wrists are then
   centred in the limb's cross-section. Hands and feet: ICP (with scale) of our posed hand/foot onto the model's
   (`_icp`); head: face landmarks lifted onto both faces (Umeyama).
3. The rig is posed like the model (`_pose_like`: arms down, palms in, feet turned out, fingers relaxed), and every bone's
   posed frame is moved onto the model (`_new_frames`): chain bones re-aimed between the joints, hand/foot/head bones by
   their similarity, the torso by an affine map (hips and shoulders), neck/clavicles/pelvis blended between them.
   The arms are MakeHuman's (full_arms.py): the model's arms are fused to its sides from the armpit down and its four
   fingers are one block; ours, posed like the model, its hand sized to the model's wrist, replace them from the bra's
   edges out, with their own bones.
4. Weights (`_transfer`): our body in that pose, corrected by the same per-bone maps, lies on the model (a proxy); every
   model vertex takes the MakeHuman weights of the nearest proxy point whose normal agrees (so the inside of the arm does
   not take the torso's). Hair (brown texels above the shoulders, or anything well off the body there) follows the head;
   face bones are merged into the head (the face is sculpted with its expression). The hand's share is split over its
   bones by distance (`_hand_weights`); the bra takes no arm weight. Smoothed over the model's surface.
5. The rig's rest pose becomes the model's own pose (edit bones := the new frames), so the model is undeformed at rest.
   The old rest is kept (ai_ref/full_fit.json and the text block `old_rest.json`); restore_old_rest() brings it back.

mhpose's poses work unchanged on the new rest (IK targets and world directions); relax_hands() curls finger joints to
absolute angles, taking off each joint's rest flexion (the rig's "rest_flex": the hands rest in relax_hands(REST_CURL),
mhpose.nominal_flex).
"""
import bpy, bmesh, json, math, os
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
GLB = os.path.join(HERE, "ai_ref", "full_result.glb")
CACHE = os.path.join(HERE, "ai_ref", "full_fit.json")
NAME = "Hero"
RES = 840
SIDES = (("L", 1.0), ("R", -1.0))
# MediaPipe Pose landmark ids (left side; the right one is id + 1) and the rig bone whose head is that joint
LM = {"sh": 11, "el": 13, "wr": 15, "pk": 17, "ix": 19, "th": 21, "hip": 23, "kn": 25, "an": 27, "he": 29, "ft": 31}
JOINT_BONE = {"sh": "upperarm01", "el": "lowerarm01", "wr": "wrist", "hip": "upperleg01", "kn": "lowerleg01", "an": "foot"}
ARM = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02")
LEG = ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02")
SLICE = {"el": 0.040, "wr": 0.035, "kn": 0.070, "an": 0.060}   # limb joints centred in the cross-section within this radius
HAIR_GAP = (0.012, 0.022)   # above the shoulders, a model vertex this far (m) off the fitted body is hair (blend range)
HAIR_LOW = 0.10             # brown texels count as hair from this far below the shoulder joints up
HAIR_TEXEL = (0.6, 0.45, 1.08)   # hair-brown texel (sRGB): value below, saturation above, green over blue (pink has g ~ b)
SMOOTH = 4                  # weight smoothing passes over the model's surface (an edge is ~2.5 mm)
MAX_INFL = 6
PIT_SMOOTH = 80             # extra smoothing passes in the armpit folds (ctx["pits"]: ellipsoids below the shoulders)
PIT = ((0.035, 0.0, 0.11), (0.05, 0.08, 0.10))   # armpit ellipsoid: centre offset in from/below the shoulder joint, radii
BRA_TEXEL = (1.02, 0.15, 0.25)   # bra texel: blue over green by this factor, saturation and value above
BRA_SOFT = 20               # smoothing passes over the bra texel mask (its edge is jagged at the texture's scale) ...
BRA_EDGE = (0.04, 0.3)      # ... and the ramp on it: the torso-only zone reaches ~1.5 cm past the bra's edge, so a raised
                            # arm stretches plain armpit skin (stretched, the jagged rose-to-skin edge streaked)
CROTCH_MID = 0.004         # m: off the midline, a vertex takes no weight from the other leg
GROIN = ((0.035, -0.025, 0.07), (0.075, 0.12, 0.09))  # groin ellipsoid: centre offset in from/below the hip joint,
# radii (reaching the crotch's front: there the pelvis's weights met the thigh's within 2 cm, a flap under the bent
# thigh in tree, a spike under the front thigh in warrior II)
PONY = dict(bones=3, y=(0.095, 0.12), top=1.70, cut=1.64, keep=(0.6, 0.9, 1.0), margin=0.035, soft=0.08)
# ponytail: hair this far behind the skull centre (m, blend) is the ponytail; below `cut` (m, under the tie) it is a
# shell of its own, apart from the scalp, and goes whole; `keep`: how much each bone keeps the
# direction it hangs in at rest (0 = carried by the head, 1 = keeps its world direction); `margin`: off the body;
# `soft`: within this of the floor a bone bends away from the body
LOCKS = dict(x=(0.035, 0.11), below=0.01, ramp=0.03, keep=0.85, margin=0.004, min_verts=100)
# the side locks: hair hanging beside the face (|x| off the skull's centre within `x`, m), in front of the skull centre,
# from `below` under the eyes down. A bone each (lock.L/R) from their top to their ends takes their head weight, ramped
# in over `ramp`; in every pose it turns `keep` of the way toward the direction it hangs in at rest, its tail `margin`
# off the body (upside down in downward dog, they stood up off the temples like antennae)
REST_CURL = 1.0             # the rest fingers are relax_hands(REST_CURL) fingers (the hand was fitted in that pose)


def rig(): return bpy.data.objects["Rig"]


# ------------------------------------------------------------------ cache, rest pose
def _cache():
    if os.path.exists(CACHE):
        c = json.load(open(CACHE))
        if c.get("glb_size") == os.path.getsize(GLB): return c
        return {"glb_size": os.path.getsize(GLB), "old_rest": c.get("old_rest")}
    return {"glb_size": os.path.getsize(GLB)}

def _save(c): json.dump(c, open(CACHE, "w"))

def _edit(r):
    for o in bpy.context.selected_objects: o.select_set(False)
    r.hide_viewport = False; r.hide_set(False); bpy.context.view_layer.objects.active = r; r.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    return r.data.edit_bones

def _rest_data(r):
    eb = _edit(r)
    d = {b.name: [list(b.head), list(b.tail), b.roll] for b in eb}
    bpy.ops.object.mode_set(mode="OBJECT")
    return d

def _set_rest(r, d):
    eb = _edit(r)
    for n, (h, t, roll) in d.items():
        b = eb[n]; b.head = h; b.tail = t; b.roll = roll
    bpy.ops.object.mode_set(mode="OBJECT")

def restore_old_rest():
    """Back to the assembled character: the rig's old rest pose, the old parts shown, the model hidden."""
    r = rig(); c = _cache()
    if r.get("model") != NAME: return False
    _set_rest(r, c["old_rest"])
    eb = _edit(r)
    for b in [b for b in eb if b.name.startswith("ponytail") or b.name.startswith("lock.")]: eb.remove(b)
    bpy.ops.object.mode_set(mode="OBJECT")
    for n in r.get("old_parts", []):
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = False
    for n in ("AIBody", "BraTrim", "NapeHair"):          # the assembled character keeps these off in the viewport
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_viewport = True
    for n in ("Body", "Leggings", "HairTie", "Ponytail"):
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_viewport = False
    for n in (NAME, NAME + "Arms", NAME + "Hands"):
        h = bpy.data.objects.get(n)
        if h is not None: h.hide_render = h.hide_viewport = True
    r["model"] = "assembled"; _reload_pose()
    return True

def _reload_pose():
    import importlib, mhpose
    importlib.reload(mhpose)


# ------------------------------------------------------------------ renders and landmarks
def _render(path, show, centre, scale, side=False, samples=16):
    sc = bpy.context.scene; cam = bpy.data.objects.get("FitCam")
    if cam is None:
        cam = bpy.data.objects.new("FitCam", bpy.data.cameras.new("FitCam")); sc.collection.objects.link(cam)
    cam.data.type = "ORTHO"; cam.data.ortho_scale = scale
    if side: cam.location = (centre.x + 3.0, centre.y, centre.z); cam.rotation_euler = (math.pi / 2, 0, math.pi / 2)
    else: cam.location = (centre.x, centre.y - 3.0, centre.z); cam.rotation_euler = (math.pi / 2, 0, 0)
    saved = [(o, o.hide_render) for o in bpy.data.objects]
    for o in bpy.data.objects:
        if o.type in ("MESH", "CURVES"): o.hide_render = o.name not in show
    old = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage, sc.cycles.samples,
           sc.render.filepath)
    sc.camera = cam; sc.render.resolution_x = sc.render.resolution_y = RES; sc.render.resolution_percentage = 100
    sc.cycles.samples = samples; sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage, sc.cycles.samples, \
        sc.render.filepath = old
    for o, h in saved: o.hide_render = h
    return cam

def _bounds(objs):
    dg = bpy.context.evaluated_depsgraph_get(); lo = np.full(3, 1e9); hi = -lo
    for o in objs:
        e = o.evaluated_get(dg); me = e.to_mesh(); P = _co(me, e.matrix_world); e.to_mesh_clear()
        lo = np.minimum(lo, P.min(0)); hi = np.maximum(hi, P.max(0))
    return Vector(lo), Vector(hi)

def _co(me, M=None):
    P = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3)
    if M is not None: P = P @ np.array(M.to_3x3()).T + np.array(M.translation)
    return P

def _mp3d(tag, show):
    """MediaPipe Pose on front and side orthographic renders of `show` -> 33 points (x, z from the front, y from the side)."""
    import ai_face
    lo, hi = _bounds([bpy.data.objects[n] for n in show if bpy.data.objects[n].type == "MESH"])
    c = (lo + hi) / 2; s = 1.08 * (hi.z - lo.z); out = []
    for side in (False, True):
        path = os.path.join(HERE, "ai_lm_full_%s_%s.png" % (tag, "side" if side else "front"))
        _render(path, show, c, s, side)
        out.append(ai_face._detect_pose(path))
    F, S = out
    return np.c_[c.x + (F[:, 0] - 0.5) * s, c.y + (S[:, 0] - 0.5) * s, c.z + (0.5 - F[:, 1]) * s]

def _face3d(tag, show, lift, eyes):
    """Face Mesh landmarks (ai_face.ALIGN_LM) on a front close-up, lifted onto the `lift` surfaces."""
    import ai_face
    path = os.path.join(HERE, "ai_lm_full_%s_face.png" % tag)
    cam = _render(path, show, Vector(eyes) + Vector((0, 0, -0.03)), 0.30, samples=24)
    saved = [(o, o.hide_viewport) for o in lift]
    for o in lift: o.hide_viewport = False
    bpy.context.view_layer.update()
    P = ai_face._lift(ai_face._detect(path), cam, lift, ai_face.ALIGN_LM)
    for o, h in saved: o.hide_viewport = h
    return {str(k): list(map(float, v)) for k, v in P.items()}


# ------------------------------------------------------------------ 1. import and place
def import_model():
    old = bpy.data.objects.get(NAME)
    if old is not None:
        me = old.data; bpy.data.objects.remove(old, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=GLB)
    new = [o for o in bpy.data.objects if o not in before]
    ob = next(o for o in new if o.type == "MESH")
    for o in new:
        if o is not ob: bpy.data.objects.remove(o, do_unlink=True)
    ob.parent = None; ob.data.transform(ob.matrix_world); ob.matrix_world = Matrix.Identity(4)
    ob.name = ob.data.name = NAME
    if ob.name not in bpy.context.scene.collection.objects:
        for col in list(ob.users_collection): col.objects.unlink(ob)
        bpy.context.scene.collection.objects.link(ob)
    return ob

def _old_parts():
    return [o.name for o in bpy.data.objects if o.type in ("MESH", "CURVES") and not o.hide_render
            and not o.name.startswith(NAME) and o.name != "Ground"]

def _measure_ours(c, parts):
    """Our character in the relaxed stand: MediaPipe points and the joints' bones (for the landmark-to-bone offsets)."""
    import mhpose
    mhpose.SMILE_ON = True; mhpose.stand()
    P = _mp3d("ours", parts)
    bones = {}
    for k, b in JOINT_BONE.items():
        for s, _ in SIDES: bones[k + s] = list(mhpose.wpos(b + "." + s))
    c["ours"] = {"mp": P.tolist(), "bones": bones}

def _place(ob, c):
    """Uniform scale (eyes to ankles) and translation (feet on the floor, hip centre over ours)."""
    if "model_mp_raw" not in c: c["model_mp_raw"] = _mp3d("model_raw", [NAME]).tolist()
    M = np.array(c["model_mp_raw"]); O = np.array(c["ours"]["mp"])
    eye = lambda P: P[[2, 5], 2].mean(); ank = lambda P: P[[27, 28], 2].mean()
    s = (eye(O) - ank(O)) / (eye(M) - ank(M))
    P = _co(ob.data) * s
    t = np.array([-(M[23, 0] + M[24, 0]) / 2 * s, (O[23, 1] + O[24, 1]) / 2 - (M[23, 1] + M[24, 1]) / 2 * s, -P[:, 2].min()])
    ob.data.transform(Matrix.Translation(Vector(t)) @ Matrix.Scale(s, 4)); ob.data.update()
    c["place"] = {"scale": float(s), "t": t.tolist()}
    return M * s + t


# ------------------------------------------------------------------ 1b. the texture: the bra's back, the armpits
def _texture(ob):
    """The model's texture and what painting it needs: pixels (h, w, 4), rest vertices, normals, per-face vertices and
    UVs, and each vertex's texel colour."""
    me = ob.data; img = next(n.image for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    w, h = img.size; px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    V = _co(me); Nn = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("normal", Nn); Nn = Nn.reshape(-1, 3)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 3, 2)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv); lv = lv.reshape(-1, 3)
    vuv = np.zeros((len(V), 2)); vuv[lv.ravel()] = uv.reshape(-1, 2)
    c = px[np.clip((vuv[:, 1] * h).astype(int), 0, h - 1), np.clip((vuv[:, 0] * w).astype(int), 0, w - 1), :3]
    return img, px, V, Nn, lv, uv, c

def _labels(c):
    """Per texel colour (n, 3): bra (dusty rose: blue over green) and skin (green over blue) masks."""
    mx = c.max(1); sat = (mx - c.min(1)) / np.maximum(mx, 1e-6)
    bra = (c[:, 0] > c[:, 1]) & (c[:, 2] > c[:, 1] * BRA_TEXEL[0]) & (sat > BRA_TEXEL[1]) & (mx > BRA_TEXEL[2])
    return bra, (c[:, 0] > c[:, 1]) & (c[:, 1] > c[:, 2]) & (mx > 0.45) & ~bra

def _face_texels(faces, V, lv, uv, w, h):
    """Rasterise faces in UV space: per face, the face, the texels it covers (x, y indices) and their points on the
    mesh."""
    for f in faces:
        X = V[lv[f]]; T = uv[f] * np.array([w, h])
        x0, y0 = np.floor(T.min(0)).astype(int); x1, y1 = np.ceil(T.max(0)).astype(int)
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5); G = np.c_[gx.ravel(), gy.ravel()]
        v0, v1 = T[1] - T[0], T[2] - T[0]; den = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(den) < 1e-12: continue
        q = G - T[0]; b1 = (q[:, 0] * v1[1] - q[:, 1] * v1[0]) / den; b2 = (v0[0] * q[:, 1] - v0[1] * q[:, 0]) / den
        ok = (b1 >= -0.02) & (b2 >= -0.02) & (b1 + b2 <= 1.02)
        if not ok.any(): continue
        bb = np.c_[1 - b1[ok] - b2[ok], b1[ok], b2[ok]]
        yield f, np.clip(G[ok, 0].astype(int), 0, w - 1), np.clip(G[ok, 1].astype(int), 0, h - 1), bb @ X


BOUNCE_GREY = 0.8           # bounced light sees the skin this much greyer (luminance kept)

def _bounce_grey(mat):
    """Light bounced off the skin keeps the skin's colour but greyed (BOUNCE_GREY): in a crease each bounce multiplied
    the tint again, and the grooves along the bra's straps (in shadow, lit by bounces alone) glowed orange."""
    nt = mat.node_tree
    if "BounceGrey" in nt.nodes: return
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); src = bs.inputs["Base Color"].links[0].from_socket
    bw = nt.nodes.new("ShaderNodeRGBToBW"); nt.links.new(src, bw.inputs[0])
    lp = nt.nodes.new("ShaderNodeLightPath")
    f = nt.nodes.new("ShaderNodeMath"); f.operation = "MULTIPLY"; f.inputs[1].default_value = BOUNCE_GREY
    nt.links.new(lp.outputs["Is Diffuse Ray"], f.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix"); mix.name = "BounceGrey"; mix.data_type = "RGBA"
    a, b = [i for i in mix.inputs if i.type == "RGBA"][:2]
    nt.links.new(f.outputs[0], mix.inputs[0]); nt.links.new(src, a); nt.links.new(bw.outputs[0], b)
    nt.links.new(next(o for o in mix.outputs if o.type == "RGBA"), bs.inputs["Base Color"])

LEGGINGS = dict(value=0.33, below=1.15, rings=4, iters=15)
# the leggings' surface (texels darker than `value`, grey-blue; vertices below `below` m, the eyes are as dark): the
# model's dents and bumps there (a few mm, a few cm wide) shaded as dark smudges on the flat cloth; Taubin passes
# (`iters`) take them out, fading in over `rings` edges from the leggings' edge (the skin's border stays put)

def _smooth_leggings(ob, log=print):
    me = ob.data; V = _co(me); first, inv = _weld(V); U = V[first]; n = len(U)
    img = next(nd.image for nd in ob.active_material.node_tree.nodes if nd.type == "TEX_IMAGE")
    w, h = img.size; px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv); lw = inv[lv]
    c = px[np.clip((uv[:, 1] * h).astype(int), 0, h - 1), np.clip((uv[:, 0] * w).astype(int), 0, w - 1), :3]
    mx = c.max(1); dark = (mx < LEGGINGS["value"]) & (c[:, 2] >= c[:, 0] * 0.95) & ((mx - c.min(1)) < 0.4 * mx)
    cnt = np.bincount(lw, minlength=n); hit = np.bincount(lw, dark, minlength=n)
    leg = (hit >= cnt) & (cnt > 0) & (U[:, 2] < LEGGINGS["below"])
    t = lw.reshape(-1, 3); e = np.unique(np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1), axis=0)
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    def mean(X):
        acc = np.zeros_like(X); np.add.at(acc, e[:, 0], X[e[:, 1]]); np.add.at(acc, e[:, 1], X[e[:, 0]])
        return acc / (deg[:, None] if X.ndim > 1 else deg)
    f = leg.astype(float)
    for _ in range(LEGGINGS["rings"]): f = np.minimum(f, mean(f)) * leg
    X = U.copy()
    for _ in range(LEGGINGS["iters"]):
        for k in (0.5, -0.53): X = X + (k * f)[:, None] * (mean(X) - X)
    me.vertices.foreach_set("co", X[inv].ravel()); me.update()
    d = np.linalg.norm(X - U, axis=1)[leg]
    log("leggings smoothed", int(leg.sum()), "verts, moved mm p50 %.2f p99 %.2f" % (np.median(d) * 1e3, np.percentile(d, 99) * 1e3))

SEAMS = dict(below=0.97, radius=6, drop=0.035)
# the leggings' stitched seams (thin dark lines in the texture, a few texels wide), below the waistband's line (`below`
# m, at rest): texels `drop` darker than the cloth's mean round them (a box `radius` texels out) are lifted to it. Bent
# over the hip in downward dog the side seam and the waistband's met as a dark zigzag. (Against a grey closing the
# cloth's own grain read as darker: 60% of it lifted, the leggings blotched pale.)

def _box(a, r):
    """Box sum of a 2D array over (2r+1)^2 texels."""
    for ax in (0, 1):
        cs = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in range(2)]), axis=ax)
        hi = [slice(None)] * 2; lo = [slice(None)] * 2; hi[ax] = slice(2 * r + 1, None); lo[ax] = slice(0, -(2 * r + 1))
        a = cs[tuple(hi)] - cs[tuple(lo)]
    return a

def _plain_leggings(ob, log=print):
    img, px, V, Nn, lv, uv, c = _texture(ob); h, w = px.shape[:2]; S = SEAMS
    mx = c.max(1); dark = (mx < LEGGINGS["value"]) & (c[:, 2] >= c[:, 0] * 0.95) & ((mx - c.min(1)) < 0.4 * mx)
    faces = np.nonzero((V[lv][:, :, 2].max(1) < S["below"]) & dark[lv].all(1))[0]
    mask = np.zeros((h, w), bool)
    for _, ix, iy, _q in _face_texels(faces, V, lv, uv, w, h): mask[iy, ix] = True
    lum = px[..., :3].mean(2).astype(np.float64)
    ref = _box(np.where(mask, lum, 0.0), S["radius"]) / np.maximum(_box(mask.astype(np.float64), S["radius"]), 1e-9)
    line = mask & (ref - lum > S["drop"]) & (lum > 1e-4)
    px[line, :3] *= (ref[line] / lum[line])[:, None]
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    log("leggings seams", {"faces": len(faces), "texels": int(mask.sum()), "lifted": int(line.sum())})

RACERBACK = dict(strap=0.013, column=0.018, junction=0.40, feather=0.0008, into=0.03)
# m: the straps' and the centre column's half widths; junction: where the straps meet, as a share of the way from the
# band's top up to the shoulder patches' tips; feather: the edge's soft width; into: the straps run on this far past
# the patches' tips

def _paint_racerback(ob, log=print):
    """The model's bra has no back above its band: the shoulder straps stop at two patches on the shoulders (seen from
    behind, a strapless band with epaulettes). Painted into its texture: a racerback, two straps from the patches meeting
    between the shoulder blades and one strap down to the band, in the band's rose, shaded like the skin it covers."""
    img, px, V, Nn, lv, uv, c = _texture(ob); h, w = px.shape[:2]
    bra, skin = _labels(c)
    back = (Nn[:, 1] > 0.3) & (V[:, 1] > 0.01) & (V[:, 2] > 1.0) & (V[:, 2] < 1.45)
    mid = back & (np.abs(V[:, 0]) < 0.05); zb = 1.15
    while zb < 1.35 and bra[mid & (np.abs(V[:, 2] - zb) < 0.0025)].mean() > 0.5: zb += 0.005   # the band's top edge
    col = c[bra & mid & (V[:, 2] > zb - 0.06) & (V[:, 2] < zb - 0.01)].mean(0)
    tips = {}
    for sg in (1, -1):
        m = bra & back & (sg * V[:, 0] > 0.03) & (V[:, 2] > zb + 0.08)
        lo = np.argsort(V[m, 2])[:20]; tips[sg] = V[m][lo].mean(0)
    zt = (tips[1][2] + tips[-1][2]) / 2; zc = zb + RACERBACK["junction"] * (zt - zb)
    C = np.array([0.0, zc]); B = np.array([0.0, zb - 0.01]); segs = [(C, B, RACERBACK["column"])]
    for sg in (1, -1):                            # each strap runs on into its patch (not painted over): no round end
        A = np.array([tips[sg][0], tips[sg][2]]); A = A + (A - C) / np.linalg.norm(A - C) * RACERBACK["into"]
        segs.append((A, C, RACERBACK["strap"]))
    lum_skin = float(np.median(c[skin & back & (V[:, 2] > zb) & (V[:, 2] < zt)].sum(1)))
    def mask(Q):                                  # Q (n, 2): x, z seen from behind -> coverage 0..1
        inside = np.full(len(Q), -1e9)
        for a, b, r in segs:
            d = b - a; u = np.clip(((Q - a) @ d) / (d @ d), 0, 1); dist = np.linalg.norm(Q - (a + u[:, None] * d), axis=1)
            inside = np.maximum(inside, r - dist)
        return np.clip(inside / RACERBACK["feather"] + 0.5, 0, 1)
    fz = np.nonzero(back[lv].all(1) & (V[lv][:, :, 2].min(1) > zb - 0.03) & (V[lv][:, :, 2].max(1) < zt + 0.02)
                    & (np.abs(V[lv][:, :, 0]).max(1) < 0.12))[0]
    painted = 0
    for _, ix, iy, P in _face_texels(fz, V, lv, uv, w, h):
        cov = mask(P[:, [0, 2]])
        if not (cov > 0).any(): continue
        old = px[iy, ix, :3]; shade = np.clip(old.sum(1) / lum_skin, 0.75, 1.15)
        o_mx = old.max(1); o_sat = (o_mx - old.min(1)) / np.maximum(o_mx, 1e-6)
        cov = cov * ~((old[:, 2] > old[:, 1] * BRA_TEXEL[0]) & (o_sat > BRA_TEXEL[1]))   # the patches stay as they are
        new = col[None, :] * shade[:, None]
        px[iy, ix, :3] = old * (1 - cov[:, None]) + new * cov[:, None]; painted += int((cov > 0).sum())
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    log("racerback", {"band_top": round(zb, 3), "junction": round(float(zc), 3), "tips": {k: np.round(v, 3).tolist() for k, v in tips.items()},
                      "texels": painted})
    return zb


PIT_PAINT = dict(x=(0.085, 0.14), y=(-0.10, 0.07), z=(1.14, 1.41), nx=0.35, cut=1.26, back=0.06, feather=0.008,
                 pit=((0.12, -0.01, 1.29), (0.04, 0.07, 0.11), 0.25), mirror=((0.11, -0.03, 1.28), (0.07, 0.11, 0.15), 0.25))
# the torso's side under each arm (m, model at rest; nx: the normal's sideways share): its skin texels are repainted,
# the bra's below `cut` (dropping to the band's top over `back` behind the side) and clean skin above; `pit`: the fold
# between arm and torso (centre, radii, soft share of the radius), where raised arms stretch the skin, is plain skin;
# `mirror`: around the right armpit the texture is the left's, mirrored (the right bra's armhole edge is ragged)

def _paint_pits(ob, zb, log=print):
    """Under the hanging arms the texture was never seen: the torso's side is skin with dark crease lines, the bra's
    side panel stops ~12 cm below the armpit, ragged. Raised arms (tree, triangle, downward dog) bared it: a streaked
    hole in the bra. Repainted: the bra's side panel up to an armhole ~6 cm below the armpit, plain skin above it."""
    img, px, V, Nn, lv, uv, c = _texture(ob); h, w = px.shape[:2]
    bra, skin = _labels(c); P = PIT_PAINT; fe = P["feather"]
    ramp = lambda t: np.clip(t / fe + 0.5, 0, 1)
    def inside(Q, sg):                              # Q (n, 3) -> 0..1, the zone with soft edges
        x = sg * Q[:, 0]
        return (ramp(x - P["x"][0]) * ramp(P["x"][1] - x) * ramp(Q[:, 1] - P["y"][0]) * ramp(P["y"][1] - Q[:, 1])
                * ramp(Q[:, 2] - P["z"][0]) * ramp(P["z"][1] - Q[:, 2]))
    def cut(Q): return P["cut"] - np.clip(Q[:, 1] / P["back"], 0, 1) * (P["cut"] - zb)
    (pc, pr, soft) = P["pit"]
    def fold(Q, sg):                                # the armpit's fold: 1 inside, 0 outside the ellipsoid
        r = np.linalg.norm((Q - np.array(pc) * [sg, 1, 1]) / pr, axis=1)
        return np.clip((1 - r) / soft, 0, 1)
    stats = {}
    for s, sg in SIDES:
        side = sg * Nn[:, 0] > P["nx"]
        zone = (inside(V, sg) > 0) & side
        cb = np.median(c[bra & zone & (V[:, 2] < P["cut"] - 0.02)], 0)
        cs = np.median(c[skin & zone & (V[:, 2] > P["cut"])], 0)
        fz = np.nonzero((zone | (fold(V, sg) > 0))[lv].any(1))[0]; n = 0
        for f, ix, iy, Q in _face_texels(fz, V, lv, uv, w, h):
            k1 = inside(Q, sg) * side[lv[f]].all(); k2 = fold(Q, sg)
            if not ((k1 > 0) | (k2 > 0)).any(): continue
            old = px[iy, ix, :3]; ob_, _ = _labels(old)
            b = np.clip((cut(Q) - Q[:, 2]) / fe + 0.5, 0, 1) * ((k1 > 0) | (k2 > 0))  # 1: the side panel's bra (in the
            # fold too: skin there down to the fold's foot left a tongue of skin to the band, the shoulders' graft over it)
            new = cb[None, :] * b[:, None] + cs[None, :] * (1 - b[:, None])
            k = np.maximum(k1 * ~ob_, k2)                # outside the fold the bra that is there stays; in it, bra
            px[iy, ix, :3] = old * (1 - k[:, None]) + new * k[:, None]; n += int((k > 0).sum())   # smears go too
        stats[s] = {"faces": len(fz), "texels": n, "bra": np.round(cb, 3).tolist(), "skin": np.round(cs, 3).tolist()}
    # the right armpit from the left one: the model is mirror-symmetric (0.8 mm), its texture is not
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons(V.tolist(), lv.tolist()); (mc, mr, soft) = P["mirror"]
    def near(Q): return np.clip((1 - np.linalg.norm((Q - np.array(mc) * [-1, 1, 1]) / mr, axis=1)) / soft, 0, 1)
    fr = np.nonzero((near(V) > 0)[lv].any(1))[0]; n = 0
    for f, ix, iy, Q in _face_texels(fr, V, lv, uv, w, h):
        k = near(Q)
        if not (k > 0).any(): continue
        src = np.empty((len(Q), 2))
        for i, q in enumerate(Q * [-1, 1, 1]):
            loc, _, g, _ = bvh.find_nearest(q)
            A, B, Cc = V[lv[g]]; v0, v1, v2 = B - A, Cc - A, np.array(loc) - A
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01
            b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den
            src[i] = (1 - b1 - b2) * uv[g, 0] + b1 * uv[g, 1] + b2 * uv[g, 2]
        sx = np.clip((src[:, 0] * w).astype(int), 0, w - 1); sy = np.clip((src[:, 1] * h).astype(int), 0, h - 1)
        px[iy, ix, :3] = px[iy, ix, :3] * (1 - k[:, None]) + px[sy, sx, :3] * k[:, None]; n += int((k > 0).sum())
    stats["mirrored"] = n
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    log("pits", stats)



BRA_CLEAN = dict(passes=6, z=(0.95, 1.43), width=0.12, reach=0.35)
# the bra's edge, filled in: its texel mask (per vertex) smoothed `passes` over the welded surface between z[0] and z[1]
# (m, at rest); inside its 0.5 contour (`width`: the soft share of the field across it) every texel is the bra's, on
# faces within `reach` of it. z[1] below the chin: the lips' rose reads as the bra's by its texels (filled, their
# paler texels took the bra's colour: purple-grey blotches on the lower lip)

def _fill_bra_edge(ob, log=print):
    """The texture's bra edge is the AI's: notched at its texels, with pale fringes and brown specks along it (frayed
    straps and necklines up close). Inside a smooth contour on the surface the texels that are not the bra's take its
    colour. Only filled, never cut back: the arms' cut runs up to the bra's texels (smoothed both ways, the right strap
    came apart from the racerback and the cut ran through it over the whole body). Before the racerback and the pits are
    painted: their edges are drawn clean, and their shaded rose is not all the bra's by its texels."""
    img, px, V, Nn, lv, uv, c = _texture(ob); h, w = px.shape[:2]; B = BRA_CLEAN
    bra, skin = _labels(c); first, inv = _weld(V); n = len(first)
    t = inv[lv]; e = np.unique(np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1).astype(float)
    f = np.bincount(inv, bra.astype(float), n) / np.maximum(np.bincount(inv, minlength=n), 1)
    f = _smooth(f[:, None], e, deg, B["passes"])[:, 0][inv]
    zone = (V[:, 2] > B["z"][0]) & (V[:, 2] < B["z"][1]); fv = f[lv]
    faces = np.nonzero(zone[lv].all(1) & (fv.max(1) > 0.5 - B["reach"]) & (fv.min(1) < 0.5 + B["reach"]))[0]
    cb = np.median(c[bra & zone & (f > 0.9)], 0); X = np.c_[V, f]; filled = 0
    for k, ix, iy, Q in _face_texels(faces, X, lv, uv, w, h):
        cov = np.clip((Q[:, 3] - 0.5) / B["width"] + 0.5, 0, 1)
        old = px[iy, ix, :3]; cov = cov * ~_labels(old)[0]
        px[iy, ix, :3] = old * (1 - cov[:, None]) + cb * cov[:, None]; filled += int((cov > 0.5).sum())
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    log("bra edge", {"faces": len(faces), "filled": filled, "bra": np.round(cb, 3).tolist()})


BRA_REDRAW = dict(z=(0.95, 1.43), band=(0.02, 0.98), voxel=0.002, sigma=0.0035, soft=0.15, cvoxel=0.004, csigma=0.006)
# the bra's edge redrawn both ways: each texel's bra (1) or skin (0) vote, blurred over its neighbours on the body in 3D
# (Gaussian `sigma` m on a `voxel` grid: across the texture's seams too; mm-wide straps survive, mm-sized notches,
# flecks and fringes do not), sets its side; `soft`, the share of the blurred field across the drawn edge. Only where
# the field is mixed (`band`): the bra's seams and the skin's creases away from the edge stay. Texels changing side
# take their new side's colour there (`csigma` blur of its texels' colours on a `cvoxel` grid)

def _blur3(G, s):
    """Separable Gaussian blur of a 3D grid (s: sigma in cells; the grid carries zero margins of 3 sigma)."""
    r = max(1, int(np.ceil(3 * s))); k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax in range(3):
        out = np.zeros_like(G)
        for i, kk in zip(range(-r, r + 1), k): out += kk * np.roll(G, i, ax)
        G = out
    return G

def _trilinear(G, X):
    """G sampled at fractional cell coordinates X (n, 3)."""
    i = np.floor(X).astype(int); t = X - i; out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wgt = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                out = out + wgt * G[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return out

def _clean_bra_edge(ob, log=print):
    """The bra's edge in the texture, frayed by the AI (notches, pale fringes, orange and brown flecks along the straps
    and the band's top, mm-sized bra shards in the skin) and by the painted panels meeting it, redrawn as one smooth,
    anti-aliased line (BRA_REDRAW). After the arms' cut: that runs up to the bra's texels as the AI drew them (cut back
    on the surface graph, the straps came apart and the cut ran through them)."""
    img, px, V, Nn, lv, uv, c = _texture(ob); h, w = px.shape[:2]; B = BRA_REDRAW
    bra, skin = _labels(c); first, inv = _weld(V); n = len(first)
    t = inv[lv]; e = np.unique(np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    deg = np.maximum(np.bincount(e.ravel(), minlength=n), 1).astype(float)
    f = np.bincount(inv, bra.astype(float), n) / np.maximum(np.bincount(inv, minlength=n), 1)
    f = _smooth(f[:, None], e, deg, BRA_CLEAN["passes"])[:, 0][inv]; fv = f[lv]
    zone = (V[:, 2] > B["z"][0]) & (V[:, 2] < B["z"][1])
    faces = np.nonzero(zone[lv].all(1) & (fv.max(1) > 0.01) & (fv.min(1) < 0.99))[0]
    IX, IY, Q = [], [], []
    for _, ix, iy, q in _face_texels(faces, V, lv, uv, w, h): IX.append(ix); IY.append(iy); Q.append(q)
    IX, IY, Q = np.concatenate(IX), np.concatenate(IY), np.concatenate(Q)
    _, k = np.unique(IY * w + IX, return_index=True); IX, IY, Q = IX[k], IY[k], Q[k]
    col = px[IY, IX, :3].astype(np.float64); b, s = _labels(col)
    def grid(cell, sig):
        lo = Q.min(0) - 3 * sig - cell; dims = np.ceil((Q.max(0) + 3 * sig + cell - lo) / cell).astype(int) + 2
        X = (Q - lo) / cell; cid = np.ravel_multi_index(np.round(X).astype(int).T, dims)
        def splat(val): return _blur3(np.bincount(cid, val, dims.prod()).reshape(dims), sig / cell)
        return X, splat
    X, splat = grid(B["voxel"], B["sigma"])
    wv = _trilinear(splat((b | s).astype(float)), X); L = _trilinear(splat(b.astype(float)), X) / np.maximum(wv, 1e-9)
    Xc, splat_c = grid(B["cvoxel"], B["csigma"])
    def local(m):                                   # each texel's neighbourhood colour among texels of mask m
        cnt = _trilinear(splat_c(m.astype(float)), Xc)
        out = np.stack([_trilinear(splat_c(col[:, j] * m), Xc) for j in range(3)], 1) / np.maximum(cnt, 1e-9)[:, None]
        return np.where((cnt > 0.05)[:, None], out, np.median(col[m], 0))
    a = np.clip((L - 0.5) / B["soft"] + 0.5, 0, 1)
    new = a[:, None] * np.where(b[:, None], col, local(b)) + (1 - a[:, None]) * np.where(s[:, None], col, local(s))
    mod = (wv > 1e-3) & (L > B["band"][0]) & (L < B["band"][1])
    px[IY[mod], IX[mod], :3] = new[mod]
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    log("bra clean", {"faces": len(faces), "texels": len(IX), "redrawn": int(mod.sum()),
                      "to bra": int((mod & ~b & (a > 0.5)).sum()), "to skin": int((mod & b & (a < 0.5)).sum())})

# ------------------------------------------------------------------ 2. joint targets
def _slice_centre(V, z, guess, radius, dz=0.003):
    m = (np.abs(V[:, 2] - z) < dz) & (np.hypot(V[:, 0] - guess[0], V[:, 1] - guess[1]) < radius)
    Q = V[m]
    if len(Q) < 6: return None
    return np.array([(Q[:, 0].min() + Q[:, 0].max()) / 2, (Q[:, 1].min() + Q[:, 1].max()) / 2, z])

def _targets(c, Mmp, V):
    O = np.array(c["ours"]["mp"]); B = c["ours"]["bones"]; T = {}
    for k, i0 in LM.items():
        for s, sg in SIDES:
            i = i0 + (0 if s == "L" else 1)
            T[k + s] = Mmp[i] + ((np.array(B[k + s]) - O[i]) if k in JOINT_BONE else 0.0)
    for k in ("sh", "hip"):                          # the model stands symmetric: average the two sides
        a, b = T[k + "L"], T[k + "R"]; x = (a[0] - b[0]) / 2
        T[k + "L"] = np.array([x, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]); T[k + "R"] = T[k + "L"] * [-1, 1, 1]
    for k, rad in SLICE.items():
        for s, sg in SIDES:
            p = _slice_centre(V, T[k + s][2], T[k + s], rad)
            if p is not None: T[k + s] = p
    return {k: Vector(v) for k, v in T.items()}


# ------------------------------------------------------------------ 3. pose like the model, frames
def _pose_like(T):
    import mhpose
    mhpose.SMILE_ON = False; mhpose.reset()
    dirs = {}
    for s, sg in SIDES:
        S, E, W, H, K, A = (T[k + s] for k in ("sh", "el", "wr", "hip", "kn", "an"))
        for b in ARM[:2]: dirs[b + "." + s] = E - S
        for b in ARM[2:]: dirs[b + "." + s] = W - E
        for b in LEG[:2]: dirs[b + "." + s] = K - H
        for b in LEG[2:]: dirs[b + "." + s] = A - K
    mhpose.set_dirs(dirs)
    for s, sg in SIDES:
        hand = ((T["ix" + s] + T["pk" + s]) / 2 - T["wr" + s]).normalized()
        mhpose.aim_hand(s, mhpose.wpos("wrist." + s) + hand * 0.2, (-sg, 0.0, 0.0))
        f = T["ft" + s] - T["he" + s]; mhpose.flat_foot(s, (f.x, f.y))
    mhpose.relax_hands(REST_CURL)

def _frames(r):
    F = {}
    for pb in r.pose.bones:
        M = r.matrix_world @ pb.matrix
        F[pb.name] = (M.translation.copy(), (r.matrix_world @ pb.tail).copy(), M.col[2].xyz.normalized())
    return F

def _group(r, root):
    b = r.data.bones[root]; return [b.name] + [c.name for c in b.children_recursive]

def _leg_root(r, s):
    p = r.data.bones["upperleg01." + s].parent
    return p.name if p is not None and p.name.endswith("." + s) else "upperleg01." + s

def _posed_body():
    """Our body as posed now (no mask, no subdivision): world points, normals, triangles, weights per bone."""
    body = bpy.data.objects["Body"]; saved = [(m, m.show_viewport) for m in body.modifiers]
    hv = body.hide_viewport; body.hide_viewport = False
    for m in body.modifiers:
        if m.type in ("MASK", "SUBSURF"): m.show_viewport = False
    dg = bpy.context.evaluated_depsgraph_get(); e = body.evaluated_get(dg); me = e.to_mesh()
    X = _co(me, e.matrix_world)
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(e.matrix_world); bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table(); bm.normal_update()
    tris = np.array([[v.index for v in f.verts] for f in bm.faces]); Nv = np.array([tuple(v.normal) for v in bm.verts])
    bm.free(); e.to_mesh_clear()
    for m, v in saved: m.show_viewport = v
    body.hide_viewport = hv
    names = [g.name for g in body.vertex_groups]; bones = rig().data.bones
    cols = {i: n for i, n in enumerate(names) if n in bones}
    order = sorted(set(cols.values())); idx = {n: j for j, n in enumerate(order)}
    W = np.zeros((len(X), len(order)), np.float32)
    for v in body.data.vertices:
        for g in v.groups:
            if g.group in cols: W[v.index, idx[cols[g.group]]] = g.weight
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    return X, Nv, tris, W, order


# ------------------------------------------------------------------ similarity fits
def _umeyama(src, dst, scale=True):
    ms, md = src.mean(0), dst.mean(0); A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(B.T @ A / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / ((A ** 2).sum() / len(src)) if scale else 1.0
    return s, R, md - s * R @ ms

def _icp(src, srcn, dst, dstn, t0, iters=40, srange=(0.7, 1.25)):
    """Similarity moving the points `src` onto the surface sampled by `dst` (nearest points whose normals agree)."""
    kd = KDTree(len(dst))
    for i, p in enumerate(dst): kd.insert(p, i)
    kd.balance()
    s, R, t = 1.0, np.eye(3), np.array(t0, float); err = None
    for it in range(iters):
        X = s * src @ R.T + t; Nx = srcn @ R.T; a, b = [], []
        for k in range(len(X)):
            for co, i, d in kd.find_n(X[k], 8):
                if d < 0.04 and dstn[i] @ Nx[k] > 0.3: a.append(k); b.append(i); break
        if len(a) < 20: break
        a, b = np.array(a), np.array(b); d = np.linalg.norm(X[a] - dst[b], axis=1); keep = d <= np.quantile(d, 0.9)
        s, R, t = _umeyama(src[a[keep]], dst[b[keep]])
        if not srange[0] <= s <= srange[1]:
            s = min(max(s, srange[0]), srange[1]); _, R, t = _umeyama(s * src[a[keep]], dst[b[keep]], scale=False)
        err = float(np.median(d))
    return s, R, t, err

def _apply(T, X):
    s, R, t = T; return s * np.asarray(X) @ R.T + t


# ------------------------------------------------------------------ 4. the new frames and the proxy
def _frame(h, t, z):
    y = (t - h).normalized(); x = y.cross(z).normalized(); z = x.cross(y).normalized()
    M = Matrix((x, y, z)).transposed().to_4x4(); M.translation = h
    return M

def _new_frames(r, F, T, Th, Tf, Thd, Hn, Sn):
    """New (head, tail, z) per bone and the per-bone map f_b (posed body -> model) for the proxy."""
    new, fmap = {}, {}
    def sim(Tr, b):
        h, t, z = F[b]
        h2 = Vector(_apply(Tr, h)); t2 = Vector(_apply(Tr, t)); z2 = Vector(Tr[1] @ np.array(z))
        new[b] = (h2, t2, z2); fmap[b] = ("sim", Tr)
    # torso affine: hips and shoulders of the posed rig -> the model's
    Hp = sum((F["upperleg01." + s][0] for s, _ in SIDES), Vector()) / 2
    Sp = sum((F["upperarm01." + s][0] for s, _ in SIDES), Vector()) / 2
    hx_p = abs(F["upperleg01.L"][0].x - F["upperleg01.R"][0].x) / 2; sx_p = abs(F["upperarm01.L"][0].x - F["upperarm01.R"][0].x) / 2
    rxh = Hn[0] / hx_p; rxs = Sn[0] / sx_p; sz = (Sn[2] - Hn[2]) / (Sp.z - Hp.z)
    dyh = Hn[1] - Hp.y; dys = Sn[1] - Sp.y
    def A(X):
        X = np.atleast_2d(np.asarray(X, float)); u = np.clip((X[:, 2] - Hp.z) / (Sp.z - Hp.z), 0, 1)
        return np.c_[X[:, 0] * (rxh + (rxs - rxh) * u), X[:, 1] + dyh + (dys - dyh) * u, Hn[2] + (X[:, 2] - Hp.z) * sz]
    def affine(b, shift=None):
        h, t, z = F[b]; d = np.zeros(3) if shift is None else shift
        h2 = Vector(A(h)[0] + d * _tw(b, h)); t2 = Vector(A(t)[0] + d * _tw(b, t))
        z2 = Vector(A(h + z * 0.01)[0] - A(h)[0])
        new[b] = (h2, t2, z2); fmap[b] = ("aff", A, d * _tw(b, (h + t) / 2))
    tw_def = {}
    def _tw(b, p): f = tw_def.get(b); return 0.0 if f is None else f(p)

    for s, sg in SIDES:
        for b in _group(r, "wrist." + s): sim(Th[s], b)
        for b in _group(r, "foot." + s): sim(Tf[s], b)
    for b in _group(r, "head"): sim(Thd, b)
    for b in ("root", "spine05", "spine04", "spine03", "spine02", "spine01", "breast.L", "breast.R"):
        if b in F: affine(b)
    # shoulder girdle and pelvis: the affine map plus the remaining shift to the joint, growing toward it
    for s, sg in SIDES:
        S_p = F["upperarm01." + s][0]; c0 = abs(F["clavicle." + s][0].x)
        dS = np.array(T["sh" + s]) - A(S_p)[0]
        for b in ("clavicle." + s, "shoulder01." + s):
            tw_def[b] = lambda p, c0=c0, c1=abs(S_p.x): float(np.clip((abs(p.x) - c0) / max(c1 - c0, 1e-6), 0, 1))
            affine(b, dS)
        H_p = F["upperleg01." + s][0]; dH = np.array(T["hip" + s]) - A(H_p)[0]
        tw_def["pelvis." + s] = lambda p, c1=abs(H_p.x): float(np.clip(abs(p.x) / max(c1, 1e-6), 0, 1))
        affine("pelvis." + s, dH)
    # limb chains: re-aimed between the joints, stretched to the model's lengths
    for s, sg in SIDES:
        for chain, j0, j1, end in ((ARM, "sh", "el", "wrist."), (LEG, "hip", "kn", "foot.")):
            bs = [b + "." + s for b in chain]
            c_old = [F[bs[0]][0], F[bs[2]][0], F[end + s][0]]
            c_new = [T[j0 + s], T[j1 + s], new[end + s][0]]
            def remap(p, c_old=c_old, c_new=c_new):
                best = None
                for i in range(2):
                    a, b_ = c_old[i], c_old[i + 1]; u = max(0.0, min(1.0, (p - a).dot(b_ - a) / (b_ - a).length_squared))
                    d = (a + (b_ - a) * u - p).length
                    if best is None or d < best[0]: best = (d, i, u)
                _, i, u = best
                return c_new[i] + (c_new[i + 1] - c_new[i]) * u
            for b in bs:
                h, t, z = F[b]; h2, t2 = remap(h), remap(t)
                R = (t - h).normalized().rotation_difference((t2 - h2).normalized())
                new[b] = (h2, t2, R @ z); k = (t2 - h2).length / max((t - h).length, 1e-6)
                Mo = _frame(h, t, z); Mn = _frame(h2, t2, R @ z)
                fmap[b] = ("mat", Mn @ Matrix.Diagonal((1.0, k, 1.0, 1.0)) @ Mo.inverted())
    # neck: from the torso map at its base to the head's similarity at the skull
    n0 = F["neck01"][0]; n1 = F["head"][0]
    for b in ("neck01", "neck02", "neck03"):
        h, t, z = F[b]
        u = lambda p: float(np.clip((p - n0).dot(n1 - n0) / (n1 - n0).length_squared, 0, 1))
        mix = lambda p: Vector(A(p)[0] * (1 - u(p)) + _apply(Thd, p) * u(p))
        new[b] = (mix(h), mix(t), mix(h + z * 0.01) - mix(h)); fmap[b] = ("neck", A, Thd, u((h + t) / 2))
    missing = [b.name for b in r.data.bones if b.name not in new]
    if missing: raise RuntimeError("bones without a new frame: %s" % missing[:10])
    return new, fmap

def _proxy(X, W, order, fmap):
    out = np.zeros_like(X)
    for j, b in enumerate(order):
        m = W[:, j] > 0
        if not m.any(): continue
        P = X[m]; f = fmap[b]
        if f[0] == "sim": Y = _apply(f[1], P)
        elif f[0] == "aff": Y = f[1](P) + f[2]
        elif f[0] == "mat": M = np.array(f[1]); Y = P @ M[:3, :3].T + M[:3, 3]
        else: Y = f[1](P) * (1 - f[3]) + _apply(f[2], P) * f[3]
        out[m] += W[m, j:j + 1] * Y
    return out


# ------------------------------------------------------------------ 5. weights
def _weld(V):
    key = np.round(V / 1e-6).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return first, inv.ravel()

def _hair_texels(ob, idx):
    """Per vertex (of `idx`): is the texel under it hair-brown? (sampled at the vertex's UV)"""
    me = ob.data; img = next(n.image for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    w, h = img.size; px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    vuv = np.zeros((len(me.vertices), 2)); vuv[lv] = uv
    q = vuv[idx]; c = px[np.clip((q[:, 1] * h).astype(int), 0, h - 1), np.clip((q[:, 0] * w).astype(int), 0, w - 1), :3]
    r_, g, b = c[:, 0], c[:, 1], c[:, 2]; mx = c.max(1); sat = (mx - c.min(1)) / np.maximum(mx, 1e-6)
    return (mx < HAIR_TEXEL[0]) & (sat > HAIR_TEXEL[1]) & (r_ > g) & (g > b * HAIR_TEXEL[2])

def _bra_texels(ob, idx):
    """Per vertex (of `idx`): is the texel under it the bra's dusty rose? (red over green, blue over green: skin has
    green over blue)"""
    me = ob.data; img = next(n.image for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
    w, h = img.size; px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    vuv = np.zeros((len(me.vertices), 2)); vuv[lv] = uv
    q = vuv[idx]; c = px[np.clip((q[:, 1] * h).astype(int), 0, h - 1), np.clip((q[:, 0] * w).astype(int), 0, w - 1), :3]
    r_, g, b = c[:, 0], c[:, 1], c[:, 2]; mx = c.max(1); sat = (mx - c.min(1)) / np.maximum(mx, 1e-6)
    return (r_ > g) & (b > g * BRA_TEXEL[0]) & (sat > BRA_TEXEL[1]) & (mx > BRA_TEXEL[2])

def _smooth(Ws, e, deg, passes, f=None, a=0.5):
    """Laplacian passes over the welded surface graph; `f` (per vertex, 0..1) limits where and how much."""
    k = a if f is None else (a * f)[:, None]
    for _ in range(passes):
        acc = np.zeros_like(Ws)
        np.add.at(acc, e[:, 0], Ws[e[:, 1]]); np.add.at(acc, e[:, 1], Ws[e[:, 0]])
        Ws = (1 - k) * Ws + k * acc / deg[:, None]
    return Ws

def _components(sel, e):
    """Connected components of the vertices `sel` over the edges `e` (union-find): a label per vertex, -1 off `sel`."""
    par = np.arange(len(sel))
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a, b in e[sel[e[:, 0]] & sel[e[:, 1]]].tolist():
        ra, rb = root(a), root(b)
        if ra != rb: par[max(ra, rb)] = min(ra, rb)
    return np.array([root(i) if sel[i] else -1 for i in range(len(sel))])

def _ponytail(U, hw, C, neck_z, e):
    """The ponytail: hair behind the skull. Returns its share per vertex, the chain's points (tie -> tip) and each
    vertex's arclength along the chain. Under the tie the ponytail is a shell apart from the scalp: it goes whole, by
    connected component (a share ramped by distance behind the skull split its inner side, which hangs as near the
    skull centre as the scalp's back, between the head and the chain: in downward dog those strands stretched from
    the head, pointing to the hips, down to the floor)."""
    yr = U[:, 1] - C[1]; z = U[:, 2]
    pf = hw * np.clip((yr - PONY["y"][0]) / (PONY["y"][1] - PONY["y"][0]), 0, 1) * (z < PONY["top"]) * (z > neck_z - 0.05)
    lab = _components((hw > 0.5) & (yr > 0) & (z < PONY["cut"]) & (z > neck_z - 0.05), e)
    for c in np.unique(lab[lab >= 0]):
        m = lab == c; pf[m] = hw[m] * (pf[m].mean() > 0.5)
    P = U[pf > 0.5]; cl = []
    for z in np.arange(P[:, 2].max() - 0.005, P[:, 2].min(), -0.012):
        m = np.abs(P[:, 2] - z) < 0.006
        if m.sum() > 20: cl.append(P[m].mean(0))
    cl = np.array(cl)
    for _ in range(3): cl[1:-1] = (cl[:-2] + 2 * cl[1:-1] + cl[2:]) / 4          # a smooth centreline
    seg = np.linalg.norm(np.diff(cl, axis=0), axis=1); acc = np.r_[0, np.cumsum(seg)]; L = acc[-1]
    Q = np.array([np.array([np.interp(t, acc, cl[:, k]) for k in range(3)]) for t in np.linspace(0, L, PONY["bones"] + 1)])
    # arclength of every vertex: nearest point on the polyline
    idx = np.nonzero(pf > 0)[0]; X = U[idx]; best = np.full(len(idx), 1e9); sv = np.zeros(len(idx))
    for i in range(len(cl) - 1):
        a_, d = cl[i], cl[i + 1] - cl[i]; u = np.clip(((X - a_) @ d) / max(d @ d, 1e-12), 0, 1)
        dist = np.linalg.norm(X - (a_ + u[:, None] * d), axis=1); m = dist < best
        best[m] = dist[m]; sv[m] = acc[i] + u[m] * seg[i]
    return pf, Q, idx, sv, L

def _locks(U, hw, pf, Wm, hcol, order, ctx, e):
    """The side locks (LOCKS): per side the largest such piece of hair; its head weight goes to lock.<side>, ramped in
    from its top. Returns (side, top, end) per lock found."""
    C = ctx["skull"]; ax = np.abs(U[:, 0] - C[0]); out = []
    lab = _components((hw > 0.5) & (pf < 0.5) & (U[:, 2] < ctx["eye_z"] - LOCKS["below"]) & (U[:, 1] < C[1])
                      & (ax > LOCKS["x"][0]) & (ax < LOCKS["x"][1]), e)
    for s_, sg in SIDES:
        best = None
        for c_ in np.unique(lab[lab >= 0]):
            m = lab == c_
            if m.sum() >= LOCKS["min_verts"] and sg * (U[m, 0].mean() - C[0]) > 0 and (best is None or m.sum() > best.sum()): best = m
        if best is None: continue
        i = np.nonzero(best)[0]; P = U[i]; top, end = P[:, 2].max(), P[:, 2].min()
        p = np.clip((top - P[:, 2]) / LOCKS["ramp"], 0, 1) * Wm[i, hcol]
        Wm[i, hcol] -= p; Wm[i, order.index("lock." + s_)] += p
        out.append((s_, P[P[:, 2] > top - 0.006].mean(0), P[P[:, 2] < end + 0.006].mean(0)))
    return out

# ------------------------------------------------------------------ 4b. fingers
HAND_POW = 12               # hand weights ~ (nearest bone distance / bone distance) ** HAND_POW

def _seg_dist(X, a, b):
    d = b - a; u = np.clip(((X - a) @ d) / max(d @ d, 1e-12), 0, 1); return np.linalg.norm(X - (a + u[:, None] * d), axis=1)

def _hand_weights(U, Wm, col, hands):
    """The hand's share of each vertex (from the proxy) split over the hand's bones by distance to each bone: the nearest
    bone takes almost all of it, neighbours along a finger share at its joints."""
    for s, segs in hands.items():
        cols = [col[n] for n, _, _ in segs]; h = Wm[:, cols].sum(1); sel = np.nonzero(h > 1e-4)[0]
        D = np.stack([_seg_dist(U[sel], a, b) for _, a, b in segs], 1) + 1e-4
        w = (D.min(1, keepdims=True) / D) ** HAND_POW; w /= w.sum(1, keepdims=True)
        Wm[np.ix_(sel, cols)] = (h[sel, None] * w).astype(Wm.dtype)

def _transfer(ob, Xp, Np, tris, W, order, head_bones, ctx):
    me = ob.data; V = _co(me); Vn = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("normal", Vn); Vn = Vn.reshape(-1, 3)
    first, inv = _weld(V); U = V[first]; Un = Vn[first]; nU = len(U)
    bvh = BVHTree.FromPolygons([tuple(p) for p in Xp], tris.tolist())
    tri_of = np.zeros(nU, np.int64); loc = np.zeros((nU, 3)); dist = np.zeros(nU)
    flipped = 0
    for i in range(nU):
        p = Vector(U[i]); co, n, f, d = bvh.find_nearest(p)
        if n.dot(Vector(Un[i])) < 0.2:
            best = None
            for co2, n2, f2, d2 in bvh.find_nearest_range(p, max(d * 1.8, 0.02)):
                if n2.dot(Vector(Un[i])) >= 0.2 and (best is None or d2 < best[3]): best = (co2, n2, f2, d2)
            if best is not None: co, n, f, d = best; flipped += 1
        tri_of[i] = f; loc[i] = co; dist[i] = d
    # barycentric weights in the proxy triangle
    T = Xp[tris[tri_of]]; v0, v1 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; v2 = loc - T[:, 0]
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18); bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den
    bar = np.clip(np.c_[1 - bv - bw, bv, bw], 0, 1); bar /= bar.sum(1, keepdims=True)
    W = W.copy(); hcol = order.index("head")
    for b in head_bones:                                       # face bones into the head
        if b in order and b != "head": W[:, hcol] += W[:, order.index(b)]; W[:, order.index(b)] = 0
    keep = {n for segs in ctx["hands"].values() for n, _, _ in segs}
    live = np.nonzero((W.max(0) > 1e-4) | np.array([n in keep for n in order]))[0]
    W = W[:, live]; order = [order[j] for j in live]; hcol = order.index("head")
    Wm = np.zeros((nU, len(order) + PONY["bones"] + 2), np.float32)
    for k in range(3): Wm[:, :len(order)] += W[tris[tri_of, k]] * bar[:, k:k + 1].astype(np.float32)
    pcol = len(order); order = order + ["ponytail%02d" % (i + 1) for i in range(PONY["bones"])] + ["lock.L", "lock.R"]
    # each thigh moves only with its own leg: the model's thighs nearly touch at the crotch (1.5-2 cm), so inner-thigh
    # vertices found the other leg's proxy surface and were dragged after it (a fin hanging from the crotch)
    col = {n: j for j, n in enumerate(order)}
    _hand_weights(U, Wm, col, ctx["hands"])
    def own_legs(Wx):
        for s_, sg in SIDES:
            other = "R" if s_ == "L" else "L"; wrong = sg * U[:, 0] > CROTCH_MID
            for n in ctx["legs"][other]:
                if n in col and n[:-1] + s_ in col:
                    j, k = col[n], col[n[:-1] + s_]; Wx[wrong, k] += Wx[wrong, j]; Wx[wrong, j] = 0
    own_legs(Wm)
    # hair follows the head: brown texels, or anything well off the body, above the chin or behind the neck (the
    # shadowed cleavage is hair-brown too: it turned with the head)
    zone = (U[:, 2] > ctx["chin_z"]) | ((U[:, 1] > ctx["neck_y"] + 0.03) & (U[:, 2] > ctx["neck_z"] - HAIR_LOW))
    hair = np.zeros(nU, bool); hair[zone] = _hair_texels(ob, first[zone])
    off = np.clip((dist - HAIR_GAP[0]) / (HAIR_GAP[1] - HAIR_GAP[0]), 0, 1) * zone
    hw = np.maximum(hair.astype(np.float32), off.astype(np.float32))
    Wm *= (1 - hw)[:, None]; Wm[:, hcol] += hw
    tri = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", tri); tri = inv[tri.reshape(-1, 3)]
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0)
    # the ponytail: its share of the head weight goes to the chain, by arclength between the bones' middles
    pf, Q, idx, sv, L = _ponytail(U, hw, ctx["skull"], ctx["neck_z"], e)
    nb = PONY["bones"]; mids = (np.arange(nb) + 0.5) * L / nb; share = np.zeros((len(idx), nb), np.float32)
    t = np.clip((sv - mids[0]) / (L / nb), 0, nb - 1); i0 = np.floor(t).astype(int); fr = t - i0; i1 = np.minimum(i0 + 1, nb - 1)
    share[np.arange(len(idx)), i0] += 1 - fr; share[np.arange(len(idx)), i1] += fr
    p = pf[idx][:, None] * Wm[idx, hcol:hcol + 1]
    Wm[idx, hcol] -= p[:, 0]; Wm[idx, pcol:pcol + nb] += p * share
    locks = _locks(U, hw, pf, Wm, hcol, order, ctx, e)
    # smooth over the model's surface (welded)
    deg = np.bincount(e.ravel(), minlength=nU).astype(np.float32)
    Ws = _smooth(Wm, e, deg, SMOOTH)
    # armpits and groins: the torso/limb boundary in a closed fold is 1 cm wide; spread it so a raised arm or a thigh
    # lifted to the side stretches a band, not a seam (warrior II's front thigh pinched to a bow tie at the hip)
    f = np.zeros(nU, np.float32)
    for c, rad in ctx["pits"] + ctx["groins"]:
        q = ((U - c) / rad) ** 2; f = np.maximum(f, np.clip(1 - q.sum(1), 0, 1))
    m = np.nonzero(f > 0)[0]
    if len(m):
        sub = np.zeros(nU, bool); sub[m] = True; es = e[sub[e[:, 0]] | sub[e[:, 1]]]
        Ws = _smooth(Ws, es, np.maximum(np.bincount(es.ravel(), minlength=nU), 1).astype(np.float32), PIT_SMOOTH, f)
        own_legs(Ws)                                 # the groins meet at the crotch's front: spread, not across it
    # the bra stays on the torso: its side panels, beside the armpit, took the arm's weights and stretched up with a
    # raised arm, the jagged edge between its rose and the armpit's skin (hidden under the arm in the model's texture)
    # dragged across the ribs as skin showing through the bra
    zb = np.nonzero((U[:, 2] > ctx["waist_z"]) & (U[:, 2] < ctx["neck_z"] + 0.08))[0]
    bm = np.zeros(nU, np.float32); bm[zb] = _bra_texels(ob, first[zb])
    bm = _smooth(bm[:, None], e, deg, BRA_SOFT)[:, 0]; bm = np.clip((bm - BRA_EDGE[0]) / (BRA_EDGE[1] - BRA_EDGE[0]), 0, 1)
    armc = [j for j, n in enumerate(order) if n.split(".")[0] in ARM + ("wrist",)
            or n.startswith("finger") or n.startswith("metacarpal")]
    bi = np.nonzero(bm > 0)[0]
    if len(bi):
        a = Ws[np.ix_(bi, armc)].sum(1); rest = np.maximum(1 - a, 0)
        T_ = Ws[bi].copy(); T_[:, armc] = 0
        lone = rest < 1e-3; T_[lone, order.index("spine01")] = 1.0; rest[lone] = 1.0
        T_ /= rest[:, None]
        Ws[bi] = (1 - bm[bi, None]) * Ws[bi] + bm[bi, None] * T_
    top = np.argsort(-Ws, 1)[:, :MAX_INFL]; keep = np.zeros_like(Ws, bool); np.put_along_axis(keep, top, True, 1)
    Ws = np.where(keep & (Ws > 0.004), Ws, 0); Ws /= np.maximum(Ws.sum(1, keepdims=True), 1e-9)
    return Ws[inv], order, Q, locks, {"verts": nU, "flipped": flipped, "hair": int((hw > 0.5).sum()), "ponytail": int((pf > 0.5).sum()),
                               "ponytail_len_m": round(float(L), 3), "band_verts": int(len(m)),
                               "dist_mm_p50": round(float(np.median(dist)) * 1000, 1),
                               "dist_mm_p50_below_neck": round(float(np.median(dist[U[:, 2] < ctx["neck_z"]])) * 1000, 1),
                               "zone": int(zone.sum()), "texel_hair": int(hair.sum()), "off": int((off > 0.5).sum()),
                               "bra_torso_only": int((bm > 0.5).sum())}

LOW_RATIO = 0.06            # the low copy (posing, framing, ground contact): this share of the triangles

def _make_low(ob):
    """A decimated copy with the same weights, shown in the viewport and never rendered. Poses measure it (every IK
    search step re-evaluates what is visible: the full model there made downward dog's search take 15 minutes)."""
    old = bpy.data.objects.get(NAME + "Low")
    if old is not None:
        me = old.data; bpy.data.objects.remove(old, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)
    low = ob.copy(); low.data = ob.data.copy(); low.name = NAME + "Low"
    bpy.context.scene.collection.objects.link(low)
    for m in list(low.modifiers): low.modifiers.remove(m)
    dec = low.modifiers.new("Dec", "DECIMATE"); dec.ratio = LOW_RATIO
    low.hide_viewport = False; bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(low.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    old_me = low.data; low.data = me; me.name = NAME + "Low"; bpy.data.meshes.remove(old_me)
    low.modifiers.remove(dec)
    import full_arms
    full_arms.mask(low)
    mod = low.modifiers.new("Armature", "ARMATURE"); mod.object = ob.modifiers["Armature"].object
    low.hide_render = True
    return low

def _write_groups(ob, Wv, names):
    ob.vertex_groups.clear()
    for j, n in enumerate(names):
        q = np.round(Wv[:, j] * 1024).astype(np.int32); nz = np.nonzero(q > 0)[0]
        if not len(nz): continue
        g = ob.vertex_groups.new(name=n); qv = q[nz]
        for val in np.unique(qv): g.add(nz[qv == val].tolist(), float(val) / 1024.0, "REPLACE")


# ------------------------------------------------------------------ build
def build(log=print):
    r = rig(); c = _cache()
    restore_old_rest()
    import mhpose
    if not c.get("old_rest"): c["old_rest"] = _rest_data(r)
    parts = r.get("old_parts") or _old_parts(); r["old_parts"] = parts
    if "ours" not in c: _measure_ours(c, parts)
    _save(c)
    ob = import_model(); ob.hide_render = False
    Mmp = _place(ob, c); _save(c); _smooth_leggings(ob, log); _plain_leggings(ob, log); _fill_bra_edge(ob, log)
    zb = _paint_racerback(ob, log); ob["band_top"] = float(zb); _paint_pits(ob, zb, log)
    V = _co(ob.data); Vn = np.empty(len(ob.data.vertices) * 3); ob.data.vertices.foreach_get("normal", Vn); Vn = Vn.reshape(-1, 3)
    T = _targets(c, Mmp, V)
    log("targets", {k: [round(x, 3) for x in v] for k, v in T.items() if k[:-1] in JOINT_BONE})
    # our character posed like the model
    _pose_like(T); bpy.context.view_layer.update()
    F = _frames(r); Xp, Np, tris, W, order = _posed_body()
    def region(root):
        cols = [order.index(b) for b in _group(r, root) if b in order]; return W[:, cols].sum(1) > 0.5
    Th, Tf = {}, {}
    for s, sg in SIDES:
        m = region("wrist." + s); src = Xp[m]
        near = np.linalg.norm(V - (src.mean(0) + (np.array(T["wr" + s]) - np.array(F["wrist." + s][0]))), axis=1) < 0.16
        sc, R, t, err = _icp(src, Np[m], V[near], Vn[near], np.array(T["wr" + s]) - np.array(F["wrist." + s][0]))
        Th[s] = (sc, R, t); log("hand", s, "scale %.3f" % sc, "median gap mm %.1f" % (err * 1000))
        m = region("foot." + s); src = Xp[m]
        near = (V[:, 2] < 0.16) & (sg * V[:, 0] > 0.01)
        sc, R, t, err = _icp(src, Np[m], V[near], Vn[near], np.array(T["an" + s]) - np.array(F["foot." + s][0]))
        Tf[s] = (sc, R, t); log("foot", s, "scale %.3f" % sc, "median gap mm %.1f" % (err * 1000))
    # head: face landmarks on both
    eyes_o = (np.array(c["ours"]["mp"])[2] + np.array(c["ours"]["mp"])[5]) / 2
    eyes_m = (Mmp[2] + Mmp[5]) / 2
    if "face_ours" not in c:
        c["face_ours"] = _face3d("ours", parts, [bpy.data.objects["AIBody"]], eyes_o); _save(c)
    fm = _face3d("model", [NAME], [ob], eyes_m)
    ids = sorted(set(c["face_ours"]) & set(fm))
    Thd = _umeyama(np.array([c["face_ours"][i] for i in ids]), np.array([fm[i] for i in ids]))
    log("head scale %.3f" % Thd[0], "points", len(ids))
    Hn = np.array([abs(T["hipL"].x - T["hipR"].x) / 2, (T["hipL"].y + T["hipR"].y) / 2, (T["hipL"].z + T["hipR"].z) / 2])
    Sn = np.array([abs(T["shL"].x - T["shR"].x) / 2, (T["shL"].y + T["shR"].y) / 2, (T["shL"].z + T["shR"].z) / 2])
    new, fmap = _new_frames(r, F, T, Th, Tf, Thd, Hn, Sn)
    X = _proxy(Xp, W, order, fmap)
    import importlib, full_arms
    importlib.reload(full_arms)
    graft = full_arms.prepare(ob, r, new, X, W, order, tris, log); hands = graft["hands"]
    head_bones = _group(r, "head")
    hh, ht = new["head"][0], new["head"][1]
    ctx = {"neck_z": Sn[2], "neck_y": hh.y, "waist_z": float(Hn[2] + 0.18), "chin_z": float((Mmp[9][2] + Mmp[10][2]) / 2 - 0.045),
           "eye_z": float((Mmp[2][2] + Mmp[5][2]) / 2),
           "skull": np.array(hh + (ht - hh) * 0.4),
           "pits": [(np.array([sg * (Sn[0] - PIT[0][0]), Sn[1] + PIT[0][1], Sn[2] - PIT[0][2]]), np.array(PIT[1]))
                    for s, sg in SIDES],
           "groins": [(np.array([sg * (Hn[0] - GROIN[0][0]), Hn[1] + GROIN[0][1], Hn[2] - GROIN[0][2]]), np.array(GROIN[1]))
                      for s, sg in SIDES],
           "legs": {s: _group(r, _leg_root(r, s)) for s, _ in SIDES}, "hands": hands}
    log("ctx", {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else v) for k, v in ctx.items()
                if k not in ("pits", "hands")},
        "mouth", np.round(Mmp[9], 3).tolist())
    Wv, names, Q, locks, info = _transfer(ob, X, Np, tris, W, order, head_bones, ctx)
    log("transfer", info)
    # the rest pose becomes the model's; the ponytail chain hangs from the head
    mhpose.reset(); Mi = r.matrix_world.inverted(); R3 = Mi.to_3x3()
    eb = _edit(r)
    for n, (h, t, z) in new.items():
        b = eb[n]; b.head = Mi @ h; b.tail = Mi @ t; b.align_roll(R3 @ z)
    parent = eb["head"]
    for i in range(PONY["bones"]):
        b = eb.new("ponytail%02d" % (i + 1)); b.head = Mi @ Vector(Q[i]); b.tail = Mi @ Vector(Q[i + 1])
        b.align_roll(R3 @ Vector((1, 0, 0))); b.parent = parent; b.use_deform = True; parent = b
    for s_, h, t in locks:
        b = eb.new("lock." + s_); b.head = Mi @ Vector(h); b.tail = Mi @ Vector(t)
        b.align_roll(R3 @ Vector((1, 0, 0))); b.parent = eb["head"]; b.use_deform = True
    bpy.ops.object.mode_set(mode="OBJECT")
    _write_groups(ob, Wv, names)
    for m in list(ob.modifiers): ob.modifiers.remove(m)
    ob.parent = r; ob.matrix_parent_inverse = r.matrix_world.inverted()
    full_arms.finish(ob, r, graft, Wv, names, log)           # the model's arms masked, MakeHuman's in their place
    _clean_bra_edge(ob, log)                                 # after the cut: that runs up to the bra's own texels
    for o in (ob, bpy.data.objects[full_arms.NAME]): _bounce_grey(o.active_material)
    mod = ob.modifiers.new("Armature", "ARMATURE"); mod.object = r
    mod.use_deform_preserve_volume = False   # dual quaternions ballooned the shoulders into spheres with the arms up
    _make_low(ob)
    for n in parts:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True; o.hide_viewport = True
    ob.hide_viewport = True                  # deformed only when rendering; poses measure the low copy
    r["model"] = NAME; r["rest_flex"] = mhpose.nominal_flex(REST_CURL, 0.5 * REST_CURL); _reload_pose()
    import mhpose as mp2
    mp2.reset(); log("ponytail rest", _pony_rest(r))
    np.save(os.path.join(HERE, "ai_ref", "full_proxy.npy"), X)
    return {"place": c["place"], "transfer": info}


TWIST = (("upperleg01", "upperleg02", 0.5), ("upperarm01", "upperarm02", 0.5), ("lowerarm02", "wrist", 0.5))
# (bone, the next one along the limb, the child's share of their twist). The IK pole turns the whole limb at its root:
# warrior II's front thigh, turned out 90 degrees, all of it where the thigh meets the pelvis, pinched to a bow tie there.

def _bake():
    """The evaluated pose (IK, tracking) as plain local transforms; constraints and their targets removed."""
    r = rig(); bpy.context.view_layer.update(); q = [b for b in r.data.bones if b.parent is None]; seq = []
    while q:
        b = q.pop(0); seq.append(b); q.extend(b.children)
    M = {b.name: r.pose.bones[b.name].matrix.copy() for b in seq}; basis = {}
    for b in seq:
        R = b.matrix_local
        basis[b.name] = (R.inverted() @ b.parent.matrix_local @ M[b.parent.name].inverted() @ M[b.name]) if b.parent \
            else R.inverted() @ M[b.name]
    for pb in r.pose.bones:
        for c in list(pb.constraints): pb.constraints.remove(c)
    for o in list(bpy.data.objects):
        if o.name.startswith("IKT_"): bpy.data.objects.remove(o, do_unlink=True)
    for n, B in basis.items(): r.pose.bones[n].matrix_basis = B
    bpy.context.view_layer.update()

def _spread_twist():
    """Share each limb's twist between a bone and its twist segment (TWIST); every bone below keeps its place: the parent
    turns by -phi about its own axis and the child by phi about that same axis in its frame."""
    r = rig(); y = Vector((0, 1, 0)); out = {}
    def twist_of(qq, axis):
        t = 2 * math.atan2(Vector((qq.x, qq.y, qq.z)).dot(axis), qq.w); return (t + math.pi) % (2 * math.pi) - math.pi
    for a, b, k in TWIST:
        for s, _ in SIDES:
            A, B = r.pose.bones[a + "." + s], r.pose.bones[b + "." + s]
            if B.parent is None or B.parent.name != A.name: continue
            Rab = (A.bone.matrix_local.inverted() @ B.bone.matrix_local).to_quaternion()
            axis_b = (Rab.inverted() @ y).normalized()
            qa, qb = A.matrix_basis.to_quaternion(), B.matrix_basis.to_quaternion()
            ta, tb = twist_of(qa, y), twist_of(qb, axis_b)
            phi = k * (ta + tb) - tb            # the child ends with its share (again: 0, so the film can call it per frame)
            la, sa = A.matrix_basis.to_translation(), A.matrix_basis.to_scale()
            lb, sb = B.matrix_basis.to_translation(), B.matrix_basis.to_scale()
            qa2 = qa @ Quaternion(y, -phi); qb2 = Quaternion(axis_b, phi) @ qb
            A.matrix_basis = Matrix.LocRotScale(la, qa2, sa); B.matrix_basis = Matrix.LocRotScale(lb, qb2, sb)
            out[a + "." + s] = round(math.degrees(phi), 1)
    bpy.context.view_layer.update()
    return out

DEBUG_PONY = False
def _r3(v): return [round(x, 3) for x in v]

def _pony_names(): return ["ponytail%02d" % (i + 1) for i in range(PONY["bones"])]

def _skull(r):
    hb = r.pose.bones["head"]; return r.matrix_world @ (hb.head + (hb.tail - hb.head) * 0.4)

def _body_bvh(names):
    """The posed low copy without the ponytail's own faces (world space)."""
    low = bpy.data.objects[NAME + "Low"]; dg = bpy.context.evaluated_depsgraph_get(); ev = low.evaluated_get(dg)
    me = ev.to_mesh(); Mw = low.matrix_world
    P = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3) @ np.array(Mw.to_3x3()).T + np.array(Mw.translation)
    gid = {low.vertex_groups[n].index for n in names if n in low.vertex_groups}
    pw = np.zeros(len(me.vertices))
    for v in me.vertices:                    # the evaluated mesh: the hands' mask drops vertices
        for g in v.groups:
            if g.group in gid: pw[v.index] += g.weight
    me.calc_loop_triangles(); T = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", T)
    T = T.reshape(-1, 3); T = T[(pw[T] < 0.05).all(1)]
    bvh = BVHTree.FromPolygons([tuple(p) for p in P], T.tolist()); ev.to_mesh_clear()
    return bvh

def _clearance(bvh, p):
    co, nrm, f, dist = bvh.find_nearest(p)
    if co is None: return 1e9, None, None
    return (dist if (p - co).dot(nrm) >= 0 else -dist), co, nrm

def _pony_rest(r):
    """At rest: each chain bone's tail distance from the skull centre and its clearance from the body. on_pose keeps the
    ponytail at least this far out (with PONY["margin"] for clearance only where it had it at rest: the modelled ponytail
    lies on the nape, and pushing it a margin off lifted it into a stiff tail)."""
    names = _pony_names(); bpy.context.view_layer.update(); bvh = _body_bvh(names); C = _skull(r); out = {}
    for n in names:
        t = r.matrix_world @ r.pose.bones[n].tail; c, _, _ = _clearance(bvh, t)
        r.data.bones[n]["r_skull"] = (t - C).length; r.data.bones[n]["clear"] = min(c, PONY["margin"]); out[n] = (round((t - C).length, 3), round(c, 3))
    return out

def on_pose():
    """Called by mhpose.ground() at the end of every pose: the pose is baked and each limb's twist shared with its twist
    segment (_spread_twist); the ponytail hangs for the pose. Each chain bone turns from where the head carried it toward
    the direction it hangs at rest (PONY["keep"]), its tail no nearer the skull centre, or the body, than at rest
    (_pony_rest) and above the floor."""
    _bake(); twist = _spread_twist()
    r = rig(); names = _pony_names()
    if any(n not in r.pose.bones for n in names) or "r_skull" not in r.data.bones[names[0]]: return twist
    for n in names: r.pose.bones[n].matrix_basis = Matrix.Identity(4)   # from where the head carries it (idempotent:
    bpy.context.view_layer.update()                                       # the film calls it on blended poses too)
    bvh = _body_bvh(names); Mr = r.matrix_world; Ri = Mr.inverted().to_3x3(); moved = []
    hb = r.pose.bones["head"]; skull = _skull(r)
    hx = (Mr.to_3x3() @ (hb.matrix.to_3x3() @ hb.bone.matrix_local.to_3x3().inverted()) @ Vector((1, 0, 0))).normalized()
    pushes = []; hips = Mr @ r.pose.bones["root"].head
    drape = Vector((skull.x - hips.x, skull.y - hips.y, 0))           # the floor direction from the hips to the head
    if drape.length < 1e-3: drape = Vector((0, -1, 0))
    for n, keep in zip(names, PONY["keep"]):
        pb = r.pose.bones[n]; b = r.data.bones[n]
        head = Mr @ pb.head; L = b.length
        rigid = (Mr.to_3x3() @ pb.y_axis).normalized(); rest = (Mr.to_3x3() @ b.matrix_local.col[1].xyz).normalized()   # (Bone.y_axis is in the parent's frame)
        # turn toward the rest direction (a blend of the two vectors breaks down when the head is upside down and
        # they point opposite ways: downward dog's ponytail swung out sideways); nearly opposite, it swings over the
        # back of the head
        ang = rigid.angle(rest); axis = rigid.cross(rest)
        if axis.length < 0.25: axis = hx
        axis = axis.normalized(); away = head + rigid * L - skull
        if ang > math.pi / 2 and axis.cross(rigid).dot(away) < 0:   # the short way runs through the head: upside down,
            axis = -axis; ang = 2 * math.pi - ang                       # hair falls off the back of the head instead
        d = Quaternion(axis, keep * ang) @ rigid if ang > 1e-4 else rigid
        tail = head + d * L; k = 0; rs, cl = b["r_skull"], b["clear"]
        for k in range(6):                              # no nearer the skull centre, or the body, than at rest
            v = tail - skull
            if v.length < rs - 1e-4:
                tail = skull + v.normalized() * rs; tail = head + (tail - head).normalized() * L; continue
            c, co, nrm = _clearance(bvh, tail)
            if co is None or cl <= 0 or c >= cl - 1e-4: break    # (inside the hair at rest: the skull test only)
            tail = co + nrm * cl; tail = head + (tail - head).normalized() * L
        pushes.append(k)
        if DEBUG_PONY: print("PONY", n, "head", _r3(head), "rigid", _r3(rigid), "rest", _r3(rest), "d", _r3(d), "tail", _r3(tail),
                             "skull", _r3(skull), "rs %.3f" % rs, "k", k)
        fz = PONY["margin"] * 0.5
        near = 1 - (tail.z - fz) / PONY["soft"]          # nearing the floor it bends away from the body, so the hair
        if 0 < near < 1 and tail.z >= fz:                # meets the floor at a slant, not folded square onto it
            tail = head + ((tail - head).normalized() + drape.normalized() * near).normalized() * L
        if tail.z < fz:                                 # on the floor it lies along it, away from the body (pushed up
            flat = Vector((tail.x - head.x, tail.y - head.y, 0))   # off it, downward dog's piled into folds)
            if flat.length < 0.3 * L: flat = drape
            drop = max(head.z - fz, 0.0); run = math.sqrt(max(L * L - drop * drop, 0.0))
            tail = Vector((head.x, head.y, fz)) + flat.normalized() * run
        d = (tail - head).normalized()
        cur = pb.y_axis.normalized(); q = cur.rotation_difference((Ri @ d).normalized())
        hp = pb.head.copy()
        pb.matrix = Matrix.Translation(hp) @ q.to_matrix().to_4x4() @ Matrix.Translation(-hp) @ pb.matrix
        bpy.context.view_layer.update()
        moved.append(round(math.degrees(rigid.angle(d)), 1))
    return {"twist": twist, "ponytail_deg": moved, "pushes": pushes, "locks_deg": _hang_locks(r)}

def _hang_locks(r):
    """LOCKS: each side lock turns `keep` of the way from where the head carries it toward the direction it hangs in at
    rest; nearly opposite (upside down), it swings out sideways, away from the head (round the head's own axis it went
    through the face or the ear), its tail `margin` off the body."""
    names = [n for n in ("lock.L", "lock.R") if n in r.pose.bones]
    if not names: return []
    for n in names: r.pose.bones[n].matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    bvh = _body_bvh(names); Mr = r.matrix_world; Ri = Mr.inverted().to_3x3(); skull = _skull(r); out = []
    for n in names:
        pb = r.pose.bones[n]; b = r.data.bones[n]; head = Mr @ pb.head; L = b.length
        rigid = (Mr.to_3x3() @ pb.y_axis).normalized(); rest = (Mr.to_3x3() @ b.matrix_local.col[1].xyz).normalized()
        ang = rigid.angle(rest); axis = rigid.cross(rest)
        if ang > math.radians(150):
            o = head - skull; o = o - rigid * o.dot(rigid); axis = rigid.cross(o)
        d = Quaternion(axis.normalized(), LOCKS["keep"] * ang) @ rigid if ang > 1e-4 and axis.length > 1e-9 else rigid
        tail = head + d * L
        for _ in range(3):
            c, co, nrm = _clearance(bvh, tail)
            if co is None or c >= LOCKS["margin"] - 1e-4: break
            tail = co + nrm * LOCKS["margin"]; tail = head + (tail - head).normalized() * L
        d = (tail - head).normalized(); q = pb.y_axis.normalized().rotation_difference((Ri @ d).normalized())
        hp = pb.head.copy()
        pb.matrix = Matrix.Translation(hp) @ q.to_matrix().to_4x4() @ Matrix.Translation(-hp) @ pb.matrix
        bpy.context.view_layer.update(); out.append(round(math.degrees(rigid.angle(d)), 1))
    return out
