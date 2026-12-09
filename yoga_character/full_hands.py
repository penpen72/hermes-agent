"""The complete model's hands: MakeHuman's, grafted on at the wrist (full_model.build calls prepare() and finish()).

The model's four fingers are one fused block: a cross-section through the middle phalanges is a single outline with
four lobes. Any pose that straightened, spread or curled them stretched the webs between them (mittens, claws, lumps at
the knuckles), and no finger bones could be fitted inside them (the ring and little fingers' chains ended in the palm).
Our MakeHuman body's hand has separate fingers and is rigged for this skeleton, so it replaces the model's from the
wrist on:

- prepare(): our hand as posed like the model (the proxy, placed by the hand's ICP similarity) is scaled about the
  wrist joint so its wrist section matches the model's in size (SIZE_AT) and moved so the two sections share a centre;
  the hand's bones move with it. The right hand is the left one mirrored: the model is mirror-symmetric, while the two
  ICP fits differed by 10% in scale.
- finish(): the model's hand is masked from GRAFT["cut"] past the wrist joint (vertex group `HandCut`, a Mask modifier
  on the model and its low copy) and fades out just before that (point attribute `handcut`, a transparent mix in its
  material). The grafted hands (object `HeroHands`) reach GRAFT["back"] up the forearm; there they lie GRAFT["depth"]
  under the model's skin and take the model's weights, blending to their own shape and MakeHuman's weights past the
  cut. Their material is the model's with MakeHuman's skin texture, toned to the model's forearm.
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

NAME = "HeroHands"
GRAFT = dict(cut=0.006, back=0.030, fade=(0.014, 0.002), conform=(0.004, 0.008), depth=0.0004, colour=(0.004, 0.030))
# m along the forearm from the wrist joint: the model's hand is masked from `cut` on; the graft starts `back` before the
# cut; the model fades out from fade[0] to fade[1] before the cut; the graft lies `depth` under the model's skin up to
# conform[0] before the cut and has its own shape from conform[1] past it; it wears the model's colours up to colour[0]
# past the cut and its own texture from colour[1] past it (our texture's wrist creases are pinker: a ring)
SIZE_AT = (-0.012, -0.004, 0.004)   # m along the forearm from the wrist joint: sections whose sizes set the hand's scale
HAND_PARTS = ("wrist", "finger", "metacarpal")
ARM_PARTS = HAND_PARTS + ("lowerarm", "upperarm")


def _fm():
    import full_model
    return full_model

def _part(n, s, parts): return n.endswith("." + s) and n.split(".")[0].startswith(parts)
def _image(ob): return next(n.image for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
def _mirror_name(n): return n[:-2] + ".R" if n.endswith(".L") else n
def _mx(p): return np.asarray(p, float) * np.array([-1.0, 1.0, 1.0])

def _hero(ob):
    """The model welded at its texture seams (world space): points, triangles, and the map from its vertices."""
    fm = _fm(); me = ob.data; V = fm._co(me, ob.matrix_world); first, inv = fm._weld(V)
    tri = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", tri)
    return V, V[first], inv[tri.reshape(-1, 3)], inv

def _components(n, tri):
    lab = np.arange(n); e = np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]
    while True:
        old = lab.copy(); m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        np.minimum.at(lab, e[:, 0], m); np.minimum.at(lab, e[:, 1], m); lab = lab[lab]
        if (lab == old).all(): return lab

def _arm_piece(U, tri, w, fa):
    """The model's forearm and hand near wrist w (mask over U): the connected piece the forearm is in. At rest the hand
    touches the thigh, which is within reach of any distance test."""
    near = np.linalg.norm(U - w, axis=1) < 0.25; ax = (U - w) @ fa
    rad = np.linalg.norm((U - w) - ax[:, None] * fa, axis=1)
    lab = _components(len(U), tri[near[tri].all(1)])
    fore = near & (ax > -0.06) & (ax < -0.02) & (rad < 0.035)
    return near & (lab == np.bincount(lab[fore]).argmax()) & (ax > -0.09)

def _section(P, T, o, d):
    """The cross-section of triangles T by the plane through o normal to d: centre and mean radius (length-weighted)."""
    s = (P - o) @ d; S = s[T]; T = T[(S.min(1) < 0) & (S.max(1) > 0)]; S = s[T]
    mids, lens = [], []
    for t, st in zip(T, S):
        pts = [P[t[i]] + st[i] / (st[i] - st[j]) * (P[t[j]] - P[t[i]])
               for i, j in ((0, 1), (1, 2), (2, 0)) if (st[i] > 0) != (st[j] > 0)]
        if len(pts) == 2: mids.append((pts[0] + pts[1]) / 2); lens.append(np.linalg.norm(pts[1] - pts[0]))
    mids, lens = np.array(mids), np.array(lens)
    c = (mids * lens[:, None]).sum(0) / lens.sum()
    return c, float((np.linalg.norm(mids - c, axis=1) * lens).sum() / lens.sum())

def _forearm(new, s):
    h, t, _ = new["lowerarm02." + s]; d = np.array(t - h); return d / np.linalg.norm(d)


def prepare(ob, r, new, X, W, order, tris, log=print):
    """Move the hand bones in `new` (both sides) onto the graft; returns the graft (left hand) and the hands' bone
    segments for full_model._hand_weights."""
    fm = _fm(); body = bpy.data.objects["Body"]
    _, U, tri, _ = _hero(ob)
    w0 = np.array(new["wrist.L"][0]); fa = _forearm(new, "L")
    Th = tri[_arm_piece(U, tri, w0, fa)[tri].all(1)]
    ours = W[:, [j for j, n in enumerate(order) if _part(n, "L", ARM_PARTS)]].sum(1) > 0.5
    Tx = tris[ours[tris].all(1)]
    sizes = [_section(U, Th, w0 + fa * a, fa)[1] / _section(X, Tx, w0 + fa * a, fa)[1] for a in SIZE_AT]
    k = float(np.mean(sizes))
    dt = _section(U, Th, w0, fa)[0] - (w0 + k * (_section(X, Tx, w0, fa)[0] - w0))
    move = lambda p: w0 + k * (np.asarray(p, float) - w0) + dt
    log("hands: scale %.3f" % k, "sections", np.round(sizes, 3).tolist(), "shift mm", np.round(dt * 1000, 1).tolist())
    group = fm._group(r, "wrist.L")
    for b in group:
        h, t, z = new[b]; new[b] = (Vector(move(h)), Vector(move(t)), z)
    for b in group:                                        # the right hand: the left one mirrored
        h, t, z = new[b]; rb = _mirror_name(b); zr = Vector((-z.x, z.y, z.z))
        if zr.dot(new[rb][2]) < 0: zr = -zr
        new[rb] = (Vector(_mx(h)), Vector(_mx(t)), zr)
    for s in ("L", "R"):                                   # the forearm ends at the wrist joint
        h, t, z = new["lowerarm02." + s]; new["lowerarm02." + s] = (h, new["wrist." + s][0].copy(), z)
    w1 = np.array(new["wrist.L"][0]); P = move(X); sP = (P - w1) @ fa
    hw = W[:, [j for j, n in enumerate(order) if _part(n, "L", HAND_PARTS)]].sum(1)
    keep = ours & ((hw > 0.01) | (sP > GRAFT["cut"] - GRAFT["back"]))
    me = body.data; uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    faces, uvs = [], []
    for p in me.polygons:
        vs = list(p.vertices)
        if keep[vs].all(): faces.append(vs); uvs.append(uv[p.loop_start:p.loop_start + p.loop_total])
    vid = np.unique(np.concatenate(faces)); remap = np.full(len(X), -1); remap[vid] = np.arange(len(vid))
    hands = {s: [(b, np.array(new[b][0]), np.array(new[b][1])) for b in fm._group(r, "wrist." + s)] for s in ("L", "R")}
    return {"P": P[vid], "faces": [remap[f].tolist() for f in faces], "uvs": uvs, "W": W[vid], "order": list(order),
            "w": w1, "fa": fa, "hands": hands, "image": _image(body)}


def _alpha(mat):
    """The model's material: transparent as its `handcut` attribute rises (absent, as on other objects: opaque), and to
    every ray but the camera's wherever it fades. (Half there, it shaded the graft under it, a dark band round the
    wrist; and light bounced between the two skins 0.4 mm apart, a saturated pink ring.)"""
    nt = mat.node_tree
    if "HandCutMix" in nt.nodes: return
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); src = out.inputs["Surface"].links[0].from_socket
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "handcut"; at.name = "HandCutAttr"
    lp = nt.nodes.new("ShaderNodeLightPath")
    any_ = nt.nodes.new("ShaderNodeMath"); any_.operation = "GREATER_THAN"; any_.inputs[1].default_value = 1e-3
    sh = nt.nodes.new("ShaderNodeMath"); sh.operation = "MULTIPLY"
    fac = nt.nodes.new("ShaderNodeMath"); fac.operation = "MAXIMUM"; fac.name = "HandCutFac"
    nt.links.new(at.outputs["Fac"], any_.inputs[0]); nt.links.new(any_.outputs[0], sh.inputs[0])
    cam = nt.nodes.new("ShaderNodeMath"); cam.operation = "SUBTRACT"; cam.inputs[0].default_value = 1.0
    nt.links.new(lp.outputs["Is Camera Ray"], cam.inputs[1]); nt.links.new(cam.outputs[0], sh.inputs[1])
    nt.links.new(at.outputs["Fac"], fac.inputs[0]); nt.links.new(sh.outputs[0], fac.inputs[1])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mix = nt.nodes.new("ShaderNodeMixShader"); mix.name = "HandCutMix"
    nt.links.new(fac.outputs[0], mix.inputs[0]); nt.links.new(src, mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])

def _hand_material(mat, image, tone):
    """The model's material on MakeHuman's skin texture, multiplied by `tone` (linear RGB)."""
    m = mat.copy(); m.name = NAME; nt = m.node_tree
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE"); tex.image = image
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    mul = nt.nodes.new("ShaderNodeMix"); mul.name = "HandTone"; mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    a, b = [i for i in mul.inputs if i.type == "RGBA"][:2]; b.default_value = (*tone, 1.0)
    nt.links.new(tex.outputs["Color"], a)
    col = nt.nodes.new("ShaderNodeAttribute"); col.attribute_name = "herocol"
    fac = nt.nodes.new("ShaderNodeAttribute"); fac.attribute_name = "heromix"
    mix = nt.nodes.new("ShaderNodeMix"); mix.name = "HandHeroMix"; mix.data_type = "RGBA"
    a2, b2 = [i for i in mix.inputs if i.type == "RGBA"][:2]
    nt.links.new(fac.outputs["Fac"], mix.inputs[0]); nt.links.new(next(o for o in mul.outputs if o.type == "RGBA"), a2)
    nt.links.new(col.outputs["Color"], b2); nt.links.new(next(o for o in mix.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])
    return m

def _texels(image, uv):
    """Linear RGB of `image` at uv (nearest texel; 8-bit sRGB pixels)."""
    w, h = image.size; px = np.empty(w * h * 4, np.float32); image.pixels.foreach_get(px); px = px.reshape(h, w, 4)
    c = px[np.clip(((uv[:, 1] % 1) * h).astype(int), 0, h - 1), np.clip(((uv[:, 0] % 1) * w).astype(int), 0, w - 1), :3]
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def _ramp(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)


def finish(ob, r, g, Wv, names, log=print):
    """Mask and fade the model's hands, build the grafted hands. `Wv`, `names`: the model's weights (per vertex)."""
    old = bpy.data.objects.get(NAME)
    if old is not None:
        me = old.data; bpy.data.objects.remove(old, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)
    V, U, tri, inv = _hero(ob); fm = _fm()
    frames = {"L": (g["w"], g["fa"]), "R": (_mx(g["w"]), _mx(g["fa"]))}
    cut = np.zeros(len(U), bool); fade = np.zeros(len(U))
    for s, (w, fa) in frames.items():
        arm = _arm_piece(U, tri, w, fa); sv = (U - w) @ fa
        cut |= arm & (sv > GRAFT["cut"])
        f = (sv - (GRAFT["cut"] - GRAFT["fade"][0])) / (GRAFT["fade"][0] - GRAFT["fade"][1])
        fade = np.where(arm, np.maximum(fade, np.clip(f, 0, 1)), fade)
    cv = cut[inv]; grp = ob.vertex_groups.new(name="HandCut"); grp.add(np.nonzero(cv)[0].tolist(), 1.0, "REPLACE")
    at = ob.data.attributes.new("handcut", "FLOAT", "POINT"); at.data.foreach_set("value", np.where(cv, 1.0, fade[inv]).astype(np.float32))
    # the two hands' mean colours (the model's own hand, now hidden, against ours): the tone our texture is multiplied by.
    # (Compared on the forearm, the hands came out paler than the arm: our texture's hand is lighter than its forearm.)
    me = ob.data; lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    hero_c = _texels(_image(ob), uv[cv[lv]]).mean(0)
    nL = len(g["P"]); w, fa = frames["L"]; past = (g["P"] - w) @ fa > GRAFT["cut"]
    fuv = np.concatenate(g["uvs"]); fv = np.concatenate(g["faces"])
    mh_c = _texels(g["image"], fuv[past[fv]]).mean(0)
    tone = np.clip(hero_c / np.maximum(mh_c, 1e-4), 0.5, 4.0)
    log("hands: tone", np.round(tone, 3).tolist(), "model", np.round(hero_c, 3).tolist(), "ours", np.round(mh_c, 3).tolist())
    hmat = _hand_material(ob.active_material, g["image"], tone)
    _alpha(ob.active_material)
    m = ob.modifiers.new("HandCut", "MASK"); m.vertex_group = "HandCut"; m.invert_vertex_group = True
    # both hands' points, conformed to the model's forearm up to the cut
    P = np.r_[g["P"], _mx(g["P"])]; side = np.r_[np.zeros(nL, int), np.ones(nL, int)]
    sv = np.array([(p - frames["LR"[k]][0]) @ frames["LR"[k]][1] for p, k in zip(P, side)])
    c0, c1 = GRAFT["conform"]; b = _ramp((GRAFT["cut"] + c1 - sv) / (c0 + c1))
    k0, k1 = GRAFT["colour"]; hm = _ramp((GRAFT["cut"] + k1 - sv) / (k1 - k0))
    bvh = BVHTree.FromPolygons(U.tolist(), tri.tolist()); hit_uv = np.zeros((len(P), 2))
    for i in np.nonzero((b > 0) | (hm > 0))[0]:
        co, n, f, _ = bvh.find_nearest(Vector(P[i]))
        P[i] += b[i] * (np.array(co) - np.array(n) * GRAFT["depth"] - P[i])
        A, B_, C = U[tri[f]]; v0, v1, v2 = B_ - A, C - A, np.array(co) - A          # the model's uv there (triangles:
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1     # loops 3f..3f+2)
        den = max(d00 * d11 - d01 * d01, 1e-18); bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den
        hit_uv[i] = np.array([1 - bv - bw, bv, bw]) @ uv[3 * f:3 * f + 3]
    # up to the cut the graft wears the model's own colours (seen through its fade: our forearm's texture is more orange)
    herocol = np.ones((len(P), 4), np.float32); herocol[:, :3] = _texels(_image(ob), hit_uv)
    # weights: the model's (nearest vertex) up to the cut, MakeHuman's past it
    allnames = list(names) + [n for n in g["order"] + [_mirror_name(n) for n in g["order"]] if n not in names]
    allnames = list(dict.fromkeys(allnames)); col = {n: j for j, n in enumerate(allnames)}
    Wg = np.zeros((2 * nL, len(allnames)), np.float32)
    for j, n in enumerate(g["order"]):
        Wg[:nL, col[n]] += g["W"][:, j]; Wg[nL:, col[_mirror_name(n)]] += g["W"][:, j]
    near = np.nonzero(np.min([np.linalg.norm(V - fr[0], axis=1) for fr in frames.values()], 0) < 0.10)[0]
    kd = KDTree(len(near))
    for i, v in enumerate(near): kd.insert(V[v], i)
    kd.balance()
    Wh = np.zeros(len(allnames), np.float32)
    for i in np.nonzero(b > 0)[0]:
        Wh[:] = 0; Wh[:len(names)] = Wv[near[kd.find(P[i])[1]]]
        Wg[i] = b[i] * Wh + (1 - b[i]) * Wg[i]
    Wg /= np.maximum(Wg.sum(1, keepdims=True), 1e-9)
    # the object
    faces = g["faces"] + [[v + nL for v in reversed(f)] for f in g["faces"]]
    uvs = np.concatenate(g["uvs"] + [u[::-1] for u in g["uvs"]])
    mesh = bpy.data.meshes.new(NAME); mesh.from_pydata(P.tolist(), [], faces); mesh.update()
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs.ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool)); mesh.materials.append(hmat)
    mesh.color_attributes.new("herocol", "FLOAT_COLOR", "POINT").data.foreach_set("color", herocol.ravel())
    mesh.attributes.new("heromix", "FLOAT", "POINT").data.foreach_set("value", hm.astype(np.float32))
    oh = bpy.data.objects.new(NAME, mesh); bpy.context.scene.collection.objects.link(oh)
    oh.parent = r; oh.matrix_parent_inverse = r.matrix_world.inverted()
    fm._write_groups(oh, Wg, allnames)
    oh.modifiers.new("Armature", "ARMATURE").object = r
    sub = oh.modifiers.new("Sub", "SUBSURF"); sub.levels = 0; sub.render_levels = 2
    log("hands: graft verts %d, model verts cut %d" % (len(P), int(cv.sum())))
    return oh

def mask(low):
    """The low copy without the model's hands (it has their group from the model); call before its Armature."""
    if "HandCut" not in low.vertex_groups: return
    m = low.modifiers.new("HandCut", "MASK"); m.vertex_group = "HandCut"; m.invert_vertex_group = True
