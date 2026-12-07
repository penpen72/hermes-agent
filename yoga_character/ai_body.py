"""The character built on the user's AI-generated model (ai_ref/3d_result.glb, loaded and aligned by ai_face.py): its
head, hair, torso and sports bra are used as they are; our MakeHuman arms, legs and leggings complete it, and our
MakeHuman skeleton drives everything.

  1. align: uniform scale and position from the shoulders (ai_face.align_body), and the face transform between the
     GLB's face and ours (ai_face.face_transform), used to find the GLB's head centre and chin.
  2. trim: the GLB's arms go. They were modelled hanging against the torso, so the inside of the armpit is fused
     geometry; un-posing it into our skeleton's rest pose (arms 43 deg out) stretched it into a web. ai_segment.py
     splits the GLB along its surface into torso / left arm / right arm; the arms and the torso within ARM_CUT of them
     are removed, and the GLB fades in over the next ARM_FADE, over our own shoulder and armpit. Its ponytail goes as
     well (ours is laid for every pose: a rigid one stuck out in downward-facing dog), and so do loose strands below
     the chin.
  3. bind: our arms are posed like the GLB's were (~10 deg from the body), bone weights are copied from the torso and
     head of our posed body to every GLB vertex (nearest surface point; the head through the face transform, so the
     GLB's slightly larger head takes our head's weights), then the GLB is "un-posed" with the inverse of that
     skinning: it sits in our rest pose and follows the skeleton like our own body.
  4. attach: the fades become the GLB's alpha, our body and leggings are masked where the opaque GLB covers them, our
     head, hair and bra are hidden, our skin is toned to the GLB's, and our ponytail is tied onto the GLB's hair.

build() runs all of it on a freshly built character (cmd_rebuild.py, then cmd_aibody.py).
"""
import bpy, bmesh, math, os, hashlib, subprocess
import numpy as np
from mathutils import Vector, Matrix
import ai_face

ARM_BONES = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02")
ARM_CUT = 0.02       # the GLB's torso within this distance (along its surface) of its arms is removed with the arms
ARM_FADE = 0.02      # then the GLB fades in over this distance, over our own shoulder and armpit
WAIST_FADE = 0.02    # the GLB's bottom edge (the leggings' waistband) fades into our leggings over this height
COVER_NEAR = 0.02    # our body and leggings this close to the opaque GLB are masked (it covers them) ...
COVER_MARGIN = 0.015 # ... unless they are this close to where it fades: there they show through
HEAD_PARTS = ("Eyes", "Eyelashes", "Lashes", "BrowHairs", "Teeth", "Tongue", "MouthInner", "Hair", "ScalpHair", "Bangs",
              "SideWisps", "Flyaways", "Bun", "BunStrands")      # our ponytail and its tie stay: they hang with the pose
BRA_PARTS = ("Bra", "BraBand", "StrapL", "StrapR")
PONYTAIL_OFF = 0.115     # (our head's size) GLB hair behind its head, further than this from the head's centre: its ponytail
HAIR_LUMA = 0.30         # GLB texture darker than this is hair
HAIR_COLOR = dict(melanin=0.80, redness=0.55)   # our ponytail re-coloured to the GLB's darker brown
BODY_TONE = (1.21, 1.27, 1.35)   # our skin multiplied to meet the GLB's paler, pinker skin (median skin albedo:
                                 # GLB sRGB 240/196/173, our body 216/174/150)
HERE = os.path.dirname(os.path.abspath(__file__))
SEGMENT = os.path.join(HERE, "ai_segment.py")

def _smooth(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)

def _co(ob):
    """World-space vertex positions of a mesh object, (n, 3)."""
    me = ob.data; co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world); return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]

def _luma(me):
    """Texture luminance at every vertex (the glTF importer's image)."""
    tex = next(n.image for n in me.materials[0].node_tree.nodes if n.type == "TEX_IMAGE" and n.image)
    W, H = tex.size; px = np.empty(W * H * 4, np.float32); tex.pixels.foreach_get(px); px = px.reshape(H, W, 4)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    rgb = px[np.clip((uv[:, 1] * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1), :3]
    out = np.ones(len(me.vertices)); out[vi] = rgb @ np.array([0.30, 0.59, 0.11]); return out

def _arm_axes(A, rig):
    """Direction of each hanging GLB arm: a line through the centres of its cross-sections where it is clear of the torso."""
    B = rig.data.bones; out = {}
    for side, sg in (("L", 1), ("R", -1)):
        sh = rig.matrix_world @ B["upperarm01." + side].head_local; pts = []
        for z in np.arange(sh.z - 0.08, A[:, 2].min() + 0.02, -0.01):
            S = A[(np.abs(A[:, 2] - z) < 0.004) & (sg * A[:, 0] > 0.02)]
            if len(S) < 20: continue
            xs = np.sort(sg * S[:, 0]); gaps = np.diff(xs); k = int(np.argmax(gaps))
            if gaps[k] < 0.008: continue
            arm = S[sg * S[:, 0] > xs[k] + 1e-6]
            if 40 < len(arm) < 600: pts.append(arm.mean(0))
        P = np.array(pts); c = P.mean(0); u = np.linalg.svd(P - c)[2][0]
        out[side] = Vector(-u if u[2] > 0 else u)
    return out

def _segment(ai, rig, co):
    """Torso / left arm / right arm labels and the signed distance to their boundary (ai_segment.py, cached in ai_ref/)."""
    me = ai.data
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2)
    sh = np.array([tuple(rig.matrix_world @ rig.data.bones["upperarm01." + s].head_local) for s in "LR"])
    key = hashlib.sha1(np.round(co, 5).tobytes() + np.round(sh, 4).tobytes()).hexdigest()[:16]
    out = os.path.join(ai_face.REF, "segments.npz")
    if not os.path.exists(out) or str(np.load(out)["key"]) != key:
        src = os.path.join(ai_face.REF, "graph.npz"); np.savez(src, co=co, edges=ed, shoulder=sh, key=key)
        subprocess.run(["uv", "run", "-q", "--with", "numpy>=1.26,<3", "--with", "scipy>=1.11,<2", "python", "-I",
                        SEGMENT, src, out], check=True)
        os.remove(src)
    d = np.load(out)
    if "piece" not in d: os.remove(out); return _segment(ai, rig, co)     # written before pieces were added
    return d["label"], d["sdist"], d["piece"]

def _head_frame(ai, rig, body):
    """The face transform (GLB -> ours) and, through it, the GLB's head centre and chin (world)."""
    import mhlib
    s, R, t, info = ai_face.face_transform(ai)
    hb = rig.data.bones["head"]; ours = rig.matrix_world @ ((hb.head_local + hb.tail_local) / 2)
    ez, ey = mhlib.eye_level(body)
    chin = min((v.co for v in body.data.vertices if abs(v.co.x) < 0.004 and ez - 0.16 < v.co.z < ez - 0.05 and v.co.y < ey + 0.02),
               key=lambda c: c.z)
    back = lambda p: R.T @ (np.array(tuple(p)) - t) / s
    return dict(s=s, R=R, t=t, head_c=back(ours), chin=back(body.matrix_world @ chin), info=info)

def trim(ai, label, sdist, piece, hf, rig):
    """Remove the GLB's arms, ponytail and loose strands below the chin; store the seam fades as attribute 'aifade'."""
    am = ai.data; am.transform(ai.matrix_world); ai.matrix_world = Matrix.Identity(4)
    co = _co(ai); luma = _luma(am); hc = hf["head_c"]; s = hf["s"]
    B = rig.data.bones; z_sh = (rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)).z
    hair = (luma < HAIR_LUMA) & (co[:, 2] > z_sh)            # its ponytail ends 5 cm above the shoulders
    tail = hair & (co[:, 1] > hc[1] - 0.01) & (np.linalg.norm(co - hc, axis=1) > PONYTAIL_OFF / s)
    strands = hair & (co[:, 2] < hf["chin"][2] - 0.005) & (co[:, 1] < hc[1]) & (np.abs(co[:, 0] - hc[0]) > 0.035 / s)
    # strands come in pieces of their own: a piece mostly in the ponytail goes whole (its lighter strands too)
    npc = piece.max() + 1; cnt = np.bincount(piece, minlength=npc)
    whole = np.bincount(piece, weights=tail.astype(float), minlength=npc) > 0.5 * cnt
    tail |= whole[piece]
    arms = (label > 0) | (np.isfinite(sdist) & (sdist > -ARM_CUT))
    f_arm = np.where(np.isfinite(sdist), _smooth((-sdist - ARM_CUT) / ARM_FADE), 1.0)
    f_waist = _smooth((co[:, 2] - co[~arms, 2].min()) / WAIST_FADE)
    fade = am.attributes.get("aifade") or am.attributes.new("aifade", "FLOAT", "POINT")
    fade.data.foreach_set("value", (f_arm * f_waist).astype(np.float32))
    drop = np.nonzero(arms | tail | strands)[0]
    bm = bmesh.new(); bm.from_mesh(am); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in drop], context="VERTS"); bm.to_mesh(am); bm.free()
    for p in am.polygons: p.use_smooth = True
    return {"arms": int(arms.sum()), "ponytail": int(tail.sum()), "strands": int((strands & ~tail).sum()), "left": len(am.vertices)}

def _skin_matrices(rig, names):
    return np.array([np.array(rig.pose.bones[n].matrix @ rig.data.bones[n].matrix_local.inverted()) for n in names])

def bind(ai, axes, hf):
    """Pose our arms like the GLB's, copy weights from our body, un-pose the GLB into our rest pose, skin it to the rig."""
    import mhpose
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    mhpose.set_dirs({b + "." + s: tuple(axes[s]) for s in "LR" for b in ARM_BONES})
    # our posed body, topology unchanged (no mask, no subdivision)
    off = [(m, m.show_viewport) for m in body.modifiers if m.type in ("MASK", "SUBSURF")]
    for m, _ in off: m.show_viewport = False
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
    be = body.evaluated_get(dg); me = be.to_mesh(); Mb = be.matrix_world
    verts = [Mb @ v.co for v in me.vertices]; polys = [tuple(p.vertices) for p in me.polygons]
    be.to_mesh_clear()
    for m, v in off: m.show_viewport = v
    # dense weights of our body; every bone under the head (face, eyes, jaw) counts as the head: the GLB's face is rigid
    names = [g.name for g in body.vertex_groups]; gi = {n: i for i, n in enumerate(names)}
    head_kids = {b.name for b in rig.data.bones["head"].children_recursive}
    col = np.array([gi["head"] if n in head_kids and "head" in gi else gi[n] for n in names])
    W = np.zeros((len(body.data.vertices), len(names)), np.float32)
    for v in body.data.vertices:
        for e in v.groups: W[v.index, col[e.group]] += e.weight
    keep = [i for i, n in enumerate(names) if n in rig.data.bones and W[:, i].any()]
    W = W[:, keep]; names = [names[i] for i in keep]
    # only our torso and head lend weights: a polygon is part of an arm when the arm's bones carry most of its weight
    armness = np.zeros(len(W))
    for s in "LR":
        ub = rig.data.bones["upperarm01." + s]; chain = {ub.name} | {b.name for b in ub.children_recursive}
        armness = np.maximum(armness, W[:, [i for i, nm in enumerate(names) if nm in chain]].sum(1))
    ids = [i for i, p in enumerate(polys) if armness[list(p)].mean() <= 0.5]
    tree = BVHTree.FromPolygons(verts, [polys[i] for i in ids]); V = np.array([tuple(v) for v in verts])
    # where to look up each GLB vertex: itself on the torso, through the face transform on the head (blend up the neck)
    G = _co(ai); n = len(G)
    z0 = (rig.matrix_world @ rig.data.bones["neck01"].head_local).z; z1 = hf["chin"][2]
    a = _smooth((G[:, 2] - z0) / (z1 - z0))[:, None]
    Q = G + a * ((hf["s"] * G @ hf["R"].T + hf["t"]) - G)
    face = np.empty(n, np.int64); hit = np.empty((n, 3))
    for i in range(n):
        h = tree.find_nearest(Vector(Q[i])); face[i] = ids[h[2]]; hit[i] = tuple(h[0])
    Wv = np.zeros((n, len(names)), np.float32)
    order = np.argsort(face, kind="stable"); fs, starts = np.unique(face[order], return_index=True)
    for f, sel in zip(fs, np.split(order, starts[1:])):
        pv = list(polys[f]); dd = np.linalg.norm(hit[sel][:, None, :] - V[pv][None, :, :], axis=2) + 1e-5
        Wv[sel] = ((1 / dd) / (1 / dd).sum(1, keepdims=True)) @ W[pv]
    top = np.argsort(-Wv, axis=1)[:, :4]; tw = np.take_along_axis(Wv, top, 1); tw /= tw.sum(1, keepdims=True)
    # un-pose: v_rest = (sum_i w_i S_i)^-1 v_posed, in the rig's space
    S = _skin_matrices(rig, names); Minv = np.array(rig.matrix_world.inverted())
    P = G @ Minv[:3, :3].T + Minv[:3, 3]; R = np.empty_like(P)
    for k in range(0, n, 100000):
        sl = slice(k, k + 100000)
        M = np.einsum("nk,nkij->nij", tw[sl], S[top[sl]])
        R[sl] = np.einsum("nij,nj->ni", np.linalg.inv(M), np.c_[P[sl], np.ones(len(P[sl]))])[:, :3]
    am = ai.data; am.vertices.foreach_set("co", R.ravel()); am.update()
    ai.parent = rig; ai.matrix_parent_inverse = Matrix.Identity(4); ai.matrix_world = rig.matrix_world.copy()
    for g in list(ai.vertex_groups): ai.vertex_groups.remove(g)
    q = np.round(tw * 32) / 32
    for j, nm in enumerate(names):
        rows, slots = np.nonzero(top == j)
        if not len(rows): continue
        g = ai.vertex_groups.new(name=nm); lv = q[rows, slots]
        for level in np.unique(lv):
            if level > 0: g.add(rows[lv == level].tolist(), float(level), "REPLACE")
    md = ai.modifiers.get("Armature") or ai.modifiers.new("Armature", "ARMATURE"); md.object = rig
    j = names.index("head"); hr = np.zeros(n, np.float32)                # moves with the head bone alone (mhlib ponytail)
    rows, slots = np.nonzero(top == j); hr[rows[q[rows, slots] >= 1.0]] = 1.0
    at = am.attributes.get("headrigid") or am.attributes.new("headrigid", "FLOAT", "POINT"); at.data.foreach_set("value", hr)
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    return {"verts": n, "bones": len(names), "arm_angle_deg": {s: round(math.degrees(math.acos(-axes[s].z)), 1) for s in "LR"}}

def _mask(ob, group, hidden):
    """Hide these vertices of `ob` with a Mask modifier after its armature (no loose edges: see mhlib)."""
    import mhlib
    hid = mhlib._mask_without_loose_edges(ob, hidden)
    g = ob.vertex_groups.get(group) or ob.vertex_groups.new(name=group)
    g.remove(list(range(len(ob.data.vertices)))); g.add(hid, 1.0, "REPLACE")
    mk = next((m for m in ob.modifiers if m.type == "MASK" and m.vertex_group == group), None)
    if mk is None:
        mk = ob.modifiers.new("Hide_" + group, "MASK"); mk.vertex_group = group; mk.invert_vertex_group = True
        arm = next((i for i, m in enumerate(ob.modifiers) if m.type == "ARMATURE"), -1)
        ob.modifiers.move(len(ob.modifiers) - 1, arm + 1)
    return len(hid)

def attach(ai, hf):
    """Seam fades as alpha, mask what the GLB covers, hide our head and bra, tone our skin, tie our ponytail on."""
    import mhlib, mhpose
    from mathutils import kdtree
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]; am = ai.data
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    mat = am.materials[0]; nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.get("AIFade") or nt.nodes.new("ShaderNodeAttribute"); at.name = "AIFade"; at.attribute_name = "aifade"
    nt.links.new(at.outputs["Fac"], bs.inputs["Alpha"]); mat.blend_method = "HASHED"
    bs.inputs["Roughness"].default_value = 0.55
    sk = bpy.data.materials["Skin"]; snt = sk.node_tree; sb = next(n for n in snt.nodes if n.type == "BSDF_PRINCIPLED")
    if snt.nodes.get("AITone") is None and sb.inputs["Base Color"].links:
        src = sb.inputs["Base Color"].links[0].from_socket
        tn = snt.nodes.new("ShaderNodeMix"); tn.name = "AITone"; tn.data_type = "RGBA"; tn.blend_type = "MULTIPLY"
        tn.inputs[0].default_value = 1.0; tn.inputs[7].default_value = (*BODY_TONE, 1)
        snt.links.new(src, tn.inputs[6]); snt.links.new(tn.outputs[2], sb.inputs["Base Color"])
    # what the opaque GLB covers (rest pose: both are in the rig's rest space)
    fade = np.empty(len(am.vertices), np.float32); am.attributes["aifade"].data.foreach_get("value", fade)
    G = _co(ai); opaque = np.nonzero(fade > 0.99)[0]
    kd = kdtree.KDTree(len(opaque))
    for i in opaque: kd.insert(G[i], int(i))
    kd.balance()
    thin = np.nonzero(fade <= 0.99)[0]; kd_thin = kdtree.KDTree(len(thin))
    for i in thin: kd_thin.insert(G[i], int(i))
    kd_thin.balance()
    def covered(ob):           # under the opaque GLB, and not near where it fades (our body shows through the fade)
        P = _co(ob)
        return [i for i in range(len(P)) if kd.find(Vector(P[i]))[2] < COVER_NEAR and kd_thin.find(Vector(P[i]))[2] > COVER_MARGIN]
    B = rig.data.bones; z_sh = (rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)).z
    Pb = _co(body)
    above = np.nonzero(Pb[:, 2] > z_sh + 0.022 + 0.9 * np.maximum(0.0, np.abs(Pb[:, 0]) - 0.032))[0]   # our neck and head
    hidden = set(covered(body)) | set(above.tolist()) | set(mhlib.covered_by(body, ["Leggings"]))
    info = {"body_masked": _mask(body, "covered", sorted(hidden))}
    lg = bpy.data.objects.get("Leggings")
    if lg is not None: info["leggings_masked"] = _mask(lg, "aicovered", covered(lg))
    for n in HEAD_PARTS + BRA_PARTS:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True
    # our ponytail starts on the GLB's hair, where ours started on our head, in the same direction
    if "pony_tie" in rig.keys():
        bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()     # rest space = the rig's space
        to_rig = rig.matrix_world.inverted(); hc = to_rig @ Vector(hf["head_c"])
        d = Vector(hf["R"].T @ np.array(tuple(rig["pony_dir"]))).normalized(); old = Vector(rig["pony_tie"])
        hit = tree.ray_cast(hc + d * 0.3, -d)
        if hit[0] is not None:
            new = hit[0] + d * 0.006; rig["pony_tie"] = tuple(new); info["tie_moved_mm"] = round((new - old).length * 1000, 1)
            tie = bpy.data.objects.get("HairTie")
            if tie is not None:
                for tv in tie.data.vertices: tv.co += new - old
        m = bpy.data.materials.get("PonyHair")
        if m is not None:
            h = next(n for n in m.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
            h.inputs["Melanin"].default_value = HAIR_COLOR["melanin"]; h.inputs["Melanin Redness"].default_value = HAIR_COLOR["redness"]
    ai.hide_render = False; ai.hide_viewport = True      # evaluated for rendering only: posing stays fast
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    info["loose_edges_before_subsurf"] = mhlib.loose_edges_before_subsurf()
    return info

def build():
    """Everything above, on a freshly built character."""
    for n in ("AIHead", ai_face.NAME):                    # an earlier attempt (head only) or an earlier build
        o = bpy.data.objects.get(n)
        if o is not None: bpy.data.objects.remove(o, do_unlink=True)
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    ai = ai_face.import_ai(); info = {"align": ai_face.align_body(ai)}
    hf = _head_frame(ai, rig, body); info["face"] = hf["info"]
    co = _co(ai); axes = _arm_axes(co, rig)
    label, sdist, piece = _segment(ai, rig, co)
    info["trim"] = trim(ai, label, sdist, piece, hf, rig)
    info["bind"] = bind(ai, axes, hf)
    info["attach"] = attach(ai, hf)
    return info
