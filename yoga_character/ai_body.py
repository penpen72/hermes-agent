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
ARM_CUT = 0.01       # the GLB's torso within this distance (along its surface) of its arms is removed with the arms
ARM_FADE = 0.02      # then the GLB fades in over this distance, over our own armpit
ARM_PULL = (0.12, 0.28)   # share of arm bones in a GLB vertex's weights: its skin is opaque below, gone above (our
                          # shoulder shows). Its shoulder caps carried 0.35-0.5 and stood out like epaulettes once
                          # un-posed. Its bra stays: with it faded, our bare side showed through around the armholes
SEAM_LIFT = 0.0008   # where the GLB fades, it lies this far above our surface
FADE_BLUR = 80       # smoothing steps for the fade along the surface (~1 cm): the arm pull is patchy, and so was its edge
WEIGHT_BLUR = 80     # and for the GLB's bone weights before un-posing
TOP_BONES = 8        # the GLB's vertices keep this many bones, their weights in steps of 1 / WEIGHT_STEPS (with 4 bones in
WEIGHT_STEPS = 1024  # steps of 1/32 the posed straps came out in terraces: where the arm turns, 3 % moves skin by 2 mm)
WAIST_FADE = 0.02    # the GLB's bottom edge (the leggings' waistband) fades into our leggings over this height
WAIST_OUT = 0.03     # our leggings come out by up to this much to meet the GLB's waistband ...
WAIST_RINGS = 6      # ... tapering off over this many rings of edges below it
COVER_NEAR = 0.02    # our body and leggings are masked where the opaque GLB is this close along their normals,
COVER_RINGS = 2      # and so are their neighbours this many edges around
CONFORM_REACH = 0.04 # under the opaque GLB, our surface within this distance is pressed in ...
CONFORM_DEPTH = 0.004    # ... to this far below it
HEAD_PARTS = ("Eyes", "Eyelashes", "Lashes", "BrowHairs", "Teeth", "Tongue", "MouthInner", "Hair", "ScalpHair", "Bangs",
              "SideWisps", "Flyaways", "Bun", "BunStrands")      # our ponytail and its tie stay: they hang with the pose
BRA_PARTS = ("Bra", "BraBand", "StrapL", "StrapR")      # ours: hidden (shown as an underlay it was larger than the GLB's
                                                         # and stuck out through it)
PONYTAIL_OFF = 0.115     # (our head's size) GLB hair behind its head, further than this from the head's centre: its ponytail
HAIR_LUMA = 0.30         # GLB texture darker than this is hair
HAIR_COLOR = dict(melanin=0.80, redness=0.55)   # our ponytail re-coloured to the GLB's darker brown
CLOSE_R = 0.12           # (our head's size) openings in the GLB this close to its head's centre, behind it, are closed
BODY_TONE = (1.21, 1.27, 1.35)   # our skin multiplied to meet the GLB's paler, pinker skin (median skin albedo:
                                 # GLB sRGB 240/196/173, our body 216/174/150)
HERE = os.path.dirname(os.path.abspath(__file__))
SEGMENT = os.path.join(HERE, "ai_segment.py")
TEXTURE = os.path.join(HERE, "ai_texture.py")

def _smooth(x):
    x = np.clip(x, 0.0, 1.0); return x * x * (3 - 2 * x)

def _set_attr(me, name, values):
    """A float point attribute. Looked up afresh: adding an attribute reallocates the others (a reference taken before
    then points at freed memory, and writing through it crashed Blender)."""
    if me.attributes.get(name) is None: me.attributes.new(name, "FLOAT", "POINT")
    me.attributes[name].data.foreach_set("value", np.asarray(values, np.float32))

def _get_attr(me, name):
    out = np.empty(len(me.vertices), np.float32); me.attributes[name].data.foreach_get("value", out); return out

def _surface_blur(me, co, values, iters):
    """Diffuse per-vertex values (or each column of them) along the surface (vertices at one position welded: glTF
    splits them at texture seams)."""
    _, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); m = inv.max() + 1
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); e = inv[ed.reshape(-1, 2)]
    e = e[e[:, 0] != e[:, 1]]; a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    deg = np.maximum(np.bincount(a, minlength=m), 1); cnt = np.maximum(np.bincount(inv, minlength=m), 1)
    def one(x):
        v = np.bincount(inv, weights=x, minlength=m) / cnt
        for _ in range(iters): v = 0.5 * v + 0.5 * np.bincount(a, weights=v[b], minlength=m) / deg
        return v[inv]
    if values.ndim == 1: return one(values)
    return np.stack([one(values[:, j]) for j in range(values.shape[1])], 1).astype(values.dtype)

def _co(ob):
    """World-space vertex positions of a mesh object, (n, 3)."""
    me = ob.data; co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world); return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]

def _vertex_rgb(me):
    """Texture colour (sRGB) at every vertex (the glTF importer's image)."""
    tex = next(n.image for n in me.materials[0].node_tree.nodes if n.type == "TEX_IMAGE" and n.image)
    W, H = tex.size; px = np.empty(W * H * 4, np.float32); tex.pixels.foreach_get(px); px = px.reshape(H, W, 4)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    out = np.ones((len(me.vertices), 3))
    out[vi] = px[np.clip((uv[:, 1] * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1), :3]
    return out

def _is_bra(rgb):
    """The sports bra's dusty pink: red well above green, and blue above green (skin has blue below green). Its texels
    have luminance 0.50-0.60; the few darker pink ones are the armpit's shadow, painted where the arms hung."""
    return (rgb[:, 2] > rgb[:, 1]) & (rgb[:, 0] > 1.3 * rgb[:, 1]) & (rgb @ np.array([0.30, 0.59, 0.11]) > 0.42)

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

def _clean_texture(ai, node):
    """The GLB's base colour without the hair-brown slivers along its islands' edges on the body (ai_texture.py, cached
    in ai_ref/ with the key of the triangles kept and of the script)."""
    me = ai.data
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
    vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    B = bpy.data.objects["Rig"].data.bones; z_sh = max(B["upperarm01." + s].head_local.z for s in "LR")
    z = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", z)      # rest, the rig's space
    low = z[2::3][vi].reshape(-1, 3).max(1) < z_sh + 0.02                             # triangles (the GLB has no others)
    key = hashlib.sha1(uv.tobytes() + low.tobytes() + open(TEXTURE, "rb").read()).hexdigest()[:16]
    src, out = os.path.join(ai_face.REF, "texture.png"), os.path.join(ai_face.REF, "texture_clean.png")
    if not os.path.exists(src):
        c = node.image.copy(); c.filepath_raw = src; c.file_format = "PNG"; c.save(); bpy.data.images.remove(c)
    if not os.path.exists(out) or open(out + ".key").read() != key:
        tri = os.path.join(ai_face.REF, "uv.npz"); np.savez(tri, uv=uv.reshape(-1, 3, 2), tri=vi.reshape(-1, 3), low=low)
        subprocess.run(["uv", "run", "-q", "--with", "numpy>=1.26,<3", "--with", "scipy>=1.11,<2", "--with", "pillow>=10,<12",
                        "python", "-I", TEXTURE, tri, src, out], check=True)
        os.remove(tri); open(out + ".key", "w").write(key)
    im = bpy.data.images.load(out, check_existing=False); im.colorspace_settings.name = node.image.colorspace_settings.name
    node.image = im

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
    co = _co(ai); rgb = _vertex_rgb(am); luma = rgb @ np.array([0.30, 0.59, 0.11]); hc = hf["head_c"]; s = hf["s"]
    B = rig.data.bones; z_sh = (rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)).z
    hair = (luma < HAIR_LUMA) & (co[:, 2] > z_sh)            # its ponytail ends 5 cm above the shoulders
    tail = hair & (co[:, 1] > hc[1] - 0.01) & (np.linalg.norm(co - hc, axis=1) > PONYTAIL_OFF / s)
    strands = hair & (co[:, 2] < hf["chin"][2] - 0.005) & (co[:, 1] < hc[1]) & (np.abs(co[:, 0] - hc[0]) > 0.035 / s)
    # strands come in pieces of their own: a piece mostly in the ponytail goes whole (its lighter strands too)
    npc = piece.max() + 1; cnt = np.bincount(piece, minlength=npc)
    whole = np.bincount(piece, weights=tail.astype(float), minlength=npc) > 0.5 * cnt
    tail |= whole[piece]
    # the bra stays whole: near the armpit the arm's surface region reached onto its back panel, and our bare back
    # showed through the hole (only skin is replaced by ours)
    bra = _surface_blur(am, co, _is_bra(rgb), 4)
    arms = ((label > 0) | (np.isfinite(sdist) & (sdist > -ARM_CUT))) & (bra < 0.5)
    f_arm = np.maximum(np.where(np.isfinite(sdist), _smooth((-sdist - ARM_CUT) / ARM_FADE), 1.0), _smooth(2 * bra - 0.5))
    f_waist = _smooth((co[:, 2] - co[~arms, 2].min()) / WAIST_FADE)
    _set_attr(am, "aifade", f_arm * f_waist)
    _set_attr(am, "isbra", bra)
    _delete(am, arms | tail | strands)
    closed = _close_head(am, hc, CLOSE_R / s)
    for p in am.polygons: p.use_smooth = True
    return {"arms": int(arms.sum()), "ponytail": int(tail.sum()), "strands": int((strands & ~tail).sum()), "closed": closed,
            "left": len(am.vertices)}

def _close_head(am, hc, reach):
    """Cutting the ponytail opened the GLB's head where the ponytail grew out of it: at the nape (10 x 8 cm) and up the
    back of the head. Through them the head's inside showed, black under the hair. Each opening near the head (within
    `reach` of its centre, behind it) gets a dome from its rim to the rim's mean distance from the centre, in a colour
    of the GLB's own hair. Its rim is where the GLB has a boundary edge that no other edge lies on (glTF splits the
    mesh along texture seams, and those come in pairs)."""
    from collections import Counter, defaultdict
    rgb = _vertex_rgb(am); hc = np.array(hc)
    bm = bmesh.new(); bm.from_mesh(am); uvl = bm.loops.layers.uv.active
    key = lambda v: tuple(np.round(np.array(v.co) / 1e-6).astype(np.int64))
    bnd = [(key(e.verts[0]), key(e.verts[1]), e) for e in bm.edges if e.is_boundary]
    cnt = Counter(frozenset(k[:2]) for k in bnd); adj = defaultdict(set); rim = {}
    for a, b, e in bnd:
        if cnt[frozenset((a, b))] == 1: adj[a].add(b); adj[b].add(a); rim[a] = e.verts[0]; rim[b] = e.verts[1]
    near = [v for v in bm.verts if np.linalg.norm(np.array(v.co) - hc) < reach and v.link_loops]
    hair = [v for v in near if rgb[v.index] @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA]
    med = np.median([rgb[v.index] for v in hair], 0); hairs = set(hair)
    f = min((f for v in hair for f in v.link_faces if all(w in hairs for w in f.verts)),         # inside a hair triangle:
            key=lambda f: sum(np.linalg.norm(rgb[w.index] - med) for w in f.verts))            # a texel at an island's
    uv = tuple(sum((lp[uvl].uv for lp in f.loops), Vector((0, 0))) / 3)                  # edge may be another's colour
    fade, bra = bm.verts.layers.float.get("aifade"), bm.verts.layers.float.get("isbra")
    seen, closed = set(), 0
    for start in list(adj):
        if start in seen: continue
        comp, st = [], [start]
        while st:
            k = st.pop()
            if k not in seen: seen.add(k); comp.append(k); st.extend(adj[k])
        P = np.array([tuple(rim[k].co) for k in comp]); c = P.mean(0)
        if len(comp) < 30 or np.linalg.norm(c - hc) > reach or c[1] < hc[1]: continue
        ax = np.linalg.svd(P - c)[2]; order = np.argsort(np.arctan2((P - c) @ ax[1], (P - c) @ ax[0]))
        D = P[order] - hc; r = np.linalg.norm(D, axis=1); dirs = D / r[:, None]
        dc = dirs.mean(0); dc /= np.linalg.norm(dc); rm = r.mean()
        rings = [[rim[comp[i]] for i in order]]
        for t in (1 / 3, 2 / 3):
            d = (1 - t) * dirs + t * dc; d /= np.linalg.norm(d, axis=1, keepdims=True)
            rings.append([bm.verts.new(tuple(hc + di * ri)) for di, ri in zip(d, (1 - t) * r + t * rm)])
        centre = bm.verts.new(tuple(hc + dc * rm)); m = len(order); new = []
        for k in range(2):
            for i in range(m):
                a, b, c2, d = rings[k][i], rings[k][(i + 1) % m], rings[k + 1][(i + 1) % m], rings[k + 1][i]
                new += [bm.faces.new((a, b, c2)), bm.faces.new((a, c2, d))]        # triangles, like the rest of the GLB
        new += [bm.faces.new((rings[2][i], rings[2][(i + 1) % m], centre)) for i in range(m)]
        for f in new:
            f.normal_update()
            if f.normal.dot(f.calc_center_median() - Vector(hc)) < 0: f.normal_flip()
            for lp in f.loops: lp[uvl].uv = uv
        for v in rings[1] + rings[2] + [centre]: v[fade] = 1.0; v[bra] = 0.0
        closed += 1
    bm.to_mesh(am); bm.free()
    return closed

def _delete(me, mask):
    bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(mask)[0]], context="VERTS"); bm.to_mesh(me); bm.free()

def _skin_matrices(rig, names):
    return np.array([np.array(rig.pose.bones[n].matrix @ rig.data.bones[n].matrix_local.inverted()) for n in names])

def _unpose(P, top, tw, S):
    """v_rest = (sum_i w_i S_i)^-1 v_posed, all in the rig's space."""
    R = np.empty_like(P)
    for k in range(0, len(P), 100000):
        sl = slice(k, k + 100000)
        M = np.einsum("nk,nkij->nij", tw[sl], S[top[sl]])
        R[sl] = np.einsum("nij,nj->ni", np.linalg.inv(M), np.c_[P[sl], np.ones(len(P[sl]))])[:, :3]
    return R

def _topk(W):
    """The TOP_BONES heaviest bones of each row and their weights, normalized."""
    top = np.argsort(-W, axis=1)[:, :TOP_BONES]; tw = np.take_along_axis(W, top, 1); return top, tw / tw.sum(1, keepdims=True)

def _dense_weights(ob, names, rig):
    """(vertices, len(names)) weights of `ob`; every bone under the head (face, eyes, jaw) counts as the head: the GLB's
    face is rigid."""
    col = {nm: j for j, nm in enumerate(names)}; head_kids = {b.name for b in rig.data.bones["head"].children_recursive}
    W = np.zeros((len(ob.data.vertices), len(names)), np.float32); gname = {g.index: g.name for g in ob.vertex_groups}
    for v in ob.data.vertices:
        for e in v.groups:
            nm = gname[e.group]; nm = "head" if nm in head_kids else nm
            if nm in col: W[v.index, col[nm]] += e.weight
    return W

def _rest_surface(ob, names, rig):
    """`ob` in our rest pose, in the rig's space: points, polygons, weights, BVH."""
    from mathutils.bvhtree import BVHTree
    to_rig = np.array(rig.matrix_world.inverted()); P = _co(ob) @ to_rig[:3, :3].T + to_rig[:3, 3]
    polys = [tuple(p.vertices) for p in ob.data.polygons]
    return P, polys, _dense_weights(ob, names, rig), BVHTree.FromPolygons([Vector(p) for p in P], polys)

def _lookup(surf, X):
    """The surface's weights at its points nearest to X (inverse distance over the polygon's corners), and how far."""
    P, polys, W, tree = surf
    face = np.empty(len(X), np.int64); hit = np.empty((len(X), 3))
    for i, x in enumerate(X):
        h = tree.find_nearest(Vector(x)); face[i] = h[2]; hit[i] = tuple(h[0])
    out = np.zeros((len(X), W.shape[1]), np.float32)
    order = np.argsort(face, kind="stable"); fs, starts = np.unique(face[order], return_index=True)
    for f, sel in zip(fs, np.split(order, starts[1:])):
        pv = list(polys[f]); dd = np.linalg.norm(hit[sel][:, None, :] - P[pv][None, :, :], axis=2) + 1e-5
        out[sel] = ((1 / dd) / (1 / dd).sum(1, keepdims=True)) @ W[pv]
    return out, np.linalg.norm(X - hit, axis=1)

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
    names = [g.name for g in body.vertex_groups if g.name in rig.data.bones]
    W = _dense_weights(body, names, rig); keep = W.any(0)
    W = W[:, keep]; names = [nm for nm, k in zip(names, keep) if k]
    # only our torso and head lend weights: a polygon is part of an arm when the arm's bones carry most of its weight
    armness = np.zeros(len(W))
    for s in "LR":
        ub = rig.data.bones["upperarm01." + s]; chain = {ub.name} | {b.name for b in ub.children_recursive}
        armness = np.maximum(armness, W[:, [i for i, nm in enumerate(names) if nm in chain]].sum(1))
    ids = [i for i, p in enumerate(polys) if armness[list(p)].mean() <= 0.5]
    torso = [polys[i] for i in ids]; V = np.array([tuple(v) for v in verts])
    # where to look up each GLB vertex: itself on the torso, through the face transform on the head (blend up the neck)
    G = _co(ai); n = len(G)
    z0 = (rig.matrix_world @ rig.data.bones["neck01"].head_local).z; z1 = hf["chin"][2]
    a = _smooth((G[:, 2] - z0) / (z1 - z0))[:, None]
    Q = G + a * ((hf["s"] * G @ hf["R"].T + hf["t"]) - G)
    Wv, gap = _lookup((V, torso, W, BVHTree.FromPolygons(verts, torso)), Q)
    arm_cols = [i for i, nm in enumerate(names) if any(nm == b or nm in {c.name for c in rig.data.bones[b].children_recursive}
                                                        for b in ("upperarm01.L", "upperarm01.R"))]
    pull = Wv[:, arm_cols].sum(1) / np.maximum(Wv.sum(1), 1e-6)
    _set_attr(ai.data, "armness", pull)
    _set_attr(ai.data, "gap", gap)                                                  # how far off our torso
    f_pull = _smooth((ARM_PULL[1] - pull) / (ARM_PULL[1] - ARM_PULL[0]))
    f_pull = _smooth((_surface_blur(ai.data, G, f_pull, FADE_BLUR) - 0.1) / 0.8)    # re-sharpened: the blur's faint
                                                                                  # tails left our body unmasked
    bra = _get_attr(ai.data, "isbra")                                               # the bra stays: only skin fades
    fade = _get_attr(ai.data, "aifade") * np.maximum(f_pull, _smooth(2 * bra - 0.5))
    _set_attr(ai.data, "aifade", fade)
    S = _skin_matrices(rig, names); Minv = np.array(rig.matrix_world.inverted()); P = G @ Minv[:3, :3].T + Minv[:3, 3]
    # smoothed along the GLB: by the shoulders, next to the arm polygons left out above, neighbouring GLB vertices fell
    # on different polygons, and their jumpy weights crumpled the un-posed straps and trapezius
    live = np.nonzero(Wv.max(0) > 0.01)[0]; Wv[:, live] = _surface_blur(ai.data, G, Wv[:, live], WEIGHT_BLUR)
    top, tw = _topk(Wv); R = _unpose(P, top, tw, S)
    am = ai.data
    lg = bpy.data.objects.get("Leggings")
    if lg is not None:          # the GLB's waistband stood up to 2 cm off our leggings: bring ours out to it first
        from mathutils.bvhtree import BVHTree
        vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi); tri = vi.reshape(-1, 3)
        tree = BVHTree.FromPolygons([Vector(r) for r in R], tri.tolist())
        _conform(lg, tree, fade[tri].min(1), rig.matrix_world.inverted(), np.zeros(len(lg.data.vertices), bool),
                 out=WAIST_OUT, rings=WAIST_RINGS)
    top, tw = _onto_ours(R, fade, top, tw, names, rig, body)
    am.vertices.foreach_set("co", R.ravel()); am.update()
    ai.parent = rig; ai.matrix_parent_inverse = Matrix.Identity(4); ai.matrix_world = rig.matrix_world.copy()
    for g in list(ai.vertex_groups): ai.vertex_groups.remove(g)
    q = np.round(tw * WEIGHT_STEPS) / WEIGHT_STEPS
    for j, nm in enumerate(names):
        rows, slots = np.nonzero(top == j)
        if not len(rows): continue
        g = ai.vertex_groups.new(name=nm); lv = q[rows, slots]
        for level in np.unique(lv):
            if level > 0: g.add(rows[lv == level].tolist(), float(level), "REPLACE")
    md = ai.modifiers.get("Armature") or ai.modifiers.new("Armature", "ARMATURE"); md.object = rig
    _delete(am, fade < 0.002)                                                   # faded out completely: gone
    keep = fade >= 0.002; top, q = top[keep], q[keep]; n_kept = int(keep.sum())
    j = names.index("head"); hr = np.zeros(n_kept, np.float32)           # moves with the head bone alone (mhlib ponytail)
    rows, slots = np.nonzero(top == j); hr[rows[q[rows, slots] >= 1.0]] = 1.0
    _set_attr(am, "headrigid", hr)
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    return {"verts": n_kept, "faded_out": n - n_kept, "bones": len(names), "arm_angle_deg": {s: round(math.degrees(math.acos(-axes[s].z)), 1) for s in "LR"}}

def _onto_ours(R, fade, top, tw, names, rig, body):
    """Where the GLB fades out, lay it onto our surface (rest pose) and give it our surface's weights, both in step with
    the fade: across the seam the two then move as one in every pose. Without it, the GLB's edge near the armpit stood
    off the shoulder in flaps, and its waistband (thicker than our leggings) showed a dark lip. The waistband goes onto
    our leggings, everything else onto our body. Changes R (rest positions, rig space) in place."""
    band = np.nonzero(fade < 0.999)[0]
    if not len(band): return top, tw
    lg = bpy.data.objects.get("Leggings"); z_waist = R[:, 2].min() + WAIST_FADE + 0.01
    targets = [(_rest_surface(body, names, rig), band[R[band, 2] >= z_waist] if lg is not None else band)]
    if lg is not None: targets.append((_rest_surface(lg, names, rig), band[R[band, 2] < z_waist]))
    dense = np.zeros((len(R), len(names)), np.float32)
    for (P, polys, W, tree), idx in targets:
        if not len(idx): continue
        for i in idx:
            co, nrm, f, _ = tree.find_nearest(Vector(R[i])); pv = list(polys[f])
            dd = np.linalg.norm(P[pv] - np.array(tuple(co)), axis=1) + 1e-5; k = (1 / dd) / (1 / dd).sum()
            w = float(_smooth(2.0 * (1.0 - fade[i])))          # wholly on ours where it is half faded
            R[i] = R[i] + w * (np.array(tuple(co + nrm * SEAM_LIFT)) - R[i])
            own = np.zeros(len(names), np.float32); own[top[i]] = tw[i]
            dense[i] = (1 - w) * own + w * (k @ W[pv])
    top = top.copy(); tw = tw.copy(); top[band], tw[band] = _topk(dense[band])
    return top, tw

def _conform(ob, tree, face_fade, to_rig, skip, out=0.0, rings=2):
    """Wherever the GLB shows over `ob` (rest pose), press `ob` in to CONFORM_DEPTH under the GLB's surface. Above it,
    our skin cut the GLB along a hard line (and next to our mask's hole its subsurface scattering paled it); below
    it, the GLB's fade blends into it. With `out`, `ob` also comes out by up to that much to meet a GLB standing off
    it. An outward Solidify counts into the depth (the leggings' 2.5 mm shell z-fought the GLB's waistband). The
    change tapers off over `rings` rings of edges outside; shape keys move along."""
    M = to_rig @ ob.matrix_world; R3 = M.to_3x3(); back = M.inverted().to_3x3(); me = ob.data; nv = len(me.vertices)
    amt = np.zeros(nv); nrm = np.zeros((nv, 3)); has = np.zeros(nv, bool)
    depth = CONFORM_DEPTH + sum(m.thickness * (1 + m.offset) / 2 for m in ob.modifiers if m.type == "SOLIDIFY")
    for v in me.vertices:
        if skip[v.index]: continue
        p = M @ v.co; n = (R3 @ v.normal).normalized(); nrm[v.index] = tuple(back @ n)
        h = tree.ray_cast(p + n * CONFORM_REACH, -n, 2 * CONFORM_REACH)       # the GLB's outer surface over p
        if h[0] is None or h[1].dot(n) <= 0: continue
        amt[v.index] = max(-out, (p - h[0]).dot(n) + depth) * float(_smooth((face_fade[h[2]] - 0.02) / 0.1))
        has[v.index] = True
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); a, b = ed[0::2], ed[1::2]
    deg = np.maximum(np.bincount(np.r_[a, b], minlength=nv), 1); need = amt.copy()
    for _ in range(rings):
        nb = np.bincount(a, weights=amt[b], minlength=nv) + np.bincount(b, weights=amt[a], minlength=nv)
        amt = np.where(has, need, 0.5 * amt + 0.5 * nb / deg)
    amt[skip] = 0.0
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9); d = -nrm * amt[:, None]
    keys = me.shape_keys.key_blocks if me.shape_keys else []
    for blk in [me.vertices] + [k.data for k in keys]:
        co = np.empty(nv * 3); blk.foreach_get("co", co); blk.foreach_set("co", (co.reshape(-1, 3) + d).ravel())
    me.update()
    return int((np.abs(amt) > 1e-4).sum())

def _mask(ob, group, hidden):
    """Hide these vertices of `ob` with a Mask modifier after its armature (no loose edges: see mhlib)."""
    import mhlib
    hid = mhlib._mask_without_loose_edges(ob, hidden)
    g = ob.vertex_groups.get(group) or ob.vertex_groups.new(name=group)
    g.remove(list(range(len(ob.data.vertices)))); g.add(hid, 1.0, "REPLACE")
    mk = next((m for m in ob.modifiers if m.type == "MASK" and m.vertex_group == group), None)
    if mk is None:
        mk = ob.modifiers.new("Hide_" + group, "MASK"); mk.vertex_group = group; mk.invert_vertex_group = True
        sub = next((i for i, m in enumerate(ob.modifiers) if m.type == "SUBSURF"), None)   # after the corrective smooth
        if sub is not None: ob.modifiers.move(len(ob.modifiers) - 1, sub)                    # (it needs every vertex)
    return len(hid)

def attach(ai, hf):
    """Seam fades as alpha, mask what the GLB covers, hide our head and bra, tone our skin, tie our ponytail on."""
    import mhlib, mhpose
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]; am = ai.data
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    mat = am.materials[0]; nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.get("AIFade") or nt.nodes.new("ShaderNodeAttribute"); at.name = "AIFade"; at.attribute_name = "aifade"
    nt.links.new(at.outputs["Fac"], bs.inputs["Alpha"]); mat.blend_method = "HASHED"
    bs.inputs["Roughness"].default_value = 0.55
    _clean_texture(ai, bs.inputs["Base Color"].links[0].from_node)
    sk = bpy.data.materials["Skin"]; snt = sk.node_tree; sb = next(n for n in snt.nodes if n.type == "BSDF_PRINCIPLED")
    if snt.nodes.get("AITone") is None and sb.inputs["Base Color"].links:
        src = sb.inputs["Base Color"].links[0].from_socket
        tn = snt.nodes.new("ShaderNodeMix"); tn.name = "AITone"; tn.data_type = "RGBA"; tn.blend_type = "MULTIPLY"
        tn.inputs[0].default_value = 1.0; tn.inputs[7].default_value = (*BODY_TONE, 1)
        snt.links.new(src, tn.inputs[6]); snt.links.new(tn.outputs[2], sb.inputs["Base Color"])
    # what the opaque GLB covers (rest pose: both in the rig's rest space): along each of our vertices' normals, the
    # GLB's surface within COVER_NEAR is opaque. (Testing for nearby opaque GLB vertices instead hid our shoulder next
    # to the GLB's bra strap, where the GLB's own skin had faded out and been deleted: a hole showing its inside.)
    fade = _get_attr(am, "aifade")
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
    ls = np.empty(len(am.polygons), np.int64); am.polygons.foreach_get("loop_start", ls)
    face_fade = np.minimum.reduceat(fade[vi], ls)
    bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()
    to_rig = rig.matrix_world.inverted()
    def covered(ob):           # shrunk by COVER_RINGS: our faces are ~1 cm, and masking one at the GLB's edge cut a
        M = to_rig @ ob.matrix_world; R3 = M.to_3x3()                  # jagged hole that showed the GLB's inside
        hid = np.zeros(len(ob.data.vertices), bool)
        for v in ob.data.vertices:
            n = (R3 @ v.normal).normalized(); h = tree.ray_cast(M @ v.co - n * COVER_NEAR, n, 2 * COVER_NEAR)
            hid[v.index] = h[0] is not None and face_fade[h[2]] > 0.99
        ed = np.empty(len(ob.data.edges) * 2, np.int64); ob.data.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2)
        for _ in range(COVER_RINGS):
            bad = np.zeros(len(hid), bool); np.logical_or.at(bad, ed[:, 0], ~hid[ed[:, 1]]); np.logical_or.at(bad, ed[:, 1], ~hid[ed[:, 0]])
            hid &= ~bad
        return np.nonzero(hid)[0].tolist()
    B = rig.data.bones; z_sh = (rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)).z
    Pb = _co(body)
    above = Pb[:, 2] > z_sh + 0.022 + 0.9 * np.maximum(0.0, np.abs(Pb[:, 0]) - 0.032)                  # our neck and head
    lg = bpy.data.objects.get("Leggings")
    info = {"conformed": {"Body": _conform(body, tree, face_fade, to_rig, above)}}
    if lg is not None: info["conformed"]["Leggings"] = _conform(lg, tree, face_fade, to_rig, np.zeros(len(lg.data.vertices), bool))
    hidden = set(covered(body)) | set(np.nonzero(above)[0].tolist()) | set(mhlib.covered_by(body, ["Leggings"]))
    info["body_masked"] = _mask(body, "covered", sorted(hidden))
    if lg is not None: info["leggings_masked"] = _mask(lg, "aicovered", covered(lg))
    for n in HEAD_PARTS + BRA_PARTS:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True
    # our ponytail starts on the GLB's hair, where ours started on our head, in the same direction
    if "pony_tie" in rig.keys():
        hc = to_rig @ Vector(hf["head_c"])                                             # rest space = the rig's space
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
    bpy.data.orphans_purge(do_recursive=True)            # earlier imports' 1.2M-vertex meshes and textures
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    ai = ai_face.import_ai(); info = {"align": ai_face.align_body(ai)}
    hf = _head_frame(ai, rig, body); info["face"] = hf["info"]
    co = _co(ai); axes = _arm_axes(co, rig)
    label, sdist, piece = _segment(ai, rig, co)
    info["trim"] = trim(ai, label, sdist, piece, hf, rig)
    info["bind"] = bind(ai, axes, hf)
    info["attach"] = attach(ai, hf)
    return info
