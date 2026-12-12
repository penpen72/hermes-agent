"""The complete model's arms: MakeHuman's, grafted on at the bra's edges (full_model.build calls prepare() and finish()).

The model was sculpted with its arms hanging against its sides: from the armpit down, arm and torso are one fused
surface, and its four fingers are one fused block. Raised (tree, triangle, downward dog), the armpit stretched into a
web streaked with the texture's creases (the texture was never seen there); the fingers could not be posed at all
(mittens, claws, lumps at the knuckles). Our MakeHuman body's arms are modelled apart from the torso, with separate
fingers, and are rigged for this skeleton, so they replace the model's:

- the cut: the model's skin reachable from its forearm without crossing the bra (its texture's rose: straps, cups,
  side panels, racerback, band): the arm, the hand, the shoulder outside the strap, the shoulder blade outside the
  racerback. Every edge of it is a bra edge. Each side is cut on its own texture. It is masked (vertex group
  `ArmCut`, a Mask modifier on the model and its low copy) except along its border (CUT["ring"] edges either side:
  the bra ends on the texture's curve, its skin beyond it meets ours) and near the border wherever the graft does
  not cover it (the bra's edges stand off our shoulder; cut there, they opened holes into the body). Across the cut
  the model's weights fade from the bra's to its own (BLEND), so what it keeps of the cut moves with the bra.
  (Its skin along the border was transparent where the graft lay behind it at rest: in places the graft was not
  behind it, and in the poses it moved away; through it the model's inside showed as brown patches by the straps.)
- the graft (object HeroArms): our body as posed like the model (the proxy) wherever its nearest model point is in
  the cut or kept near it, or it is our arm. Under the kept model it lies GRAFT["depth"] beneath the skin (no deeper
  than `tuck` along it) and takes the model's weights, fading to MakeHuman's along the graft away from the border;
  elsewhere it is drawn onto the model's arm (the silhouette stays
  the model's), except in the armpit (ARMPIT) away from the border, whose own folds are what opens when the arm is
  raised. The hand is scaled about the wrist to the model's wrist size (SIZE_AT) and its bones move with it. The
  right graft is the left one mirrored: the model is mirror-symmetric, the two hands' ICP fits differed by 10%.
- its material: the model's, on MakeHuman's skin texture toned to the model's arm and hand colours (point colour
  `armtone`: the two tones blended by the hand's weight).
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

NAME = "HeroArms"
CUT = dict(soft=10, level=0.4, armish=0.05, ring=1)
# the bra: the texture's rose per vertex smoothed `soft` passes over the surface, above `level` (scattered rose texels
# in the skin walled the shoulder blade off from the arm; at 0.5 the right strap's join with the racerback let the cut
# over the shoulder into the neck and the hair); the cut runs through vertices with `armish` arm weight, or above the
# band, never the head's or neck's; `ring`: edges of it the model keeps along its border
GRAFT = dict(over=0.025, near=0.04, depth=0.0006, conform=0.02, agree=0.5, smooth=6, snap=0.02, seal=0.03,
             behind=0.01, check=4, under=0.003, hide=0.01, hold=0.015, fade=0.06, tuck=0.015,
             rim=0.012, rim_depth=0.0015, bra_over=0.04)
# m: our body joins the graft where the model is kept within `over` of the cut, and nowhere farther than `near` from
# the model; under the kept model it lies `depth` below its skin; elsewhere it is drawn onto the model where that is
# within `conform` and the normals agree (`agree`, cosine), that pull smoothed `smooth` passes over the graft. Within
# `snap` of the model's kept ring (facing the same way) it always lies under it, with its weights: what the ring's
# transparent skin shows (left to our armpit's shape or arm weights, the ring showed the body's inside); within `seal`
# of it, it is drawn onto the model fully, the armpit and the hand's freedom aside, up to `seal` away (gaps of 6-8 mm
# between the ring and our shoulder and armpit opened slits onto the model's inside); within `rim` of it, onto the cut
# fully, `rim_depth` beneath it (on the cut at `depth`, part-drawn, it scalloped through the ring's skin). Within `check` edges of the model's border, the cut stays the model's where the graft is not at most `under` beneath
# it or `hide` over it (the bra's edges stand off our shoulder: the cut there opened holes into the body). The graft
# takes the model's weights (interpolated on its nearest face) up to `hold` along its surface from where it lies under
# or inside the kept model or within 1 cm of the ring, fading to ours by `fade`: on our weights the graft's border left
# the bra's edges in the poses (downward dog's shoulders slid over the bra). Under or inside the kept model it goes
# farther than `tuck` from its edge (it came through the bra's sides in the poses). Under the bra it reaches `bra_over`
# from the cut (at `over` its edge, notched at our faces, ran along the straps' edges: holes through to the bra's
# inside behind the shoulder, seen as dark flecks beside the straps).
BLEND = 0.03     # m into the cut over which its weights fade from the bra's to its own
SMOOTH = dict(iterations=10, near=(0.01, 0.04), hand=1.5)   # the graft's corrective smooth: full beyond near[1] (m) from
# the kept model, none within near[0]; hand weight times `hand` taken off
SEAM_SKIN = (0.01, 0.05)   # linear G - B: the bra's rose below the first (B over G), skin above the second
SEAM_DEPTH = 0.002         # m: the graft at most this far under a see-through face (deeper, it showed as a pocket)
HOLE = 0.012               # m: the graft within this of a border face the mask takes away (else it stays)
BACK_GLOW, BACK_HOPS = 0.8, 20    # the model's back within BACK_HOPS edges of the cut glows this much (its arms' skin
# or its bra's colour, by its texel: _back)
RIM = dict(x=0.10, y=(-0.05, 0.07), z=(1.14, 1.29), off=0.008, near=0.02)
# m, the model at rest (|x| over x): its kept surface here within `near` of the cut or standing more than `off` off our
# torso, joined to the cut, is its arm's root fused to its side: the bra's rim round it (~2 cm out) and the walls of the
# hole round the arm (wound inward: they showed their dark backs). Raised, the arm drew them out as tongues and spikes of
# bra and skin over the armholes; they go too, our torso under them carrying the bra (PANEL)
PANEL = dict(x=0.085, y=(-0.08, 0.09), z=1.12, paint=1.05, front=(-0.03, 1.265), back=(0.05, 1.215), feather=0.003,
             margin=0.015, hump=0.035, size=2048)
# the bra's side panel on our torso under the arm (the model has none: its arm is fused there), in the graft's texture
# (|x| over x, y within y, above z; painted, and off the arm's weights, down to `paint`: our torso below z there showed
# as notches of skin at the band): below the armhole, a line from the model's bra edge in front of the arm (`front`,
# y z) to the one behind it (`back`), `feather` soft; our arm's own skin stays. Those points, and our torso up to
# `margin` above the line, lose the arm's weights (on ours the panel stretched up the raised arm, as the model's did).
# Painted, the line rises `hump` m between its ends (a half sine): the armpit's skin above the plain line, drawn out
# by the arms overhead, read as a tongue of skin torn into the bra's side (downward dog)
COVER = (0.03, 0.01)   # m: our point is under the model's kept surface when a ray along its normal meets a kept face
# first within COVER[0] outward or COVER[1] inward (by its nearest vertex alone, our torso under the arm, in the model's
# hole round its fused arm, counted as under the bra's rim beside it: it was pulled onto it and cut away as deep)
INNER = dict(limb=(0.3, 0.7), below=0.025)
# our arm's inner side, `below` m under the shoulder joint and on the arm's weights (ramp `limb`): it lay against the
# model's side at rest; on the model's weights it stayed there with the arm raised, a fin of skin from the ribs
ARMPIT = ((-0.035, 0.0, -0.10), (0.05, 0.08, 0.09))   # m, from the shoulder joint (x inward): our armpit keeps its shape
SIZE_AT = (-0.012, -0.004, 0.004)   # m along the forearm from the wrist joint: sections whose sizes set the hand's scale
HAND_PARTS = ("wrist", "finger", "metacarpal")
ARM_PARTS = HAND_PARTS + ("lowerarm", "upperarm", "shoulder01")


def _fm():
    import full_model
    return full_model

def _part(n, s, parts): return n.endswith("." + s) and n.split(".")[0].startswith(parts)
def _image(ob): return next(n.image for n in ob.active_material.node_tree.nodes if n.type == "TEX_IMAGE")
def _mirror_name(n): return n[:-2] + ".R" if n.endswith(".L") else (n[:-2] + ".L" if n.endswith(".R") else n)
def _mx(p): return np.asarray(p, float) * np.array([-1.0, 1.0, 1.0])

def _hero(ob):
    """The model welded at its texture seams (world space): points, triangles, and the map from its vertices."""
    fm = _fm(); me = ob.data; V = fm._co(me, ob.matrix_world); first, inv = fm._weld(V)
    tri = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", tri)
    return V, V[first], inv[tri.reshape(-1, 3)], inv, first

def _edges(tri):
    E = np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1); E = E[E[:, 0] != E[:, 1]]
    n = int(tri.max()) + 1; k = np.unique(E[:, 0] * n + E[:, 1])
    return np.c_[k // n, k % n]

def _csr(n, E):
    a = np.r_[E[:, 0], E[:, 1]]; b = np.r_[E[:, 1], E[:, 0]]; o = np.argsort(a, kind="stable")
    return np.r_[0, np.cumsum(np.bincount(a, minlength=n))], b[o]

def _geo(P, E, seeds):
    """Shortest path lengths over the edges E between points P from the `seeds` mask."""
    import heapq
    ptr, idx = _csr(len(P), E); d = np.full(len(P), np.inf); d[seeds] = 0.0
    h = [(0.0, int(i)) for i in np.nonzero(seeds)[0]]; heapq.heapify(h)
    while h:
        di, i = heapq.heappop(h)
        if di > d[i]: continue
        nb = idx[ptr[i]:ptr[i + 1]]; nd = di + np.linalg.norm(P[nb] - P[i], axis=1)
        for j, x in zip(nb[nd < d[nb]], nd[nd < d[nb]]): d[j] = x; heapq.heappush(h, (float(x), int(j)))
    return d

def _grow(adj, start, allowed, hops=None):
    """Vertices reachable from `start` (mask) through `allowed` ones, within `hops` steps if given."""
    ptr, idx = adj; seen = start.copy(); fr = np.nonzero(start)[0]; k = 0
    while len(fr) and (hops is None or k < hops):
        cnt = ptr[fr + 1] - ptr[fr]; off = np.repeat(ptr[fr] - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
        nb = idx[np.arange(cnt.sum()) + off]; nb = np.unique(nb[allowed[nb] & ~seen[nb]])
        seen[nb] = True; fr = nb; k += 1
    return seen

def _smooth(x, E, passes, fixed=None):
    n = len(x); deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1).astype(float)
    x0 = x.copy()
    for _ in range(passes):
        acc = np.bincount(E[:, 0], x[E[:, 1]], n) + np.bincount(E[:, 1], x[E[:, 0]], n)
        x = 0.5 * x + 0.5 * acc / deg
        if fixed is not None: x[fixed] = x0[fixed]
    return x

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

def _wrist_piece(U, tri, w, fa):
    """The model's wrist region near w: the connected piece the forearm is in (at rest the hand touches the thigh)."""
    near = np.linalg.norm(U - w, axis=1) < 0.12; ax = (U - w) @ fa
    rad = np.linalg.norm((U - w) - ax[:, None] * fa, axis=1)
    T = tri[near[tri].all(1)]; adj = _csr(len(U), _edges(T))
    seed = near & (ax > -0.06) & (ax < -0.02) & (rad < 0.035)
    return _grow(adj, seed, near) & (ax > -0.09) & (ax < 0.03)


def prepare(ob, r, new, X, W, order, tris, log=print):
    """Move the hand bones in `new` (both sides) onto our hand scaled to the model's wrist; returns our body for the
    graft (the hand moved with its bones) and the hands' bone segments for full_model._hand_weights."""
    fm = _fm(); body = bpy.data.objects["Body"]
    _, U, tri, _, _ = _hero(ob)
    w0 = np.array(new["wrist.L"][0]); fa = _forearm(new, "L")
    Th = tri[_wrist_piece(U, tri, w0, fa)[tri].all(1)]
    ours = W[:, [j for j, n in enumerate(order) if _part(n, "L", ARM_PARTS)]].sum(1) > 0.5
    Tx = tris[ours[tris].all(1)]
    sizes = [_section(U, Th, w0 + fa * a, fa)[1] / _section(X, Tx, w0 + fa * a, fa)[1] for a in SIZE_AT]
    k = float(np.mean(sizes))
    dt = _section(U, Th, w0, fa)[0] - (w0 + k * (_section(X, Tx, w0, fa)[0] - w0))
    move = lambda p: w0 + k * (np.asarray(p, float) - w0) + dt
    log("arms: hand scale %.3f" % k, "sections", np.round(sizes, 3).tolist(), "shift mm", np.round(dt * 1000, 1).tolist())
    group = fm._group(r, "wrist.L")
    for b in group:
        h, t, z = new[b]; new[b] = (Vector(move(h)), Vector(move(t)), z)
    for b in group:                                        # the right hand: the left one mirrored
        h, t, z = new[b]; rb = _mirror_name(b); zr = Vector((-z.x, z.y, z.z))
        if zr.dot(new[rb][2]) < 0: zr = -zr
        new[rb] = (Vector(_mx(h)), Vector(_mx(t)), zr)
    for s in ("L", "R"):                                   # the forearm ends at the wrist joint
        h, t, z = new["lowerarm02." + s]; new["lowerarm02." + s] = (h, new["wrist." + s][0].copy(), z)
    hw = W[:, [j for j, n in enumerate(order) if _part(n, "L", HAND_PARTS)]].sum(1)
    limb = W[:, [j for j, n in enumerate(order) if _part(n, "L", HAND_PARTS + ("lowerarm", "upperarm"))]].sum(1)
    P = X + np.clip(hw, 0, 1)[:, None] * (move(X) - X)     # our hand moves with its bones, the forearm blends over
    me = body.data; uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    faces = [np.array(p.vertices) for p in me.polygons]; uvs = [uv[p.loop_start:p.loop_start + p.loop_total] for p in me.polygons]
    hands = {s: [(b, np.array(new[b][0]), np.array(new[b][1])) for b in fm._group(r, "wrist." + s)] for s in ("L", "R")}
    return {"P": P, "faces": faces, "uvs": uvs, "W": W, "order": list(order), "hw": hw, "limb": limb, "image": _image(body),
            "shoulder": np.array(new["upperarm01.L"][0]), "w": np.array(new["wrist.L"][0]), "fa": fa, "hands": hands}


def _cut(U, adj, E, bra_v, Wu, names, band, log):
    """Per side: the model's welded vertices in the cut, the ones it keeps of them (its ring), and the kept ones near
    it (see the module notes)."""
    bra = _smooth(bra_v.astype(float), E, CUT["soft"]) > CUT["level"]
    head = Wu[:, [j for j, n in enumerate(names) if n.startswith(("head", "neck", "ponytail"))]].sum(1)
    out = {}
    for s in ("L", "R"):
        arm = Wu[:, [j for j, n in enumerate(names) if _part(n, s, ARM_PARTS)]].sum(1)
        ok = ~bra & ((arm > CUT["armish"]) | (U[:, 2] > band)) & (head < 0.5)
        fore = Wu[:, names.index("lowerarm01." + s)] > 0.8
        cut = _grow(adj, fore & ok, ok)
        main = _grow(adj, np.arange(len(U)) == np.argmin(U[:, 2]), ~cut)     # bits of the model left inside it
        cut = _grow(adj, cut, ~main)
        ring = _grow(adj, ~cut, cut, CUT["ring"]) & cut
        outer = _grow(adj, cut, bra, CUT["ring"]) & ~cut
        lo, hi = U[cut].min(0) - GRAFT["over"], U[cut].max(0) + GRAFT["over"]
        box = np.nonzero(((U > lo) & (U < hi)).all(1) & ~cut)[0]
        cu = np.nonzero(cut)[0]; kc = KDTree(len(cu))
        for i, v in enumerate(cu): kc.insert(U[v], i)
        kc.balance()
        close = np.zeros(len(U), bool); close[box] = [kc.find(U[v])[2] < GRAFT["over"] for v in box]
        near = _grow(adj, cut, close) & ~cut              # kept, within `over` of the cut and joined to it by such
        lo, hi = U[cut].min(0) - GRAFT["bra_over"], U[cut].max(0) + GRAFT["bra_over"]
        box = np.nonzero(((U > lo) & (U < hi)).all(1) & ~cut & bra)[0]
        close = np.zeros(len(U), bool); close[box] = [kc.find(U[v])[2] < GRAFT["bra_over"] for v in box]
        near |= _grow(adj, near, close) & ~cut            # and the bra's, within `bra_over`
        out[s] = {"cut": cut, "gone": cut & ~ring, "ring": ring | outer, "near": near}
        log("arms: cut", s, int(cut.sum()), "kept ring", int(ring.sum()), "near", int(near.sum()),
            "bbox", np.round(U[cut].min(0), 3).tolist(), np.round(U[cut].max(0), 3).tolist())
    return out


def _rim_box(U, sg):
    return ((sg * U[:, 0] > RIM["x"]) & (U[:, 1] > RIM["y"][0]) & (U[:, 1] < RIM["y"][1]) & (U[:, 2] > RIM["z"][0])
            & (U[:, 2] < RIM["z"][1]))

def _rim(U, adj, cut, g, sg):
    """The model's kept vertices on side sg standing off our torso beside the armpit, joined to the cut (RIM)."""
    P, limb = g["P"], g["limb"]
    F = [[int(v) for v in f] for f in g["faces"] if (limb[f] < 0.5).all() and (P[f, 0] > 0).all()]
    bvh = BVHTree.FromPolygons(P.tolist(), F); x = sg * U[:, 0]; box = ~cut & _rim_box(U, sg)
    ci = np.nonzero(cut & _rim_box(U, sg))[0]; kc = KDTree(len(ci))
    for k, v in enumerate(ci): kc.insert(U[v], k)
    kc.balance()
    off = np.zeros(len(U), bool)
    for i in np.nonzero(box)[0]:
        q = Vector((x[i], U[i, 1], U[i, 2])); co, n, f, d = bvh.find_nearest(q)
        off[i] = (co is not None and (q - co) @ n > RIM["off"]) or (len(ci) > 0 and kc.find(U[i])[2] < RIM["near"])
    return _grow(adj, cut, off) & ~cut

def _z_arm(y, hump=0.0):
    (y0, z0), (y1, z1) = PANEL["front"], PANEL["back"]; t = np.clip((y - y0) / (y1 - y0), 0, 1)
    return z0 + t * t * (3 - 2 * t) * (z1 - z0) + hump * np.sin(np.pi * t)

def _panel(Q, limb, margin=0.0, z=PANEL["paint"], hump=0.0):
    """0..1 per point (the left side's frame): the bra's side panel on our torso (PANEL)."""
    box = (Q[:, 0] > PANEL["x"]) & (Q[:, 1] > PANEL["y"][0]) & (Q[:, 1] < PANEL["y"][1]) & (Q[:, 2] > z)
    return (box * np.clip((_z_arm(Q[:, 1], hump) + margin - Q[:, 2]) / PANEL["feather"] + 0.5, 0, 1)
            * np.clip((0.6 - limb) / 0.2, 0, 1))

def _paint_panel(mat, P, Fs, Us, limb, color):
    """The side panel's mask in the graft's UV space (image `HeroArmsBra`; the right side is the left's mirror, on the
    same texels) and the graft's material mixing the bra's colour (linear) in by it."""
    old = bpy.data.images.get(NAME + "Bra")
    if old is not None: bpy.data.images.remove(old)
    n = PANEL["size"]; img = bpy.data.images.new(NAME + "Bra", n, n, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    m = np.zeros((n, n)); hit = np.zeros((n, n), bool)
    X = np.c_[P, limb]; tris, tuv = [], []
    for f, uv in zip(Fs, Us):
        if (P[f, 0] > 0).all():
            for a in range(1, len(f) - 1): tris.append([f[0], f[a], f[a + 1]]); tuv.append(uv[[0, a, a + 1]])
    tris, tuv = np.array(tris), np.array(tuv)
    near = (P[tris, 0].max(1) > PANEL["x"] - 0.02) & (P[tris, 2].max(1) > PANEL["paint"])
    for f, ix, iy, Q in _fm()._face_texels(np.nonzero(near)[0], X, tris, tuv, n, n):
        m[iy, ix] = np.maximum(m[iy, ix], _panel(Q[:, :3], Q[:, 3], hump=PANEL["hump"])); hit[iy, ix] = True
    for _ in range(4):                                    # past the islands' edges (filtering pulled skin in at seams)
        g_ = np.zeros_like(m); c_ = np.zeros_like(m)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            g_ += np.roll(np.roll(m * hit, dy, 0), dx, 1); c_ += np.roll(np.roll(hit, dy, 0), dx, 1)
        grow = ~hit & (c_ > 0); m[grow] = g_[grow] / c_[grow]; hit |= grow
    px = np.ones((n, n, 4), np.float32); px[..., :3] = m[..., None]
    img.pixels.foreach_set(px.ravel()); img.update(); img.pack()
    nt = mat.node_tree
    if "BraPanel" in nt.nodes: return img
    bsdf = next(n_ for n_ in nt.nodes if n_.type == "BSDF_PRINCIPLED"); src = bsdf.inputs["Base Color"].links[0].from_socket
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
    uvn = next((n_ for n_ in nt.nodes if n_.type == "TEX_IMAGE" and n_ is not tex and n_.inputs["Vector"].links), None)
    if uvn is not None: nt.links.new(uvn.inputs["Vector"].links[0].from_socket, tex.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix"); mix.name = "BraPanel"; mix.data_type = "RGBA"
    a, b = [i for i in mix.inputs if i.type == "RGBA"][:2]
    nt.links.new(tex.outputs["Color"], mix.inputs[0]); nt.links.new(src, a); b.default_value = (*color, 1.0)
    nt.links.new(next(o for o in mix.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])
    return img

def _back(mat, color, bra):
    """The model's material near its cut (`armback`): its back glows in its arms' skin colour, the bra's where its
    texel is the bra's (SEAM_SKIN's ramp; linear colours). The bra's edges stand off our shoulder, and past them the
    model's unlit inside showed black; in its texture's own colours, brown texels as dark triangles beside the straps;
    all in skin, the bra's folds (its side in downward dog) showed pale slits."""
    nt = mat.node_tree
    if "ArmBackMix" in nt.nodes: return
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); src = out.inputs["Surface"].links[0].from_socket
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "armback"
    near = nt.nodes.new("ShaderNodeMath"); near.operation = "GREATER_THAN"; near.inputs[1].default_value = 0.5
    nt.links.new(a.outputs["Fac"], near.inputs[0])
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    on = nt.nodes.new("ShaderNodeMath"); on.operation = "MULTIPLY"
    nt.links.new(geo.outputs["Backfacing"], on.inputs[0]); nt.links.new(near.outputs[0], on.inputs[1])
    glow = nt.nodes.new("ShaderNodeEmission"); glow.inputs["Strength"].default_value = BACK_GLOW
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex.outputs["Color"], sep.inputs[0])
    gb = nt.nodes.new("ShaderNodeMath"); gb.operation = "SUBTRACT"
    nt.links.new(sep.outputs[1], gb.inputs[0]); nt.links.new(sep.outputs[2], gb.inputs[1])
    rp = nt.nodes.new("ShaderNodeMapRange"); rp.clamp = True
    rp.inputs["From Min"].default_value, rp.inputs["From Max"].default_value = SEAM_SKIN
    rp.inputs["To Min"].default_value, rp.inputs["To Max"].default_value = 1.0, 0.0
    nt.links.new(gb.outputs[0], rp.inputs["Value"])
    mc = nt.nodes.new("ShaderNodeMix"); mc.data_type = "RGBA"
    a_, b_ = [i for i in mc.inputs if i.type == "RGBA"][:2]; a_.default_value = (*color, 1.0); b_.default_value = (*bra, 1.0)
    nt.links.new(rp.outputs["Result"], mc.inputs[0]); nt.links.new(next(o for o in mc.outputs if o.type == "RGBA"), glow.inputs["Color"])
    back = nt.nodes.new("ShaderNodeMixShader"); back.name = "ArmBackMix"
    nt.links.new(on.outputs[0], back.inputs[0]); nt.links.new(src, back.inputs[1]); nt.links.new(glow.outputs[0], back.inputs[2])
    nt.links.new(back.outputs[0], out.inputs["Surface"])

def _seam_skin(mat):
    """The model's material on the faces it keeps along the cut over the graft (`seamskin`): its skin there (texels
    green over blue, SEAM_SKIN their linear G - B ramp) is transparent, the bra opaque. Kept, those faces' skin met the
    graft's along their jagged edges (the model's back is ~1 cm triangles): cracks over the shoulder blades."""
    nt = mat.node_tree
    if "SeamSkin" in nt.nodes: return
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"); src = out.inputs["Surface"].links[0].from_socket
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    a = nt.nodes.new("ShaderNodeAttribute"); a.attribute_name = "seamskin"; a.attribute_type = "GEOMETRY"
    sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex.outputs["Color"], sep.inputs[0])
    gb = nt.nodes.new("ShaderNodeMath"); gb.operation = "SUBTRACT"
    nt.links.new(sep.outputs[1], gb.inputs[0]); nt.links.new(sep.outputs[2], gb.inputs[1])
    ramp = nt.nodes.new("ShaderNodeMapRange"); ramp.clamp = True
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = SEAM_SKIN
    nt.links.new(gb.outputs[0], ramp.inputs["Value"])
    fac = nt.nodes.new("ShaderNodeMath"); fac.operation = "MULTIPLY"
    nt.links.new(a.outputs["Fac"], fac.inputs[0]); nt.links.new(ramp.outputs["Result"], fac.inputs[1])
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader"); mix.name = "SeamSkin"
    nt.links.new(fac.outputs[0], mix.inputs[0]); nt.links.new(src, mix.inputs[1]); nt.links.new(clear.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(mat, "blend_method"): mat.blend_method = "CLIP"
    if hasattr(mat, "shadow_method"): mat.shadow_method = "CLIP"

def _arm_material(mat, image):
    """The model's material on MakeHuman's skin texture, multiplied by the point colour `armtone` (linear RGB)."""
    m = mat.copy(); m.name = NAME; nt = m.node_tree
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE"); tex.image = image
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tone = nt.nodes.new("ShaderNodeAttribute"); tone.attribute_name = "armtone"
    mul = nt.nodes.new("ShaderNodeMix"); mul.name = "ArmTone"; mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    a, b = [i for i in mul.inputs if i.type == "RGBA"][:2]
    nt.links.new(tex.outputs["Color"], a); nt.links.new(tone.outputs["Color"], b)
    nt.links.new(next(o for o in mul.outputs if o.type == "RGBA"), bsdf.inputs["Base Color"])
    return m

def _pixels(image):
    w, h = image.size; px = np.empty(w * h * 4, np.float32); image.pixels.foreach_get(px); return px.reshape(h, w, 4)

def _at(px, uv):
    """Texels of px at uv (nearest), as stored (sRGB)."""
    h, w = px.shape[:2]
    return px[np.clip(((uv[:, 1] % 1) * h).astype(int), 0, h - 1), np.clip(((uv[:, 0] % 1) * w).astype(int), 0, w - 1), :3]

def _linear(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def _inside(P, c, r):
    return np.clip(1 - np.linalg.norm((P - c) / r, axis=1), 0, 1)

def _remove(name):
    old = bpy.data.objects.get(name)
    if old is not None:
        me = old.data; bpy.data.objects.remove(old, do_unlink=True)
        if me.users == 0: bpy.data.meshes.remove(me)


def _normals(P, faces, sg):
    Nv = np.zeros_like(P)
    for f in faces:
        for a in range(1, len(f) - 1):
            nrm = np.cross(P[f[a]] - P[f[0]], P[f[a + 1]] - P[f[0]]); Nv[f[[0, a, a + 1]]] += nrm
    return Nv / (np.maximum(np.linalg.norm(Nv, axis=1, keepdims=True), 1e-12) * sg)   # mirrored faces wind the other way

def _graft_side(s, g, U, tri, kd, cut, log):
    """Our body's piece for side s: its vertices (indices into ours, its points, mirrored for R), its faces (indices
    into ours) and which of its points lie under the model's kept surface."""
    P = g["P"] if s == "L" else _mx(g["P"])
    side = g["P"][:, 0] > 0.005
    near_j = np.zeros(len(P), int); near_d = np.full(len(P), 9.0)
    for i in np.nonzero(side)[0]:
        _, j, d = kd.find(P[i]); near_j[i] = j; near_d[i] = d
    rk = np.nonzero(cut["ring"] & ~cut["gone"])[0]; kr = KDTree(len(rk))
    for i, v in enumerate(rk): kr.insert(U[v], i)
    kr.balance()
    dring = np.full(len(P), 9.0)
    for i in np.nonzero(side & (near_d < GRAFT["near"]))[0]: dring[i] = kr.find(P[i])[2]
    region = cut["cut"] | cut["near"]
    Q = P * [1.0 if s == "L" else -1.0, 1.0, 1.0]           # and our torso under the arm, the side panel's (PANEL)
    panel = (_panel(Q, g["limb"], PANEL["margin"], PANEL["z"]) > 0) & (near_d < GRAFT["near"])
    take = side & ((g["limb"] > 0.5) | ((near_d < GRAFT["near"]) & region[near_j]) | (dring < GRAFT["snap"]) | panel)
    fidx = [k for k, f in enumerate(g["faces"]) if take[f].all()]
    vid = np.unique(np.concatenate([g["faces"][k] for k in fidx])); rem = np.full(len(P), -1); rem[vid] = np.arange(len(vid))
    Ef = np.concatenate([np.c_[rem[g["faces"][k]], np.roll(rem[g["faces"][k]], -1)] for k in fidx]); adj = _csr(len(vid), Ef)
    comp = np.full(len(vid), -1); sizes = []
    while (comp < 0).any():                                # the largest connected piece (stray bits of torso go)
        st = np.zeros(len(vid), bool); st[np.argmax(comp < 0)] = True
        m = _grow(adj, st, comp < 0); comp[m] = len(sizes); sizes.append(int(m.sum()))
    keep = np.zeros(len(P), bool); keep[vid[comp == int(np.argmax(sizes))]] = True
    fidx = [k for k in fidx if keep[g["faces"][k]].all()]
    vid = np.unique(np.concatenate([g["faces"][k] for k in fidx]))
    T = tri[region[tri].any(1)]; kept = (~cut["gone"][T]).all(1); bvh = BVHTree.FromPolygons(U.tolist(), T.tolist())
    Nv = _normals(P, [g["faces"][k] for k in fidx], 1.0 if s == "L" else -1.0)
    def covered(i):
        for d, lim in ((Vector(Nv[i]), COVER[0]), (-Vector(Nv[i]), COVER[1])):
            hit = bvh.ray_cast(Vector(P[i]), d, lim)
            if hit[0] is not None and kept[hit[2]]: return True
        return False
    under = np.array([g["limb"][v] < 0.5 and covered(v) for v in vid], bool)
    log("arms: graft", s, "verts", len(vid), "under the kept model", int(under.sum()), "pieces", sizes[:6])
    return vid, fidx, P[vid], under, dring[vid]


def finish(ob, r, g, Wv, names, log=print):
    """Cut the model's arms, build the grafted ones. `Wv`, `names`: the model's weights (per vertex)."""
    for n in (NAME, "HeroHands"): _remove(n)
    fm = _fm(); V, U, tri, inv, first = _hero(ob)
    E = _edges(tri); adj = _csr(len(U), E)
    me = ob.data; lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", lv)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    vuv = np.zeros((len(V), 2)); vuv[lv] = uv; c = _at(_pixels(_image(ob)), vuv)       # per model vertex, sRGB
    bra_c, skin_c = fm._labels(c)
    bra_v = np.bincount(inv, bra_c.astype(float), len(U)) / np.maximum(np.bincount(inv, minlength=len(U)), 1)
    Wu = np.zeros((len(U), Wv.shape[1]), np.float32); Wu[inv] = Wv
    cuts = _cut(U, adj, E, bra_v, Wu, names, float(ob.get("band_top", 1.19)), log)
    rims = np.zeros(len(U), bool)
    for s, sg in (("L", 1.0), ("R", -1.0)):                # the arm's fused root beside the armpit goes too (RIM)
        cs = cuts[s]; rim = _rim(U, adj, cs["cut"], g, sg); rims |= rim
        box = cs["cut"] & _rim_box(U, sg); rims |= box                    # no ring there either: bra meets bra
        cs["cut"] = cs["cut"] | rim; cs["gone"] = cs["gone"] | rim | box; cs["ring"] = cs["ring"] & ~rim & ~box
        log("arms: rim", s, int(rim.sum()))
    gone = cuts["L"]["gone"] | cuts["R"]["gone"]; ring = cuts["L"]["ring"] | cuts["R"]["ring"]
    kd = KDTree(len(U))
    for i, p in enumerate(U): kd.insert(p, i)
    kd.balance()
    sides = {s: _graft_side(s, g, U, tri, kd, cuts[s], log) for s in ("L", "R")}
    # tones: the model's arm and hand skin against ours (the armpits left out)
    pit = lambda P, sg: _inside(P, (g["shoulder"] + np.array(ARMPIT[0])) * [sg, 1, 1], np.array(ARMPIT[1]))
    hand_u = Wu[:, [j for j, n in enumerate(names) if _part(n, "L", HAND_PARTS)]].sum(1) > 0.5
    sel = cuts["L"]["gone"][inv] & skin_c & (pit(V, 1) == 0)
    hero_arm, hero_hand = _linear(c[sel & ~hand_u[inv]]).mean(0), _linear(c[sel & hand_u[inv]]).mean(0)
    vid, fidx = sides["L"][:2]
    fv = np.concatenate([g["faces"][k] for k in fidx]); fuv = np.concatenate([g["uvs"][k] for k in fidx])
    mh = _linear(_at(_pixels(g["image"]), fuv)); ok = pit(g["P"][fv], 1) == 0; hv = g["hw"][fv] > 0.5
    mh_arm, mh_hand = mh[ok & ~hv].mean(0), mh[ok & hv].mean(0)
    t_arm = np.clip(hero_arm / np.maximum(mh_arm, 1e-4), 0.5, 4.0); t_hand = np.clip(hero_hand / np.maximum(mh_hand, 1e-4), 0.5, 4.0)
    log("arms: tone arm", np.round(t_arm, 3).tolist(), "hand", np.round(t_hand, 3).tolist(),
        "model", np.round(hero_arm, 3).tolist(), np.round(hero_hand, 3).tolist())
    amat = _arm_material(ob.active_material, g["image"])
    allnames = list(dict.fromkeys(list(names) + list(g["order"]) + [_mirror_name(n) for n in g["order"]]))
    cix = {n: j for j, n in enumerate(allnames)}
    pieces, Fs, Us, Ts, n0 = [], [], [], [], 0; Ul = U.tolist()
    for s, sg in (("L", 1.0), ("R", -1.0)):
        vid, fidx, P, under, dring = sides[s]; cut = cuts[s]; under = under.copy()
        inner = (np.clip((g["limb"][vid] - INNER["limb"][0]) / (INNER["limb"][1] - INNER["limb"][0]), 0, 1)
                 * (P[:, 2] < g["shoulder"][2] - INNER["below"]))
        rem = np.full(len(g["P"]), -1); rem[vid] = np.arange(len(vid)); F = [rem[g["faces"][k]] for k in fidx]
        Eg = np.unique(np.sort(np.concatenate([np.c_[f, np.roll(f, -1)] for f in F]), 1), axis=0)
        Nv = np.zeros_like(P)                                  # our piece's normals (faces as fans)
        for f in F:
            for a in range(1, len(f) - 1):
                nrm = np.cross(P[f[a]] - P[f[0]], P[f[a + 1]] - P[f[0]]); Nv[f[[0, a, a + 1]]] += nrm
        Nv /= np.maximum(np.linalg.norm(Nv, axis=1, keepdims=True), 1e-12) * sg   # mirrored faces wind the other way
        region = cut["cut"] | cut["near"]; T = tri[region[tri].any(1)]; kept = (~cut["gone"][T]).all(1)
        bvh = BVHTree.FromPolygons(Ul, T.tolist())
        seal = np.clip(1 - dring / GRAFT["seal"], 0, 1)
        tgt = P.copy(); pull = np.zeros(len(P)); free = np.maximum((1 - pit(P, sg)) * (1 - np.clip(g["hw"][vid], 0, 1)), seal)
        for i in range(len(P)):                     # one nearest face: kept (lie under it) or cut away (be drawn onto it)
            co, n, f, d = bvh.find_nearest(Vector(P[i]))
            if co is None: continue
            co, n = np.array(co), np.array(n); agree = n @ Nv[i]
            if kept[f] and (under[i] or (d < GRAFT["snap"] and agree > 0.3 and inner[i] < 0.5)):
                under[i] = True; tgt[i] = co - n * GRAFT["depth"]; pull[i] = 1.0
            elif not kept[f] and ((d < GRAFT["conform"] and agree > GRAFT["agree"]) or (seal[i] > 0 and d < GRAFT["seal"] and agree > 0)):
                rim = dring[i] < GRAFT["rim"]
                tgt[i] = co - n * GRAFT["rim_depth" if rim else "depth"]; pull[i] = 1.0 if rim else free[i]
        pull = _smooth(pull, Eg, GRAFT["smooth"], fixed=under | ((dring < GRAFT["rim"]) & (pull > 0)))
        P = P + pull[:, None] * (tgt - P)
        hw = np.clip(g["hw"][vid], 0, 1)[:, None]; tone = np.ones((len(P), 4), np.float32)
        tone[:, :3] = (1 - hw) * t_arm + hw * t_hand
        pieces.append(dict(s=s, vid=vid, P=P, under=under, dring=dring, Eg=Eg, limb=g["limb"][vid], inner=inner)); Ts.append(tone)
        Fs += [list(f + n0) if s == "L" else list((f + n0)[::-1]) for f in F]
        Us += [g["uvs"][k] if s == "L" else g["uvs"][k][::-1] for k in fidx]; n0 += len(P)
    P = np.concatenate([pc["P"] for pc in pieces]); tone = np.concatenate(Ts)
    # near its border, the cut where the graft does not lie under (or just over) it stays, the model's own skin
    bg = BVHTree.FromPolygons(P.tolist(), [[int(v) for v in f] for f in Fs])
    Nn = np.empty(len(V) * 3); me.vertices.foreach_get("normal", Nn); Nn = Nn.reshape(-1, 3)
    def behind(i, ahead, depth=GRAFT["behind"]):
        n = Vector(Nn[i]); return bg.ray_cast(Vector(V[i]) + n * ahead, -n, depth + ahead)[0] is not None
    cut_all = cuts["L"]["cut"] | cuts["R"]["cut"]
    bare = np.zeros(len(U), bool)
    pits = (pit(U, 1) > 0) | (pit(U, -1) > 0)                 # not in the armpits: kept there, it was stretched
    for u in np.nonzero(_grow(adj, ~cut_all, cut_all, GRAFT["check"]) & gone & ~pits)[0]:
        bare[u] = not behind(first[u], GRAFT["hide"], GRAFT["under"])
    bare &= ~rims; gone &= ~bare
    # and the border faces the mask takes away where the graft does not lie within HOLE of every point (corners, edge
    # midpoints, centre; either side): their vertices stay (our piece ends in notches at its faces, 1-2 cm, and the
    # model's border was cut past them: slits beside the straps onto the bra's inside behind the shoulder)
    for _ in range(4):
        add = np.zeros(len(U), bool)
        for k in np.nonzero(gone[tri].any(1) & (~gone[tri]).any(1))[0]:
            X = U[tri[k]]; n = np.cross(X[1] - X[0], X[2] - X[0]); nn = np.linalg.norm(n)
            if nn < 1e-12: continue
            n = Vector(n / nn)
            for q in np.r_[X, (X + np.roll(X, -1, 0)) / 2, X.mean(0, keepdims=True)]:
                if bg.ray_cast(Vector(q) + n * HOLE, -n, 2 * HOLE)[0] is None: add[tri[k]] = True; break
        add &= gone & ~rims & ~pits
        if not add.any(): break
        gone &= ~add; bare |= add
    # the model's weights across its cut fade from the bra's beside it (the nearest uncut vertex's) to its own over
    # BLEND m: the vertices of the cut it keeps (ring, bare skin) move with the bra (on its own weights, its arm fused to
    # its sides, they swung out with the arms as fins under the armpits), and the graft along the border, on this field,
    # moves with them
    lo, hi = U[cut_all].min(0) - 0.05, U[cut_all].max(0) + 0.05
    src = np.nonzero(~cut_all & ((U > lo) & (U < hi)).all(1))[0]; ks = KDTree(len(src))
    for i, v in enumerate(src): ks.insert(U[v], i)
    ks.balance()
    cv = np.nonzero(cut_all)[0]; nb = [ks.find(U[v]) for v in cv]
    t = np.clip(np.array([x[2] for x in nb]) / BLEND, 0, 1)[:, None]; t = t * t * (3 - 2 * t)
    Wu[cv] = (1 - t) * Wu[src[[x[1] for x in nb]]] + t * Wu[cv]; Wv[:] = Wu[inv]
    fm._write_groups(ob, Wv, names)
    # the graft's weights: the model's (interpolated on its nearest face) under the kept model and inside it (our torso
    # there, left to our weights, swung out through the bra with the arms) and up to `hold` from them or the ring,
    # fading to ours by `fade`
    Tb = tri[((U[tri].min(1) > lo) & (U[tri].max(1) < hi)).all(1)]; Tk = Tb[(~gone)[Tb].all(1)]
    bk = BVHTree.FromPolygons(Ul, Tk.tolist()); ba = BVHTree.FromPolygons(Ul, Tb.tolist()); kb = (~gone)[Tb].all(1)
    Ws, deep = [], []
    def field(T, f, co):
        a, b_, c_ = U[T[f]]; v0, v1, v2 = b_ - a, c_ - a, np.array(co) - a
        d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = max(d00 * d11 - d01 * d01, 1e-18)
        y = (d11 * d20 - d01 * d21) / den; z = (d00 * d21 - d01 * d20) / den
        return np.clip([1 - y - z, y, z], 0, 1) @ Wu[T[f]]
    for pc in pieces:
        P_, vid, under = pc["P"], pc["vid"], pc["under"]
        inside = np.zeros(len(P_), bool)
        for i in np.nonzero(g["limb"][vid] < 0.5)[0]:    # behind the model's nearest face, a kept one
            co, n, f, d = ba.find_nearest(Vector(P_[i]))
            inside[i] = co is not None and kb[f] and (Vector(P_[i]) - co) @ n < -GRAFT["depth"] * 0.5
        hid = under | inside
        Wo = np.zeros((len(P_), len(allnames)), np.float32)
        for j, n in enumerate(g["order"]):
            Wo[:, cix[n if pc["s"] == "L" else _mirror_name(n)]] += g["W"][vid, j]
        geo = _geo(P_, pc["Eg"], hid | (pc["dring"] < 0.01))
        b = np.clip((GRAFT["fade"] - geo) / (GRAFT["fade"] - GRAFT["hold"]), 0, 1); b = b * b * (3 - 2 * b) * (1 - pc["inner"])
        Wh = np.zeros_like(Wo)
        for i in np.nonzero(b > 0)[0]:
            T, bv = (Tk, bk) if hid[i] else (Tb, ba)
            co, n, f, d = bv.find_nearest(Vector(P_[i])); Wh[i, :len(names)] = field(T, f, co)
        Wo = b[:, None] * Wh + (1 - b[:, None]) * Wo; Ws.append(Wo / np.maximum(Wo.sum(1, keepdims=True), 1e-9))
        deep.append(hid & (_geo(P_, pc["Eg"], ~hid) > GRAFT["tuck"]) & (pc["dring"] > GRAFT["rim"]))   # under the ring it stays
        log("arms: graft", pc["s"], "under", int(under.sum()), "inside", int((inside & ~under).sum()),
            "on the model's weights", int((b > 0.99).sum()), "deep", int(deep[-1].sum()))
    Wg = np.concatenate(Ws); deep = np.concatenate(deep)
    # what lies deeper under the kept model than `tuck` goes: it showed through the bra's sides in the poses
    fk = [k for k, f in enumerate(Fs) if not deep[f].all()]; used = np.zeros(len(P), bool)
    for k in fk: used[Fs[k]] = True
    rem = np.cumsum(used) - 1; Fs = [list(rem[Fs[k]]) for k in fk]; Us = [Us[k] for k in fk]
    limb = np.concatenate([pc["limb"] for pc in pieces])
    P, Wg, tone, limb = P[used], Wg[used], tone[used], limb[used]
    # the bra's side panel on our torso under the arm, in the bra's colour there, and on the torso's weights (PANEL)
    sel = bra_c & (np.abs(V[:, 0]) > RIM["x"]) & (np.abs(V[:, 1]) < 0.05) & (V[:, 2] > RIM["z"][0]) & (V[:, 2] < _z_arm(V[:, 1]) - 0.02)
    bra_col = _linear(np.median(c[sel], 0)) if sel.sum() > 20 else _linear(np.median(c[bra_c], 0))
    pv = _panel(P * np.c_[np.sign(P[:, 0]), np.ones(len(P)), np.ones(len(P))], limb, PANEL["margin"])
    for s, sg in (("L", 1.0), ("R", -1.0)):
        cols = [j for j, n in enumerate(allnames) if _part(n, s, HAND_PARTS + ("lowerarm", "upperarm"))]
        k = (sg * P[:, 0] > 0) & (pv > 0); Wg[np.ix_(k, cols)] *= (1 - pv[k])[:, None]
    Wg /= np.maximum(Wg.sum(1, keepdims=True), 1e-9)
    log("arms: side panel colour", np.round(bra_col, 3).tolist(), "from", int(sel.sum()), "torso-only points", int((pv > 0.99).sum()))
    # the faces it keeps along the cut with the graft within SEAM_DEPTH of them throughout (corners, edge midpoints,
    # centre; either side: the model's winding is not consistent): their skin is see-through (SeamSkin), the seam the
    # bra's edge
    bg = BVHTree.FromPolygons(P.tolist(), [[int(v) for v in f] for f in Fs])
    kc = cut_all & ~gone; seam_f = (~gone[tri]).all(1) & kc[tri].any(1)
    for k in np.nonzero(seam_f)[0]:
        X = U[tri[k]]; n = np.cross(X[1] - X[0], X[2] - X[0]); n = Vector(n / max(np.linalg.norm(n), 1e-12))
        for q in np.r_[X, (X + np.roll(X, -1, 0)) / 2, X.mean(0, keepdims=True)]:
            if bg.ray_cast(Vector(q) + n * SEAM_DEPTH, -n, 2 * SEAM_DEPTH)[0] is None: seam_f[k] = False; break
    grp = ob.vertex_groups.new(name="ArmCut"); grp.add(np.nonzero(gone[inv])[0].tolist(), 1.0, "REPLACE")
    m = ob.modifiers.new("ArmCut", "MASK"); m.vertex_group = "ArmCut"; m.invert_vertex_group = True   # (the group first)
    near_cut = _grow(adj, cut_all, ~cut_all, BACK_HOPS)[inv].astype(np.float32)
    me.attributes.new("armback", "FLOAT", "POINT").data.foreach_set("value", near_cut)
    _back(ob.active_material, hero_arm, bra_col)
    me.attributes.new("seamskin", "FLOAT", "FACE").data.foreach_set("value", seam_f.astype(np.float32))
    _seam_skin(ob.active_material)
    log("arms: kept for want of the graft %d" % int(bare[inv].sum()))
    mesh = bpy.data.meshes.new(NAME); mesh.from_pydata(P.tolist(), [], Fs); mesh.update()
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(Us).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool)); mesh.materials.append(amat)
    mesh.color_attributes.new("armtone", "FLOAT_COLOR", "POINT").data.foreach_set("color", tone.ravel())
    oa = bpy.data.objects.new(NAME, mesh); bpy.context.scene.collection.objects.link(oa)
    oa.parent = r; oa.matrix_parent_inverse = r.matrix_world.inverted()
    fm._write_groups(oa, Wg, allnames)
    _paint_panel(amat, P, Fs, Us, limb, bra_col)
    oa.modifiers.new("Armature", "ARMATURE").object = r
    # linear blend skinning pinched the raised shoulders into lumps (downward dog): a corrective smooth, off the hands
    # and fading in from the kept model (smoothed there too, the graft drew back from the seam and opened holes)
    hand = Wg[:, [j for j, n in enumerate(allnames) if n.split(".")[0].startswith(HAND_PARTS)]].sum(1)
    kv = np.nonzero(~gone)[0]; kk = KDTree(len(kv))
    for i, v in enumerate(kv): kk.insert(U[v], i)
    kk.balance()
    d = np.array([kk.find(p)[2] for p in P]); (d0, d1) = SMOOTH["near"]
    ws = np.clip(1 - hand * SMOOTH["hand"], 0, 1) * np.clip((d - d0) / (d1 - d0), 0, 1)
    grp = oa.vertex_groups.new(name="CSmooth")
    for i in np.nonzero(ws > 0)[0]: grp.add([int(i)], float(ws[i]), "REPLACE")
    cs = oa.modifiers.new("CSmooth", "CORRECTIVE_SMOOTH"); cs.rest_source = "ORCO"; cs.factor = 1.0
    cs.iterations = SMOOTH["iterations"]; cs.use_pin_boundary = True; cs.vertex_group = "CSmooth"
    cs.smooth_type = "LENGTH_WEIGHTED"
    sub = oa.modifiers.new("Sub", "SUBSURF"); sub.levels = 0; sub.render_levels = 2
    log("arms: graft verts %d, model verts cut %d, ring %d" % (len(P), int(gone[inv].sum()), int(ring[inv].sum())))
    return oa

def mask(low):
    """The low copy without the model's arms (it has their group from the model); call before its Armature."""
    if "ArmCut" not in low.vertex_groups: return
    m = low.modifiers.new("ArmCut", "MASK"); m.vertex_group = "ArmCut"; m.invert_vertex_group = True
