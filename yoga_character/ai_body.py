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
     the chin. Below its bra goes too (in bind): our midriff and leggings show there. Un-posed, the GLB's waistband
     stood up to 2 cm off our leggings and our body poked through it in downward-facing dog; and its skin just above
     the waistband, tucked under it, came out darker than ours.
  3. bind: our arms are posed like the GLB's were (~10 deg from the body), bone weights are copied from the torso and
     head of our posed body to every GLB vertex (nearest surface point; the head through the face transform, so the
     GLB's slightly larger head takes our head's weights), then the GLB is "un-posed" with the inverse of that
     skinning: it sits in our rest pose and follows the skeleton like our own body. Its bra's armholes are smoothed,
     and its skin that the bra cuts off from its head (beside the straps, under the arms, below the band) goes: ours
     takes over there, the seams under the bra's edges.
  4. attach: the fades become the GLB's alpha, our body and leggings are masked where the opaque GLB covers them, our
     head, hair and bra are hidden, our skin is toned to the GLB's, and our ponytail is tied onto the GLB's hair. The
     shelf where the GLB's hair cap ends over the nape is flattened onto the neck, ribbons of hair floating over the
     top of its head settle onto it, the nape under its hairline takes the neck's colour, its inside (seen through
     slits) glows in its hair's colour, and our skin in the bra's armholes is painted as the bra.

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
REST_PASSES = 2      # then weights from our rest body at the un-posed GLB, and un-posed again, this many times
REST_BLUR = 80       # smoothing steps for those weights too: the GLB stands 5-13 mm off us by the armpits and under the
                     # bust, and the nearest point of our surface jumped across the hollow (a fold line when posed)
TOP_BONES = 8        # the GLB's vertices keep this many bones, their weights in steps of 1 / WEIGHT_STEPS (with 4 bones in
WEIGHT_STEPS = 1024  # steps of 1/32 the posed straps came out in terraces: where the arm turns, 3 % moves skin by 2 mm)
MIDRIFF_GAP = 0.0    # the GLB's skin ends this far under the bottom of its bra's band ...
MIDRIFF_FADE = 0.005 # ... fading in over this height (over 1-2 cm, the half-faded skin read as a frill)
COVER_NEAR = 0.02    # our body and leggings are masked where the opaque GLB is this close along their normals,
COVER_RINGS = 2      # and so are their neighbours this many edges around
ARMHOLE_OPEN = 0.025 # the bra's armholes, cut where the GLB's arms were fused on, are opened (morphologically):
ARMHOLE_EDGE = 0.003 # teeth of the cut narrower than twice this go, and the edge fades over this width
ARMHOLE_LAY = 0.035  # and the bra comes down onto our skin towards them over this distance (it stood 5-13 mm off it:
                     # laid on only where it faded, within 1 cm, it stepped down and folded there when the arms rose)
PANEL_DROP = 0.02    # under the armholes our skin is painted as the bra up to this far under the armpit's crease ...
PANEL_EDGE = 0.003   # ... the paint's edge this soft
PANEL_TINT = (0.92, 1.12, 1.18)   # the panel's colour against the light our armpit's skin bounces on it while the arms
                    # hang over it (redder than the GLB's bra beside it: an inner layer, the review said) ...
PANEL_ARMS = (30.0, 90.0)   # ... in full with the upper arms this close to the torso (degrees), not at all from this
                    # far: raised (downward-facing dog), the panel lies open to the sky, and tinted it went mauve
NAPE_TOP = 0.003     # under the GLB's hairline at the back of the neck from this far down, texels darker than the neck
NAPE_DARK = (0.95, 0.65)    # take its colour: from none at this share of its luminance to all at this one (the
                            # cut ponytail's shadow was a grey band there, and its texture carried dark specks)
TOP_STRANDS = dict(elev=(45.0, 55.0), gap=(0.001, 0.002, 0.005, 0.007), own=0.001, lift=0.0005)
# ribbons of the GLB's hair over the top of its head (above `elev` degrees round the head's centre, fading in) with
# the surface 1-7 mm under them (fading in to 2 mm, out from 5) settle `lift` over it (m)
TIE_FLAPS = dict(reach=0.10, behind=0.02, gap=(0.004, 0.008), lift=0.0008, keep=0.25, depth=0.8)
# the GLB's own ponytail left a stub and a ribbon 7 cm long hanging beside our tie, up to 2 cm off the head (a dark strip
# in every side view): within `reach` of the tie and `behind` the head's centre, hair with a gap of air under it (towards
# the centre, rays up to `depth` of the way) folds down onto the surface under the gap, fading in over `gap` (m); it lies
# `lift` over it plus `keep` of its own thickness (its two sides stay in order)
LOOSE_MAX = 1000          # welded pieces of the GLB smaller than this float free of it (fragments by the neck and back)
NAPE_SHELF = dict(step=0.001, gap=0.00015, rise=0.015, below=0.004, normals=0.004, facing=0.5, dz=0.0005, dth=2.5)
# the GLB's hair cap ends over the back of the neck in a level shelf: where the neck's outline steps out by more than
# `step` going up, the cap is pulled in to `gap` over the neck's line (extrapolated from `below` under the shelf),
# the pull fading out over `rise` above it; normals within `normals` of it turn to the line's, and its faces there
# facing out less than `facing` (cosine) go; rays every dz (m) and dth (deg) round the neck
NAPE_DOME = (0.001, 0.004, 5)    # ... and only up to this far under the dome's lower rim, fading out over this
                                 # height (m), per this many degrees round the neck
NAPE_HAIR = dict(strands=14000, points=20, step=0.004, lift=(0.0008, 0.004), radius=0.00006, width=0.045,
                 nape=3.0, wander=0.0015, seed=7)    # hair over the back of the head into the tie: lift = height
                     # above the surface at the root and at the tie; roots are 1 + nape times as dense under the
                     # occiput; wander = sideways amplitude
BRA_LIFT = 0.0015    # the GLB's bra stands this far off our skin
STRAP_LIFT = 0.0025  # ... and its straps over the shoulders this much further
LIFT_BLUR = 30      # smoothing steps along the surface for that lift (~4 mm): a ramp, not a step along the bra's edge
LIP_SEAM = dict(depth=0.0075, mid=0.003, split=0.62, rise=1.5, fade=(0.92, 1.08))   # the lips' meeting line: drawn on their
# front (within `depth` of the frontmost lip at each x), at the middle (within `mid`) `split` of the way up from the lower lip's edge
# to the upper's (the lower lip is the fuller), rising to the corners as |x|^rise, faded out from fade[0] to fade[1]
# of the way to them
LIPS = (0.09, 0.057, 0.003)   # the lips lie this far under our eyes (m), their box grown by this (_mouth)
BRA_RIM_UNDER = 0.13  # the bra's edges are redrawn (ai_texture.bra_rim) on triangles this far under our eyes
LIP_EVEN = dict(grid=0.0002, sigma=0.0008, fade=0.003, behind=0.012, passes=3000)   # the lips' surface laid on its
# front: a depth map (this grid) blurred by sigma, over the _mouth box fading out `fade` past it (vertices more than
# `behind` under the front stay); untangled across in at most `passes`
BRA_SMOOTH = (10, 0.5, -0.53)   # Taubin passes over the GLB's bra (lambda, mu: smoothing without shrinking)
STRAY_OFF = 0.0065   # half-faded GLB vertices further than this off our pressed skin are faded out
STRAY_EDGE = 0.003  # ... and the straps' edges over the shoulders (bracut) further than this are pressed down to it
BRA_TEXEL = (-0.02, 0.01)   # texel blue minus green (linear): skin below, the bra's pink above (bra edge zone alpha)
BRA_RING = 2         # rings of the GLB's skin kept along the bra's edge, cut out by their texels' colour (_lateral_skin)
EDGE_DEPTH = 0.0015  # our skin under the bra edge's cut-out triangles: this far under them (it shows through them)
HEM_BAND = 0.03     # ... but not under the bra band's lowest this much (its hem: the mesh's own edge)
BACK_GLOW = 0.6      # the GLB's back faces (its inside, seen through slits) glow in its hair's colour this bright
CONFORM_REACH = 0.04 # under the opaque GLB, our surface within this distance is pressed in ...
CONFORM_DEPTH = 0.004    # ... to this far below it
HEAD_PARTS = ("Eyes", "Eyelashes", "Lashes", "BrowHairs", "Teeth", "Tongue", "MouthInner", "Hair", "ScalpHair", "Bangs",
              "SideWisps", "Flyaways", "Bun", "BunStrands")      # our ponytail and its tie stay: they hang with the pose
BRA_PARTS = ("Bra", "BraBand", "StrapL", "StrapR")      # ours: hidden (shown as an underlay it was larger than the GLB's
                                                         # and stuck out through it)
PONYTAIL_OFF = 0.115     # (our head's size) GLB hair behind its head, further than this from the head's centre: its ponytail
HAIR_LUMA = 0.30         # GLB texture darker than this is hair
BANG_LAYER = (0.0015, 0.03, 0.015, 0.04, 0.07)   # the bangs: GLB surface 1.5-30 mm behind a vertex towards the head's
                         # centre, above the eyes by 1.5 cm, 4 cm in front of the centre, within 7 cm of the middle
BANG_SIDES = (0.055, 0.09, -0.005)   # and by the temples, 5.5-9 cm out (past the eyes' corners), from 5 mm under them
BANG_LIGHT = (0.08, 0.20)    # texel luminance (linear) from which their undersides are darkened, to which fully
HAIR_SHINE = dict(luma=(0.06, 0.15), roughness=0.72, specular=0.1, tint=(0.80, 0.55, 0.40), saturation=0.72, value=0.78)
# the GLB's hair: duller than its skin, its highlight tinted warm brown (the top of the head lit by the sky read as a
# grey shell), its colour less saturated and darker (copper and glossy, it read as another hair than the ponytail)
HAIR_COLOR = dict(melanin=0.84, redness=0.50)   # our ponytail re-coloured to the GLB's brown (HAIR_SHINE)
CLOSE_R = 0.12           # (our head's size) openings in the GLB this close to its head's centre, behind it, are closed
DOME_RELAX = 60         # smoothing steps for the domes
HOLE_REACH, HOLE_SIZE = 1.5, 0.025     # and holes under HOLE_SIZE across within HOLE_REACH times that are filled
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
    splits them at texture seams). Loose vertices keep theirs (with no neighbours, a vertex's weights fell to 0)."""
    _, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); m = inv.max() + 1
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); e = inv[ed.reshape(-1, 2)]
    e = e[e[:, 0] != e[:, 1]]; a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    deg = np.bincount(a, minlength=m); cnt = np.maximum(np.bincount(inv, minlength=m), 1); alone = deg == 0
    keep = np.where(alone, 1.0, 0.5); deg = np.maximum(deg, 1)
    def one(x):
        v = np.bincount(inv, weights=x, minlength=m) / cnt
        for _ in range(iters): v = keep * v + 0.5 * np.bincount(a, weights=v[b], minlength=m) / deg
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

def _mouth(me, ez):
    """The GLB's lips (rest, the rig's space; ez: our eyes' height): lip-red texels LIPS[0]-LIPS[1] under the eyes
    (the nostrils, as red, are higher), as a box grown by LIPS[2]. Returns (low, high) corners."""
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    p = co[_lip_texels(me, co, ez)]; return np.percentile(p, 0.5, 0) - LIPS[2], np.percentile(p, 99.5, 0) + LIPS[2]

def _lip_texels(me, co, ez):
    rgb = _vertex_rgb(me); lo_z, hi_z, grow = LIPS
    lip = (rgb[:, 0] - rgb[:, 1] > 0.3) & (rgb[:, 0] > 0.6) & (co[:, 2] > ez - lo_z) & (co[:, 2] < ez - hi_z) & (np.abs(co[:, 0]) < 0.04)
    return lip & (co[:, 1] < np.percentile(co[lip, 1], 50) + 0.02)                  # the face's front, not inside the mouth

def _lip_seam(me, ez, vi):
    """The line where the GLB's closed lips meet, as a curve z(x) through the mouth's corners and, at the middle,
    LIP_SEAM["split"] of the way up the lips' colour (the lips are one sculpted blob: their profile has no groove
    there). Rest pose, the rig's space. Per triangle corner: the signed height over the line and the line's weight
    (1 across the lips, none past their corners or off their front: within LIP_SEAM["depth"] of the frontmost lip at
    that x; within a fixed depth, the line stopped halfway to the corners, where the lips turn back, and read as a
    straight drawn stroke). Returns (seam, weight), each (triangles, 3)."""
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    lip = _lip_texels(me, co, ez); p = co[lip]
    xc = np.percentile(np.abs(p[:, 0]), 99); zc = np.median(p[np.abs(p[:, 0]) > 0.92 * xc, 2])
    xb = np.round(p[:, 0] / 0.001).astype(int); lo = xb.min(); ym = np.full(xb.max() - lo + 1, np.inf)
    np.minimum.at(ym, xb - lo, p[:, 1]); ok = np.isfinite(ym); xs = (np.arange(len(ym)) + lo) * 0.001
    front = np.interp(co[:, 0], xs[ok], ym[ok]) + LIP_SEAM["depth"]
    zb, zt = np.percentile(p[np.abs(p[:, 0]) < LIP_SEAM["mid"], 2], [2, 98]); z0 = zb + LIP_SEAM["split"] * (zt - zb)
    d = co[:, 2] - (z0 + (zc - z0) * np.abs(co[:, 0] / xc) ** LIP_SEAM["rise"])
    w = (1 - _smooth((np.abs(co[:, 0]) / xc - LIP_SEAM["fade"][0]) / (LIP_SEAM["fade"][1] - LIP_SEAM["fade"][0]))) * (co[:, 1] < front)
    w *= np.abs(d) < 0.003
    return d[vi].reshape(-1, 3), w[vi].reshape(-1, 3), (round(z0 - ez, 4), round(zc - ez, 4), round(xc, 4))

def _blur2(a, valid, sigma):
    """Gaussian blur (sigma in cells) of a 2D map over its valid cells (normalised: the others do not count)."""
    r = int(3 * sigma) + 1; k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    def conv(x):
        x = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, x)
        return np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, x)
    w = conv(valid.astype(float)); return conv(np.where(valid, a, 0.0)) / np.maximum(w, 1e-9), w > 1e-3

def _even_lips(am, ez):
    """The GLB's lips fold at their edges: the lower lip's rim turns under itself, and the line where the lips meet
    zigzags. From the front, the folds read as a torn, doubled lower lip, and their backward-facing middles as dark
    specks. Rest pose, the rig's space, looking along +y. Inside the _mouth box the surface is untangled across
    (x, z: each vertex moves towards its neighbours' mean, the box's rim held, until no triangle faces backwards) and
    laid on its own front, a depth map blurred by LIP_EVEN["sigma"] (out to LIP_EVEN["fade"] past the box, the depth
    alone, fading); its normals become the map's. The texture follows by position (point attribute 'lip0': where each
    vertex was; ai_texture.lips_front). Returns the vertices moved and the untangling's passes."""
    from mathutils.bvhtree import BVHTree
    P = LIP_EVEN; g = P["grid"]
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3); co0 = co.copy()
    lo, hi = _mouth(am, ez)
    out = np.linalg.norm(np.maximum(np.maximum(lo - co, co - hi), 0)[:, [0, 2]], axis=1)
    w = (1 - _smooth(out / P["fade"])) * (co[:, 1] > lo[1] - 0.01) * (co[:, 1] < hi[1] + 0.01)
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi); T = vi.reshape(-1, 3)
    pad = P["fade"] + 4 * P["sigma"]; a, b = lo - pad, hi + pad
    near = np.all((co[T] > a - 0.01) & (co[T] < b + 0.01), 2).all(1); used, Tn = np.unique(T[near], return_inverse=True)
    bvh = BVHTree.FromPolygons([tuple(v) for v in co[used]], Tn.reshape(-1, 3).tolist())
    xs, zs = np.arange(a[0], b[0], g), np.arange(a[2], b[2], g); depth = np.full((len(zs), len(xs)), np.nan)
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            hit = bvh.ray_cast((x, a[1] - 0.05, z), (0, 1, 0), 0.2)[0]
            if hit is not None: depth[i, j] = hit.y
    f, ok = _blur2(depth, np.isfinite(depth), P["sigma"] / g); fz, fx = np.gradient(f, g)
    def at(m, x, z):                                          # bilinear
        u = np.clip((x - a[0]) / g, 0, len(xs) - 1.001); v = np.clip((z - a[2]) / g, 0, len(zs) - 1.001)
        j, i = u.astype(int), v.astype(int); du, dv = u - j, v - i
        return m[i, j] * (1 - du) * (1 - dv) + m[i, j + 1] * du * (1 - dv) + m[i + 1, j] * (1 - du) * dv + m[i + 1, j + 1] * du * dv
    on = np.nonzero(w > 0)[0]; front = at(f, co[on, 0], co[on, 2])
    w[on] *= (at(ok.astype(float), co[on, 0], co[on, 2]) > 0.99) * (np.abs(co[on, 1] - front) < P["behind"])
    # untangle, welded (glTF splits vertices along texture seams)
    _, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); m = inv.max() + 1
    X = np.zeros((m, 3)); X[inv] = co; free = np.zeros(m, bool); free[inv] = (out == 0) & (w > 0.999)
    Tw = inv[T]; tri = free[Tw].any(1); Tf = Tw[tri]
    E = np.unique(np.sort(np.r_[Tf[:, [0, 1]], Tf[:, [1, 2]], Tf[:, [2, 0]]], 1), axis=0)
    ea, eb = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]; deg = np.maximum(np.bincount(ea, minlength=m), 1)
    flipped = lambda: int((np.cross(X[Tf[:, 1]] - X[Tf[:, 0]], X[Tf[:, 2]] - X[Tf[:, 0]])[:, 1] > 0).sum())
    passes = 0
    while flipped() and passes < P["passes"]:
        for _ in range(10):
            for k in (0, 2):
                mean = np.bincount(ea, weights=X[eb, k], minlength=m) / deg
                X[free, k] += 0.5 * (mean[free] - X[free, k])
        passes += 10
    co[:, [0, 2]] = X[inv][:, [0, 2]]
    on = np.nonzero(w > 0)[0]; x, z = co[on, 0], co[on, 2]
    n = np.stack([at(fx, x, z), -np.ones(len(on)), at(fz, x, z)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    co[on, 1] += w[on] * (at(f, x, z) - co[on, 1])
    am.calc_normals_split(); ln = np.empty(len(am.loops) * 3); am.loops.foreach_get("normal", ln); ln = ln.reshape(-1, 3)
    vn = np.zeros((len(co), 3)); vn[on] = n; lw = w[vi][:, None]
    ln = ln * (1 - lw) + vn[vi] * lw; ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-12)
    am.vertices.foreach_set("co", co.ravel()); am.normals_split_custom_set(ln)
    if am.attributes.get("lip0") is None: am.attributes.new("lip0", "FLOAT_VECTOR", "POINT")
    am.attributes["lip0"].data.foreach_set("vector", co0.astype(np.float32).ravel()); am.update()
    return {"moved": len(on), "passes": passes, "still_flipped": flipped()}

def _clean_texture(ai, node, ez):
    """The GLB's base colour without the hair-brown slivers along its islands' edges on the body and the lips
    (ai_texture.py, cached in ai_ref/ with the key of the triangles kept and of the script)."""
    me = ai.data
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
    vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    B = bpy.data.objects["Rig"].data.bones; z_sh = max(B["upperarm01." + s].head_local.z for s in "LR")
    z = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", z)      # rest, the rig's space
    low = z[2::3][vi].reshape(-1, 3).max(1) < z_sh + 0.02                             # triangles (the GLB has no others)
    low |= _get_attr(me, "isbra")[vi].reshape(-1, 3).mean(1) > 0.5          # and the bra's, over the shoulders too (a dark
                                                                             # sliver on the strap's inner edge)
    lo, hi = _mouth(me, ez); P = z.reshape(-1, 3)[vi]
    mouth = np.all((P > lo) & (P < hi), 1).reshape(-1, 3).all(1)
    xyz = P.reshape(-1, 3, 3).astype(np.float32); xyz0 = xyz.copy()
    if me.attributes.get("lip0") is not None:                    # where _even_lips found the vertices
        l0 = np.empty(len(me.vertices) * 3, np.float32); me.attributes["lip0"].data.foreach_get("vector", l0)
        xyz0 = l0.reshape(-1, 3)[vi].reshape(-1, 3, 3); g = LIP_EVEN["fade"] + 0.001      # (later steps move others: the bra's)
        near = np.all((xyz0 > lo - g) & (xyz0 < hi + g), 2).all(1)
        mouth |= near & (np.abs(xyz0 - xyz)[..., [0, 2]].max((1, 2)) > 1e-7)
    seam, seamw, line = _lip_seam(me, ez, vi); seamw = np.where(mouth[:, None], seamw, 0.0)
    torso = P[:, 2].reshape(-1, 3).max(1) < ez - BRA_RIM_UNDER                    # the bra's edges (ai_texture.bra_rim)
    key = hashlib.sha1(uv.tobytes() + low.tobytes() + mouth.tobytes() + seam.astype(np.float32).tobytes() + seamw.astype(np.float32).tobytes() + xyz[mouth].tobytes()
                       + xyz0[mouth].tobytes() + torso.tobytes()
                       + open(TEXTURE, "rb").read()).hexdigest()[:16]
    src, out = os.path.join(ai_face.REF, "texture.png"), os.path.join(ai_face.REF, "texture_clean.png")
    if not os.path.exists(src):
        c = node.image.copy(); c.filepath_raw = src; c.file_format = "PNG"; c.save(); bpy.data.images.remove(c)
    if not os.path.exists(out) or open(out + ".key").read() != key:
        tri = os.path.join(ai_face.REF, "uv.npz"); np.savez(tri, uv=uv.reshape(-1, 3, 2), tri=vi.reshape(-1, 3), low=low, mouth=mouth,
                                                          seam=seam.astype(np.float32), seamw=seamw.astype(np.float32), xyz=xyz, xyz0=xyz0, torso=torso)
        subprocess.run(["uv", "run", "-q", "--with", "numpy>=1.26,<3", "--with", "scipy>=1.11,<2", "--with", "pillow>=10,<12",
                        "python", "-I", TEXTURE, tri, src, out], check=True)
        os.remove(tri); open(out + ".key", "w").write(key)
    im = bpy.data.images.load(out, check_existing=False); im.colorspace_settings.name = node.image.colorspace_settings.name
    node.image = im
    return {"lip_seam": line}

def _hair_shine(bs):
    """The GLB's hair is a sculpted surface: with the skin's roughness and specular it shone grey, like a helmet.
    Texels as dark as its hair (linear luminance from HAIR_SHINE["luma"][0], all hair, to [1], none) get a rougher,
    weaker, warm-tinted highlight and a more saturated colour."""
    nt = bs.id_data; tex = bs.inputs["Base Color"].links[0].from_node; P = HAIR_SHINE
    def node(kind, name, src, dst, lo, hi):
        n = nt.nodes.get(name) or nt.nodes.new(kind); n.name = name; n.clamp = True
        nt.links.new(src, n.inputs["Value"]); nt.links.new(n.outputs[0], dst)
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = lo, hi
        return n
    lu = nt.nodes.get("HairLuma") or nt.nodes.new("ShaderNodeRGBToBW"); lu.name = "HairLuma"; nt.links.new(tex.outputs["Color"], lu.inputs[0])
    hm = nt.nodes.get("HairMask") or nt.nodes.new("ShaderNodeMapRange"); hm.name = "HairMask"; hm.clamp = True
    nt.links.new(lu.outputs[0], hm.inputs["Value"]); hm.inputs["From Min"].default_value, hm.inputs["From Max"].default_value = P["luma"]
    hm.inputs["To Min"].default_value, hm.inputs["To Max"].default_value = 1.0, 0.0
    node("ShaderNodeMapRange", "HairRough", hm.outputs[0], bs.inputs["Roughness"], bs.inputs["Roughness"].default_value, P["roughness"])
    node("ShaderNodeMapRange", "HairSpec", hm.outputs[0], bs.inputs["Specular IOR Level"], bs.inputs["Specular IOR Level"].default_value, P["specular"])
    st = nt.nodes.get("HairSpecTint") or nt.nodes.new("ShaderNodeMix"); st.name = "HairSpecTint"; st.data_type = "RGBA"
    st.inputs[6].default_value = (1, 1, 1, 1); st.inputs[7].default_value = (*P["tint"], 1)
    nt.links.new(hm.outputs[0], st.inputs[0]); nt.links.new(st.outputs[2], bs.inputs["Specular Tint"])
    hs = nt.nodes.get("HairSat") or nt.nodes.new("ShaderNodeHueSaturation"); hs.name = "HairSat"
    if bs.inputs["Base Color"].links[0].from_node == tex:
        nt.links.new(tex.outputs["Color"], hs.inputs["Color"]); nt.links.new(hs.outputs["Color"], bs.inputs["Base Color"])
    nt.links.new(hm.outputs[0], hs.inputs["Fac"]); hs.inputs["Saturation"].default_value = P["saturation"]; hs.inputs["Value"].default_value = P["value"]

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
    # showed through the hole (only skin is replaced by ours). Under the chin only: the lips are as pink, and the bra's
    # smoothing and lift crumpled them
    bra = _surface_blur(am, co, _is_bra(rgb) & (co[:, 2] < hf["chin"][2]), 4)
    arms = ((label > 0) | (np.isfinite(sdist) & (sdist > -ARM_CUT))) & (bra < 0.5)
    f_arm = np.maximum(np.where(np.isfinite(sdist), _smooth((-sdist - ARM_CUT) / ARM_FADE), 1.0), _smooth(2 * bra - 0.5))
    _set_attr(am, "aifade", f_arm)
    _set_attr(am, "isbra", bra)
    _delete(am, arms | tail | strands)
    closed = _close_head(am, hc, CLOSE_R / s)
    holes = _fill_holes(am, hc, HOLE_REACH * CLOSE_R / s, HOLE_SIZE / s)
    for p in am.polygons: p.use_smooth = True
    return {"arms": int(arms.sum()), "ponytail": int(tail.sum()), "strands": int((strands & ~tail).sum()), "closed": closed,
            "holes_filled": holes, "left": len(am.vertices)}

def _close_head(am, hc, reach):
    """Cutting the ponytail opened the GLB's head where the ponytail grew out of it: at the nape (10 x 8 cm) and up the
    back of the head. Through them the head's inside showed, black under the hair. Each opening near the head (within
    `reach` of its centre, behind it) gets a dome from its rim to the rim's mean distance from the centre, in a colour
    of the GLB's own hair. Its rim is where the GLB has a boundary edge that no other edge lies on (glTF splits the
    mesh along texture seams, and those come in pairs)."""
    rgb = _vertex_rgb(am); hc = np.array(hc)
    bm = bmesh.new(); bm.from_mesh(am); uvl = bm.loops.layers.uv.active
    dl = bm.verts.layers.float.get("dome") or bm.verts.layers.float.new("dome")   # (the nape's hair grows from it; a
    adj, rim, comps = _rims(bm)                                         # new layer drops the BMVerts held before it)
    near = [v for v in bm.verts if np.linalg.norm(np.array(v.co) - hc) < reach and v.link_loops]
    hair = [v for v in near if rgb[v.index] @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA]
    med = np.median([rgb[v.index] for v in hair], 0); hairs = set(hair)
    f = min((f for v in hair for f in v.link_faces if all(w in hairs for w in f.verts)),         # inside a hair triangle:
            key=lambda f: sum(np.linalg.norm(rgb[w.index] - med) for w in f.verts))            # a texel at an island's
    uv = tuple(sum((lp[uvl].uv for lp in f.loops), Vector((0, 0))) / 3)                  # edge may be another's colour
    fade, bra = bm.verts.layers.float.get("aifade"), bm.verts.layers.float.get("isbra")
    closed = 0
    for comp in comps:
        P = np.array([tuple(rim[k].co) for k in comp]); c = P.mean(0)
        if len(comp) < 30 or np.linalg.norm(c - hc) > reach or c[1] < hc[1]: continue
        order = _walk_loop(comp, adj)        # along the rim's own edges (sorting by angle zig-zagged on the curved
        if order is None:                    # nape opening: folded triangles showed as dark streaks)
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
        for v in rings[1] + rings[2] + [centre]: v[fade] = 1.0; v[bra] = 0.0; v[dl] = 1.0
        _relax_dome(rings[1] + rings[2] + [centre], hc)
        closed += 1
    bm.to_mesh(am); bm.free()
    return closed

def _relax_dome(verts, hc, iters=DOME_RELAX):
    """A dome's rings followed its rim's zig-zags and folded: shaded, they fanned out from its centre. Each of its
    vertices (BMVerts; the rim stays) moves to its neighbours' mean direction and mean distance from the head's
    centre `hc`, `iters` times: a smooth cap, round like the head."""
    hc = Vector(tuple(hc)); nb = {v: [e.other_vert(v) for e in v.link_edges] for v in verts}
    for _ in range(iters):
        new = {}
        for v in verts:
            ds = [w.co - hc for w in nb[v]]
            new[v] = hc + sum((d.normalized() for d in ds), Vector()).normalized() * (sum(d.length for d in ds) / len(ds))
        for v, p in new.items(): v.co = p

def _rims(bm):
    """The GLB's true boundary: edges on its boundary that no other edge lies on (glTF splits the mesh along texture
    seams, and those come in pairs). Returns each position key's neighbouring keys, a vertex at each key, and the
    keys grouped into connected loops."""
    from collections import Counter, defaultdict
    key = lambda v: tuple(np.round(np.array(v.co) / 1e-6).astype(np.int64))
    bnd = [(key(e.verts[0]), key(e.verts[1]), e) for e in bm.edges if e.is_boundary]
    cnt = Counter(frozenset(k[:2]) for k in bnd); adj = defaultdict(set); rim = {}
    for a, b, e in bnd:
        if cnt[frozenset((a, b))] == 1: adj[a].add(b); adj[b].add(a); rim[a] = e.verts[0]; rim[b] = e.verts[1]
    seen, comps = set(), []
    for start in list(adj):
        if start in seen: continue
        comp, st = [], [start]
        while st:
            k = st.pop()
            if k not in seen: seen.add(k); comp.append(k); st.extend(adj[k])
        comps.append(comp)
    return adj, rim, comps

def _fill_holes(am, hc, reach, size):
    """Small holes near the head (within `reach` of its centre, under `size` across) get a fan of triangles to their
    centre. About 30 of them, 1-16 mm, were left along the hairline at the nape, between the dome and its rim: through
    them the inside of the neck's front showed as black dots. A loop the GLB already covers is left alone (where a
    dome took another copy of a rim vertex, its rim stays a boundary). A new vertex takes the mean of its rim's float
    attributes, the UV of one rim vertex (one texel's colour) and its bone weights (none exist before bind)."""
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(am); uvl = bm.loops.layers.uv.active; dfl = bm.verts.layers.deform.active
    flt = list(bm.verts.layers.float.values()); hc = np.array(hc); tree = BVHTree.FromBMesh(bm)
    adj, rim, comps = _rims(bm); filled = 0
    for comp in comps:
        P = np.array([tuple(rim[k].co) for k in comp]); c = P.mean(0)
        if len(comp) < 3 or np.ptp(P, 0).max() > size or np.linalg.norm(c - hc) > reach: continue
        n = np.linalg.svd(P - c)[2][2]; n = n if n @ (c - hc) > 0 else -n
        h = tree.ray_cast(Vector(c + n * 0.006), Vector(-n), 0.03)
        if h[0] is not None and (h[0] - Vector(c)).length < 0.003: continue
        order = _walk_loop(comp, adj)
        if order is None: continue
        vs = [rim[comp[i]] for i in order]; uv = vs[0].link_loops[0][uvl].uv.copy()
        centre = bm.verts.new(tuple(c))
        for L in flt: centre[L] = float(np.mean([v[L] for v in vs]))
        if dfl is not None:
            for g, w in vs[0][dfl].items(): centre[dfl][g] = w
        for i in range(len(vs)):
            a, b = vs[i], vs[(i + 1) % len(vs)]
            e = bm.edges.get((a, b)); nb = e.link_faces[0] if e is not None and e.link_faces else None
            if nb is not None and any(lp.vert is a and lp.link_loop_next.vert is b for lp in nb.loops): a, b = b, a
            try: f = bm.faces.new((a, b, centre))      # wound against its neighbour across a-b: their normals agree
            except ValueError: continue
            f.smooth = True
            for lp in f.loops:
                lp[uvl].uv = uv if lp.vert is centre else next(l for l in lp.vert.link_loops if l.face is not f)[uvl].uv
        filled += 1
    bm.to_mesh(am); bm.free()
    return filled

def _walk_loop(comp, adj):
    """Indices into `comp` in the order its rim runs (each key two neighbours), or None where the rim branches."""
    pos = {k: i for i, k in enumerate(comp)}
    if any(len(adj[k]) != 2 for k in comp): return None
    order, prev, cur = [0], None, comp[0]
    while True:
        nxt = next(k for k in adj[cur] if k != prev)
        if nxt == comp[0]: break
        order.append(pos[nxt]); prev, cur = cur, nxt
    return np.array(order) if len(order) == len(comp) else None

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
    """`ob` in our rest pose, in the rig's space, as triangles: points, triangles (n, 3), weights, BVH."""
    from mathutils.bvhtree import BVHTree
    to_rig = np.array(rig.matrix_world.inverted()); P = _co(ob) @ to_rig[:3, :3].T + to_rig[:3, 3]
    tris = np.array([(p.vertices[0], p.vertices[i], p.vertices[i + 1]) for p in ob.data.polygons
                     for i in range(1, len(p.vertices) - 1)], np.int64)
    return P, tris, _dense_weights(ob, names, rig), BVHTree.FromPolygons([Vector(p) for p in P], tris.tolist())

def _surface_weights(surf, X):
    """The surface's weights at its points nearest to X, interpolated over the triangle (barycentric): continuous
    across edges, so neighbouring points never get jumpy weights."""
    P, tris, W, tree = surf
    hit = np.empty((len(X), 3)); face = np.empty(len(X), np.int64)
    for i, x in enumerate(X):
        h = tree.find_nearest(Vector(x)); hit[i] = tuple(h[0]); face[i] = h[2]
    A, B, C = (P[tris[face, k]] for k in range(3)); v0, v1, v2 = B - A, C - A, hit - A
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18); v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    b = np.clip(np.stack([1 - v - w, v, w], 1), 0, 1); b /= np.maximum(b.sum(1, keepdims=True), 1e-9)
    out = np.zeros((len(X), W.shape[1]), np.float32)
    for k in range(3): out += b[:, k:k + 1].astype(np.float32) * W[tris[face, k]]
    return out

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
    # then re-weighted from our body in the rest pose, where its arms are clear of the torso (arm polygons included),
    # and un-posed again with those weights: the GLB's bra and skin by the armpit carry the arm's share our skin under
    # them carries. With torso weights alone (arm share 0.05 where our skin had 0.2-0.35) our armpit slid out over the
    # bra's side in downward-facing dog. Up the neck the face transform's weights take over again.
    rest = _rest_surface(body, names, rig); low = np.nonzero(a[:, 0] < 1.0)[0]
    for _ in range(REST_PASSES):
        Wr = Wv.copy(); Wr[low] = (1 - a[low]) * _surface_weights(rest, R[low]) + a[low] * Wv[low]
        live = np.nonzero(Wr.max(0) > 0.01)[0]; Wr[:, live] = _surface_blur(ai.data, G, Wr[:, live], REST_BLUR)
        top, tw = _topk(Wr); R = _unpose(P, top, tw, S)
    am = ai.data; fade = fade * _midriff_fade(R, bra, am); _set_attr(am, "aifade", fade)
    am.vertices.foreach_set("co", R.ravel()); am.update()
    opened = _open_armholes(am, rig); fade = _get_attr(am, "aifade")    # before the sides go: they would count as the hole
    lat, ring = _lateral_skin(am, G, bra, fade); fade = np.where(lat, 0.0, fade); _set_attr(am, "aifade", fade)
    _set_attr(am, "bracut", _bra_edge_zone(am, ring, bra))
    top, tw = _onto_ours(R, _armhole_lay(am, rig, fade), top, tw, names, rig, body)     # every fade above laid onto our
    am.vertices.foreach_set("co", R.ravel()); am.update()        # surface (the armholes' too)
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
    return {"verts": n_kept, "faded_out": n - n_kept, "armholes_opened": opened, "sides_removed": int(lat.sum()), "bones": len(names), "arm_angle_deg": {s: round(math.degrees(math.acos(-axes[s].z)), 1) for s in "LR"}}

def _components(n, a, b):
    """Connected component of every vertex (its label: the component's smallest vertex index), edges (a, b): roots
    hooked onto smaller roots, then paths halved, until no edge joins two roots."""
    p = np.arange(n)
    while True:
        pa, pb = p[a], p[b]; m = pa != pb
        if not m.any(): return p
        np.minimum.at(p, np.maximum(pa, pb)[m], np.minimum(pa, pb)[m])
        while True:
            q = p[p]
            if np.array_equal(q, p): break
            p = q

def _lateral_skin(me, G, bra, fade):
    """The GLB's skin that its bra (straps, cups, band) cuts off from its head and has begun to fade: over the
    shoulders beside the straps, front and back, under the arms, and below the band. Our skin takes it over whole, the
    seam under the bra's edge. (Faded by the arm's share of its weights instead, the shoulders went patchy: islands of
    the GLB's pinker skin on ours.) Returned apart (second): the ring of that skin next to the bra. It stays, opaque
    and where it is: its triangles carry the bra's edge, cut out of their texture by _bra_edge_zone. (Faded, they went
    half transparent: pale blotches along the straps and notches in the hem. Laid onto our skin, they dropped 4 mm
    beside the bra and stood on edge: frayed straps and horns over the shoulders.) G: the GLB's own positions, to weld
    its texture seams."""
    n = len(G); _, first, inv = np.unique(np.round(G / 2e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); a, b = ed[0::2], ed[1::2]
    skin = bra <= 0.3; both = skin[a] & skin[b]
    lab = _components(n, np.r_[a[both], np.arange(n)], np.r_[b[both], first[inv.ravel()]])
    head = lab[np.argmax(np.where(skin, G[:, 2], -np.inf))]
    started = np.zeros(n, bool); started[lab[skin & (fade < 0.5)]] = True
    ring = np.zeros(n, bool); ring[a[~skin[b]]] = True; ring[b[~skin[a]]] = True
    for _ in range(BRA_RING - 1):                  # (the edge redrawn smooth, ai_texture.bra_rim, can pass one ring out)
        g = ring.copy(); g[a[ring[b]]] = True; g[b[ring[a]]] = True; ring = g & skin
    cut = skin & started[lab] & (lab != head)
    return cut & ~ring, cut & ring

def _bra_edge_zone(me, ring, bra):
    """1 on the ring of skin left along the bra's edges (_lateral_skin) and on the bra's vertices next to it: there the
    material makes skin-coloured texels transparent (BRA_TEXEL), so the edge is the texture's own clean curve, not the
    outline of the triangles that carry it (1-2 cm, ragged). Point attribute 'bracut'."""
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); a, b = ed[0::2], ed[1::2]
    zone = ring.copy(); on = bra > 0.3; zone[a[ring[b] & on[a]]] = True; zone[b[ring[a] & on[b]]] = True
    return zone.astype(np.float32)

def _onto_ours(R, lay, top, tw, names, rig, body):
    """Where the GLB fades out, lay it onto our surface (rest pose) and give it our surface's weights, both by `lay`
    (_armhole_lay): across the seam the two then move as one in every pose. Without it, the GLB's edge near the armpit
    stood off the shoulder in flaps. Changes R (rest positions, rig space) in place."""
    band = np.nonzero(lay > 0.001)[0]
    if not len(band): return top, tw
    P, polys, W, tree = _rest_surface(body, names, rig)
    dense = np.zeros((len(R), len(names)), np.float32)
    for i in band:
        co, nrm, f, _ = tree.find_nearest(Vector(R[i])); pv = list(polys[f])
        dd = np.linalg.norm(P[pv] - np.array(tuple(co)), axis=1) + 1e-5; k = (1 / dd) / (1 / dd).sum()
        w = float(lay[i])
        R[i] = R[i] + w * (np.array(tuple(co + nrm * SEAM_LIFT)) - R[i])
        own = np.zeros(len(names), np.float32); own[top[i]] = tw[i]
        dense[i] = (1 - w) * own + w * (k @ W[pv])
    top = top.copy(); tw = tw.copy(); top[band], tw[band] = _topk(dense[band])
    return top, tw

def _band_bottom(R, bra):
    """The bottom of the GLB's bra band round the body (R: its vertices, rest pose): for points P, the band's lowest
    height in their direction from its axis (5 degree bins, smoothed)."""
    b = R[bra > 0.5]; band = b[b[:, 2] < b[:, 2].min() + 0.06]                   # the band, not the straps
    c = band[:, :2].mean(0); ang = lambda P: np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0])
    k = np.minimum((ang(band) + np.pi) / (2 * np.pi) * 72, 71).astype(int)     # 5 degree bins
    bot = np.full(72, np.inf); np.minimum.at(bot, k, band[:, 2])
    ok = np.isfinite(bot); mid = (np.arange(72) + 0.5) / 72 * 2 * np.pi - np.pi
    bot = np.interp(mid, mid[ok], bot[ok], period=2 * np.pi)
    bot = (np.roll(bot, 1) + bot + np.roll(bot, -1)) / 3
    return lambda P: np.interp(ang(P), mid, bot, period=2 * np.pi)

def _midriff_fade(R, bra, me):
    """1 down to MIDRIFF_GAP under the bottom of the GLB's bra band, round the body, fading to 0 over MIDRIFF_FADE below
    that: the GLB's skin ends at the band's edge (R: the GLB in our rest pose)."""
    z = _band_bottom(R, bra)(R) - MIDRIFF_GAP
    f = _smooth((R[:, 2] - z + MIDRIFF_FADE) / MIDRIFF_FADE)
    # the band's own triangles stay whole: at the back they are 2-4 cm tall, and faded from their lower corners the
    # band went half transparent over our spine
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); a, b = ed[0::2], ed[1::2]
    on = bra > 0.5; ring = on.copy(); ring[a[on[b]]] = True; ring[b[on[a]]] = True
    return np.where(ring, 1.0, f)

def _conform(ob, tree, face_fade, to_rig, skip, rings=2, shallow=None):
    """Wherever the GLB shows over `ob` (rest pose), press `ob` in to CONFORM_DEPTH under the GLB's surface. Above it,
    our skin cut the GLB along a hard line (and next to our mask's hole its subsurface scattering paled it); below
    it, the GLB's fade blends into it. Where the GLB is half faded, `ob` is pressed in only as far as its surface
    (with the full depth there, the faded GLB floated 4 mm over our shoulder blades, a ridge with a shadow line). An
    outward Solidify counts into the depth. Under `shallow` faces (the bra edge's cut-out triangles, where ours shows
    through) only EDGE_DEPTH: with the full depth, a groove along the bra's edges. The change tapers off over `rings`
    rings of edges outside; shape keys move along."""
    M = to_rig @ ob.matrix_world; R3 = M.to_3x3(); back = M.inverted().to_3x3(); me = ob.data; nv = len(me.vertices)
    amt = np.zeros(nv); nrm = np.zeros((nv, 3)); has = np.zeros(nv, bool)
    depth = CONFORM_DEPTH + sum(m.thickness * (1 + m.offset) / 2 for m in ob.modifiers if m.type == "SOLIDIFY")
    for v in me.vertices:
        if skip[v.index]: continue
        p = M @ v.co; n = (R3 @ v.normal).normalized(); nrm[v.index] = tuple(back @ n)
        h = tree.ray_cast(p + n * CONFORM_REACH, -n, 2 * CONFORM_REACH)       # the GLB's outer surface over p
        if h[0] is None or h[1].dot(n) <= 0: continue
        ff = face_fade[h[2]]; dp = EDGE_DEPTH if shallow is not None and shallow[h[2]] else depth
        amt[v.index] = max(0.0, (p - h[0]).dot(n) + dp * float(_smooth((ff - 0.5) / 0.45))) * float(_smooth((ff - 0.02) / 0.1))
        has[v.index] = True
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); a, b = ed[0::2], ed[1::2]
    deg = np.maximum(np.bincount(np.r_[a, b], minlength=nv), 1); need = amt.copy()
    # the first ring outside goes most of the way: our faces are up to 4 cm, and across one from a pressed vertex to a
    # free one our back rose through the bottom of the GLB's bra band
    hi = np.zeros(nv); np.maximum.at(hi, a, amt[b]); np.maximum.at(hi, b, amt[a])
    amt = np.where(has, need, 0.75 * hi)
    for _ in range(rings - 1):
        nb = np.bincount(a, weights=amt[b], minlength=nv) + np.bincount(b, weights=amt[a], minlength=nv)
        amt = np.where(has, need, np.maximum(amt, 0.5 * amt + 0.5 * nb / deg))
    amt[skip] = 0.0
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9); d = -nrm * amt[:, None]
    keys = me.shape_keys.key_blocks if me.shape_keys else []
    for blk in [me.vertices] + [k.data for k in keys]:
        co = np.empty(nv * 3); blk.foreach_get("co", co); blk.foreach_set("co", (co.reshape(-1, 3) + d).ravel())
    me.update()
    return int((np.abs(amt) > 1e-4).sum())

def _armhole_points(am, rig, fade):
    """The shoulder joints' height, the GLB's vertices (rest pose, the rig's space) and those of its armholes: cut away
    (on an edge of one polygon, not a glTF seam's pair) or faded (our shoulder shows), by the sides under the straps."""
    from collections import Counter
    B = rig.data.bones; shz = max(B["upperarm01." + s].head_local.z for s in "LR")
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    ek = Counter(k for p in am.polygons for k in p.edge_keys)
    key = lambda i: tuple(np.round(co[i] / 1e-6).astype(np.int64))
    bnd = [(a, b) for (a, b), c in ek.items() if c == 1]
    cnt = Counter(frozenset((key(a), key(b))) for a, b in bnd)
    hv = np.unique([v for a, b in bnd if cnt[frozenset((key(a), key(b)))] == 1 for v in (a, b)] + np.nonzero(fade < 0.5)[0].tolist())
    hp = co[hv]; return shz, co, hp[(np.abs(hp[:, 0]) > 0.08) & (hp[:, 2] > shz - 0.15) & (hp[:, 2] < shz + 0.01)]

def _armhole_lay(am, rig, fade):
    """How far onto our surface each GLB vertex is laid (_onto_ours): wholly where it is half faded, and the bra by
    its armholes from wholly at the hole to not at all ARMHOLE_LAY away (below the straps' roots)."""
    from mathutils.kdtree import KDTree
    lay = _smooth(2.0 * (1.0 - fade)); shz, co, hp = _armhole_points(am, rig, fade)
    if not len(hp): return lay
    kd = KDTree(len(hp))
    for i, p in enumerate(hp): kd.insert(Vector(p), i)
    kd.balance()
    cand = np.nonzero((np.abs(co[:, 0]) > 0.06) & (co[:, 2] > shz - 0.15 - ARMHOLE_LAY) & (co[:, 2] < shz + 0.02) & (fade >= 0.5))[0]
    d = np.array([kd.find(Vector(co[i]))[2] for i in cand])
    ramp = (1 - _smooth(d / ARMHOLE_LAY)) * _smooth((shz - 0.02 - co[cand, 2]) / 0.02)
    lay[cand] = np.maximum(lay[cand], ramp)
    return lay

def _open_armholes(am, rig):
    """The bra's armholes are where the GLB's arms were cut off its torso; the arms hung fused to it, so the cut ran
    in teeth and steps through the bra's sides. Hidden by our arm when it hangs, in downward-facing dog the whole
    jagged hole showed, our armpit skin in it. The bra is opened there: what lies within ARMHOLE_OPEN of the hole stays
    only where it lies within ARMHOLE_OPEN of bra that is further from the hole (erosion, then dilation), and the new
    edge fades over ARMHOLE_EDGE. Below the straps only (they are narrower than the teeth). Rest pose, the rig's space."""
    from mathutils.kdtree import KDTree
    shz, co, hp = _armhole_points(am, rig, _get_attr(am, "aifade")); fade = _get_attr(am, "aifade")
    if not len(hp): return 0
    kd = KDTree(len(hp))
    for i, p in enumerate(hp): kd.insert(Vector(p), i)
    kd.balance()
    r, w = ARMHOLE_OPEN, ARMHOLE_EDGE
    cand = np.nonzero((np.abs(co[:, 0]) > 0.06) & (co[:, 2] > shz - 0.17) & (co[:, 2] < shz + 0.02))[0]
    d = np.full(len(co), np.inf); d[cand] = [kd.find(Vector(co[i]))[2] for i in cand]
    near = np.nonzero((d < r) & (fade >= 0.5))[0]; kept = np.nonzero((d >= r) & (d < 2 * r + w) & (fade >= 0.5))[0]
    if not len(near) or not len(kept): return 0
    ke = KDTree(len(kept))
    for j, i in enumerate(kept): ke.insert(Vector(co[i]), j)
    ke.balance()
    d_er = np.array([ke.find(Vector(co[i]))[2] for i in near])
    alpha = _smooth((r + w / 2 - d_er) / w)
    below = _smooth((shz - 0.02 - co[near, 2]) / 0.02)                 # the straps' roots stay as they are
    alpha = 1 - (1 - alpha) * below
    fade[near] *= alpha; _set_attr(am, "aifade", fade)
    return int((alpha < 0.5).sum())

def _settle_top_strands(am, hc):
    """On top of the head the GLB's hair has ribbons of strands lying 2-5 mm over its surface: seen against the sky
    from the side, the gap under them drew a wire hoop round the head. There (TOP_STRANDS) a hair vertex with the
    GLB's surface under it (towards the head's centre `hc`; its own ribbon's other side, within `own`, is skipped)
    moves down onto it, `lift` over it, the ribbon's thickness kept; the move fades in and out with the gap's size (a
    ribbon's roots on the surface stay, and further out lies the hair's volume) and with the height round the head
    (the bangs and the hair's sides keep their layers). Rest pose, the rig's space. Returns the vertices moved."""
    from mathutils.bvhtree import BVHTree
    P = TOP_STRANDS; hc = np.array(tuple(hc)); g0, g1, g2, g3 = P["gap"]
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    hair = _vertex_rgb(am) @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA
    D = co - hc; r = np.linalg.norm(D, axis=1); U = D / r[:, None]
    w = _smooth((np.degrees(np.arcsin(U[:, 2])) - P["elev"][0]) / (P["elev"][1] - P["elev"][0]))
    bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()
    move = np.zeros(len(co))
    for i in np.nonzero(hair & (w > 0))[0]:
        p = Vector(co[i]); d = Vector(tuple(-U[i])); o = p + d * 1e-5; own = 0.0
        for _ in range(4):
            loc, _, _, _ = tree.ray_cast(o, d, g3)
            if loc is None: break
            t = (loc - p).length
            if t < P["own"]: own = t; o = loc + d * 1e-5; continue
            move[i] = (t - own - P["lift"]) * w[i] * _smooth((t - g0) / (g1 - g0)) * (1 - _smooth((t - g2) / (g3 - g2)))
            break
    move = np.maximum(move, 0.0)
    am.vertices.foreach_set("co", (co - U * move[:, None]).ravel()); am.update()
    return int((move > 1e-4).sum())

def _fold_tie_flaps(am, rig, hc):
    """Fold the GLB's ponytail stub and ribbon (TIE_FLAPS) down onto the head: each vertex near the tie walks a ray
    towards the head's centre, and the widest gap of air between the surfaces it crosses (its own sheet's other side
    first) is closed. Rest pose, the rig's space. Returns the vertices moved."""
    from mathutils.bvhtree import BVHTree
    P = TIE_FLAPS; hc = np.array(tuple(hc)); tie = np.array(tuple(rig["pony_tie"]))
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    cand = np.nonzero((co[:, 1] > hc[1] + P["behind"]) & (np.linalg.norm(co - tie, axis=1) < P["reach"]))[0]
    bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()
    gap = np.zeros(len(co)); under = np.zeros(len(co))
    for i in cand:
        p = Vector(co[i]); d = Vector(tuple(hc - co[i])); R = P["depth"] * d.length; d.normalize(); hits = [0.0]; t = 5e-4
        while len(hits) < 8:
            loc, _, _, dist = tree.ray_cast(p + d * t, d, R - t)
            if loc is None: break
            hits.append(t + dist); t += dist + 5e-4
        if len(hits) > 1:
            g = np.diff(hits); k = int(np.argmax(g)); gap[i] = g[k]; under[i] = hits[k + 1]
    w = _smooth((gap - P["gap"][0]) / (P["gap"][1] - P["gap"][0])); i = np.nonzero(w > 0)[0]
    U = hc - co[i]; U /= np.linalg.norm(U, axis=1)[:, None]
    co[i] += U * (w[i] * (under[i] - P["lift"] - np.minimum(P["keep"] * (under[i] - gap[i]), 0.0015)))[:, None]
    am.vertices.foreach_set("co", co.ravel()); am.update()
    return len(i)

def _drop_loose(am):
    """Delete the GLB's welded pieces under LOOSE_MAX vertices. Returns the vertices deleted."""
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    _, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel()
    ev = np.empty(len(am.edges) * 2, np.int64); am.edges.foreach_get("vertices", ev); ev = inv[ev.reshape(-1, 2)]
    lab = _components(inv.max() + 1, ev[:, 0], ev[:, 1])[inv]
    small = np.bincount(lab)[lab] < LOOSE_MAX
    if small.any(): _delete(am, small)
    return int(small.sum())

def _neck_axis_y(co, nz):
    """y of the GLB's neck's axis (taken upright, at x = 0): the middle of its outline 2 cm above the neck bone."""
    slab = (np.abs(co[:, 2] - nz - 0.02) < 0.0015) & (np.abs(co[:, 0]) < 0.03)
    return (co[slab, 1].min() + co[slab, 1].max()) / 2

def _flatten_nape_shelf(am, rig):
    """The GLB's hair cap ends at the back of the neck in a level shelf: the cap's lower edge stands up to 5 mm off the
    neck, which runs on up under it, and every render showed a line round the nape (painting the cap the neck's colour
    left its edge's shading). Rays in from around the neck's axis find, at each angle, where its outline steps out
    going up, and by how much; the cap above is pulled in towards the axis onto the neck's line, extrapolated upwards
    from below the shelf (NAPE_SHELF), the pull fading out upwards. Vertices are never pulled under that line: the
    neck under the shelf stays where it is, and the shelf's own faces fold flat onto it; those left facing in or down
    go, and the normals near the shelf turn to the line's. Rest pose, the rig's space.
    Returns the largest step (mm), the vertices moved and the fold's faces removed."""
    from mathutils.bvhtree import BVHTree
    P = NAPE_SHELF; B = rig.data.bones; nz = B["neck01"].head_local.z
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    rgb = _vertex_rgb(am); hair = rgb @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA
    yc = _neck_axis_y(co, nz)
    back = (co[:, 1] > yc) & (np.abs(co[:, 0]) < 0.05)
    zh = np.percentile(co[back & hair & (co[:, 2] > nz + 0.03), 2], 5)        # the hairline (as _tint_nape)
    if "dome" in am.attributes: hair |= _get_attr(am, "dome") > 0.5
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
    ls = np.empty(len(am.polygons), np.int64); am.polygons.foreach_get("loop_start", ls)
    hair_face = np.add.reduceat(hair[vi].astype(float), ls) / np.diff(np.r_[ls, len(vi)]) > 0.5
    bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()
    zs = np.arange(nz + 0.02, zh, P["dz"]); ths = np.radians(np.arange(-90, 90 + P["dth"] / 2, P["dth"]))
    nb = int(round(P["below"] / P["dz"])); out = []                  # per angle: shelf height, step, line under it
    for th in ths:
        d = Vector((math.sin(th), math.cos(th), 0)); r = np.full(len(zs), np.nan)
        for k, z in enumerate(zs):                 # up the skin to the hair (the hair's own bulge is not the shelf)
            c = Vector((0, yc, z)); loc, n, fi, _ = tree.ray_cast(c + d * 0.25, -d, 0.25)
            if loc is not None and hair_face[fi]: break
            if loc is not None and n.dot(d) > 0.2: r[k] = (loc - c).length
        dj = np.diff(r); k = int(np.nanargmax(dj)) if np.isfinite(dj).any() else 0
        lo = r[max(0, k - nb):k + 1]; ok = np.isfinite(lo)
        if k < nb or dj[k] < P["step"] or ok.sum() < 3: out.append((np.nan, 0.0, 0.0, 0.0)); continue
        b, a = np.polyfit(zs[max(0, k - nb):k + 1][ok] - zs[k], lo[ok], 1)
        up = slice(k + 1, k + 1 + nb // 2)              # the step: the cap over the line just above (the ray's first
        out.append((zs[k], np.nanmax(r[up] - a - b * (zs[up] - zs[k])), a, b))      # sample up may hit the fold)
    zl, st, a, b = np.array(out).T
    if not (st > 0).any(): return 0.0, 0, 0
    st = np.where(np.abs(zl - np.nanmedian(zl)) < 3 * P["below"], st, 0.0)       # the shelf is level: other steps
    ok = np.nonzero(st > 0)[0]; gap = np.arange(ok[0], ok[-1] + 1)                 # (an ear, a strand) are not it;
    zl, st, a, b = (np.where(st > 0, x, 0.0) for x in (zl, st, a, b))              # angles inside its span where a
    for x in (zl, st, a, b): x[gap] = np.interp(gap, ok, x[ok])                    # speck of hair cut the ray short
    zl[st == 0] = np.median(zl[ok])                                                # take their neighbours' step
    th_v = np.arctan2(co[:, 0], co[:, 1] - yc); r_v = np.hypot(co[:, 0], co[:, 1] - yc)
    I = lambda y: np.interp(th_v, ths, y)
    zl_v, st_v = I(zl), I(st); line = I(a) + I(b) * (co[:, 2] - zl_v)
    pull = np.clip(r_v - line - P["gap"], 0.0, np.maximum(st_v - P["gap"], 0.0)) * (1 - _smooth((co[:, 2] - zl_v) / P["rise"]))
    pull = np.where((co[:, 2] >= zl_v - P["dz"]) & (np.abs(th_v) < math.pi / 2), pull, 0.0)
    co[:, 0] -= np.sin(th_v) * pull; co[:, 1] -= np.cos(th_v) * pull
    am.vertices.foreach_set("co", co.ravel()); am.update()
    # the shelf's edge was a fold; flattened, its faces that face in, or down, lay outermost: shaded from behind or
    # with the light under their own plane (Cycles' shadow terminator), they drew a dark line. They go (faces only:
    # vertex indices stay); the neck under the shelf and the pulled-in cap overlap there and close the gap
    cen = np.empty(len(am.polygons) * 3); am.polygons.foreach_get("center", cen); cen = cen.reshape(-1, 3)
    fn = np.empty(len(am.polygons) * 3); am.polygons.foreach_get("normal", fn); fn = fn.reshape(-1, 3)
    th_f = np.arctan2(cen[:, 0], cen[:, 1] - yc); J = lambda y: np.interp(th_f, ths, y); zl_f = J(zl)
    fold = ((J(st) > 0) & (np.abs(th_f) < math.pi / 2) & (np.abs(cen[:, 2] - zl_f) < P["normals"])
            & (fn[:, 0] * np.sin(th_f) + fn[:, 1] * np.cos(th_f) < P["facing"])
            & (np.hypot(cen[:, 0], cen[:, 1] - yc) - J(a) - J(b) * (cen[:, 2] - zl_f) < P["gap"] + 0.001))
    if fold.any():
        bm = bmesh.new(); bm.from_mesh(am); bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(fold)[0]], context="FACES_ONLY")
        for e in [e for e in bm.edges if not e.link_faces]: bm.edges.remove(e)       # (the vertices stay)
        bm.to_mesh(am); bm.free(); am.update()
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
    # the GLB's normals at the shelf's edge leaned down, under the shelf: folded flat it still rendered as a dark line.
    # Near the shelf they turn to the neck line's (radial, tilted by its slope)
    w = np.where((st_v > 0) & (np.abs(th_v) < math.pi / 2), 1 - _smooth(np.abs(co[:, 2] - zl_v) / P["normals"]), 0.0)
    nl = np.stack([np.sin(th_v), np.cos(th_v), -I(b)], 1); nl /= np.linalg.norm(nl, axis=1)[:, None]
    am.calc_normals_split(); ln = np.empty(len(am.loops) * 3); am.loops.foreach_get("normal", ln); ln = ln.reshape(-1, 3)
    ln = ln * (1 - w[vi])[:, None] + nl[vi] * w[vi][:, None]; ln /= np.linalg.norm(ln, axis=1)[:, None]
    am.normals_split_custom_set(ln.tolist()); am.update()
    return round(float(st.max()) * 1000, 1), int((pull > 1e-4).sum()), int(fold.sum())

def _tint_nape(am, rig, bs):
    """Under the GLB's hairline at the back of the neck its texture is dark: a band of hair under the hairline and
    specks further down. There (point attribute 'napetint') texels darker than the neck below take its colour, by
    how much darker they are: the skin's own lighter detail stays. (A per-vertex tint over the GLB's 1-2 cm triangles
    left a grey band and the specks' edges, and fanned across the dome closing the head.) The dome keeps its hair
    colour: the nape's hair grows from it (_nape_hair). Rest pose, the rig's space. Returns the vertices in the zone."""
    B = rig.data.bones; nz = B["neck01"].head_local.z; yc = B["neck01"].head_local.y
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    rgb = _vertex_rgb(am); hair = rgb @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA
    dome = _get_attr(am, "dome") > 0.5 if "dome" in am.attributes else np.zeros(len(co), bool)
    back = (co[:, 1] > yc) & (co[:, 2] > nz - 0.04)
    zh = np.percentile(co[back & hair & (np.abs(co[:, 0]) < 0.05) & (co[:, 2] > nz + 0.03), 2], 5)        # the hairline
    side = 1 - _smooth((np.abs(co[:, 0]) - 0.05) / 0.03)
    zone = (co[:, 1] > yc - 0.04) & (co[:, 2] > nz - 0.04)        # (the nape's hollow lies level with the neck bone)
    w = np.where(zone & ~dome, side * _smooth((zh - NAPE_TOP - co[:, 2]) / 0.01) * (1 - _get_attr(am, "isbra")), 0.0)
    if dome.any():         # and, round the back, only under the dome's lower rim, angle by angle: the hairline above
        gap, soft, step = NAPE_DOME       # the nape lies lower than zh, and the GLB's hair round the dome took the
        th = np.degrees(np.arctan2(co[:, 0], co[:, 1] - _neck_axis_y(co, nz)))      # neck's colour (skin-coloured
        tb, zb = [], []                                                              # streaks fanning from it)
        for t in np.arange(-90, 90 + step / 2, step):
            m = dome & (np.abs(th - t) < step / 2)
            if m.sum() >= 5: tb.append(t); zb.append(co[m, 2].min() - gap)
        if tb:
            top = np.interp(th, [tb[0] - 20] + tb + [tb[-1] + 20], [zh] + zb + [zh])
            w = w * _smooth((top - co[:, 2]) / soft)
    ref = back & ~hair & (np.abs(co[:, 0]) < 0.04) & (co[:, 2] > zh - 0.10) & (co[:, 2] < zh - 0.06)
    c = np.median(rgb[ref], 0); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    luma = float(lin @ np.array([0.2126, 0.7152, 0.0722]))
    _set_attr(am, "napetint", w)
    nt = bs.id_data
    def node(kind, name):
        n = nt.nodes.get(name) or nt.nodes.new(kind); n.name = name; return n
    at = node("ShaderNodeAttribute", "NapeTintAttr"); at.attribute_name = "napetint"
    src = bs.inputs["Base Color"].links[0].from_socket
    mx = node("ShaderNodeMix", "NapeTint"); mx.data_type = "RGBA"
    if src.node != mx: nt.links.new(src, mx.inputs[6]); nt.links.new(mx.outputs[2], bs.inputs["Base Color"])
    lu = node("ShaderNodeRGBToBW", "NapeLuma"); nt.links.new(mx.inputs[6].links[0].from_socket, lu.inputs[0])
    dk = node("ShaderNodeMapRange", "NapeDark"); dk.clamp = True; nt.links.new(lu.outputs[0], dk.inputs["Value"])
    dk.inputs["From Min"].default_value = luma * NAPE_DARK[0]; dk.inputs["From Max"].default_value = luma * NAPE_DARK[1]
    fac = node("ShaderNodeMath", "NapeFac"); fac.operation = "MULTIPLY"
    nt.links.new(at.outputs["Fac"], fac.inputs[0]); nt.links.new(dk.outputs[0], fac.inputs[1]); nt.links.new(fac.outputs[0], mx.inputs[0])
    mx.inputs[7].default_value = (*lin, 1)
    return int((w > 0.5).sum())

def _tint_bangs(am, hc, ez, tree, bs):
    """The GLB's bangs are layers of strands lying over the forehead, and its texture painted the forehead onto their
    undersides and the webs between them: cream streaks in the fringe. Above the brows and in front of the head, a
    vertex with the GLB's surface just behind it (towards the head's centre: BANG_LAYER) is hair (point attribute
    'bangtint'); there texels as light as the skin are multiplied to the fringe's own dark brown, by how light they are.
    So are the side locks by the temples (BANG_SIDES: there they read as a grey haze).
    The forehead seen between the strands has nothing behind it and keeps its colour. Rest pose, the rig's space."""
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3); hc = np.array(hc)
    near, reach, above, ahead, half = BANG_LAYER
    lay = np.zeros(len(co)); ax = np.abs(co[:, 0]); s0, s1, side_z = BANG_SIDES
    mid = (co[:, 2] > ez + above) & (ax < half); sides = (co[:, 2] > ez + side_z) & (ax > s0) & (ax < s1)
    for i in np.nonzero((co[:, 1] < hc[1] - ahead) & (mid | sides))[0]:
        p = Vector(co[i]); d = (Vector(hc) - p).normalized()
        lay[i] = tree.ray_cast(p + d * near, d, reach)[0] is not None
    lay = _surface_blur(am, co, lay, 3)
    rgb = _vertex_rgb(am); L = rgb @ np.array([0.30, 0.59, 0.11]); lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    ratio = lin(np.median(rgb[(lay > 0.5) & (L < HAIR_LUMA)], 0)) / lin(np.median(rgb[(lay > 0.5) & (L > 0.5)], 0))
    _set_attr(am, "bangtint", lay)
    nt = bs.id_data
    def node(kind, name):
        n = nt.nodes.get(name) or nt.nodes.new(kind); n.name = name; return n
    at = node("ShaderNodeAttribute", "BangTintAttr"); at.attribute_name = "bangtint"
    src = bs.inputs["Base Color"].links[0].from_socket
    mx = node("ShaderNodeMix", "BangTint"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"
    if src.node != mx: nt.links.new(src, mx.inputs[6]); nt.links.new(mx.outputs[2], bs.inputs["Base Color"])
    lu = node("ShaderNodeRGBToBW", "BangLuma"); nt.links.new(mx.inputs[6].links[0].from_socket, lu.inputs[0])
    lt = node("ShaderNodeMapRange", "BangLight"); lt.clamp = True; nt.links.new(lu.outputs[0], lt.inputs["Value"])
    lt.inputs["From Min"].default_value, lt.inputs["From Max"].default_value = BANG_LIGHT
    fac = node("ShaderNodeMath", "BangFac"); fac.operation = "MULTIPLY"
    nt.links.new(at.outputs["Fac"], fac.inputs[0]); nt.links.new(lt.outputs[0], fac.inputs[1]); nt.links.new(fac.outputs[0], mx.inputs[0])
    mx.inputs[7].default_value = (*ratio, 1)
    return int((lay > 0.5).sum())

def _nape_hair(ai, rig, hc, tree):
    """The back of the GLB's head was its ponytail's root; cut, it is a dome (_close_head) in one colour, which showed
    as a smooth fan under the hair cap's edge. Hair now grows there and over the back of the head (the GLB's hair, the
    dome; NAPE_HAIR) and runs up over the head's surface into our ponytail's tie. Each point of it is bound to the
    triangle under it (mhlib.relay_bound_curves lays it for every pose: the strands cross the neck and head bones).
    Rest pose, the rig's space; `tree` holds the GLB's triangles. Returns the strands."""
    import mhlib
    P = NAPE_HAIR; am = ai.data; rs = np.random.default_rng(P["seed"])
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    T = np.empty(len(am.polygons) * 3, np.int64); am.polygons.foreach_get("vertices", T); T = T.reshape(-1, 3)   # all triangles
    fade = _get_attr(am, "aifade"); dome = _get_attr(am, "dome") > 0.5
    hair = (_vertex_rgb(am) @ np.array([0.30, 0.59, 0.11]) < HAIR_LUMA) | dome
    tie = np.array(rig["pony_tie"]); d = np.array(rig["pony_dir"]); d /= np.linalg.norm(d)
    base = Vector(tie - d * 0.006); hc = np.array(hc)
    A, B, C = co[T[:, 0]], co[T[:, 1]], co[T[:, 2]]; cen = (A + B + C) / 3
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1)
    wgt = (area * hair[T].all(1) * (fade[T].min(1) > 0.99) * (cen[:, 1] > hc[1] + 0.01) * (cen[:, 2] < base.z - 0.03)
           * (1 - _smooth((np.abs(cen[:, 0]) - P["width"]) / 0.03))
           * (1 + P["nape"] * _smooth((hc[2] - 0.05 - cen[:, 2]) / 0.03)))      # (only roots below cover the nape)
    out = lambda q, n: n if n.dot(q - Vector(hc)) > 0 else -n                   # (a quarter of the GLB's faces face in)
    f = rs.choice(len(T), P["strands"], p=wgt / wgt.sum()); r1, r2 = np.sqrt(rs.random(len(f))), rs.random(len(f))
    roots = A[f] * (1 - r1)[:, None] + B[f] * (r1 * (1 - r2))[:, None] + C[f] * (r1 * r2)[:, None]
    u, v = np.linalg.svd(np.eye(3) - np.outer(d, d))[0][:, :2].T            # across the tie's axis
    ends = tie + d * 0.012 + np.outer(rs.normal(0, 0.004, len(f)), u) + np.outer(rs.normal(0, 0.004, len(f)), v)
    lo, hi = P["lift"]; step = P["step"]; strands = []
    for s in range(len(f)):
        q, n, _, _ = tree.find_nearest(Vector(roots[s])); n = out(q, n); p = q + n * lo; pts = [p]; D0 = (base - p).length
        amp, ph, wl = rs.uniform(0, P["wander"]), rs.uniform(0, 6.3), rs.uniform(0.03, 0.06); run = 0.0
        for _ in range(200):
            to = base - p
            if to.length < 0.02: break
            t = to - n * to.dot(n)
            if t.length < 1e-6: break
            t.normalize(); run += step
            p = p + t * step + n.cross(t) * (amp * (math.sin(run / wl * 6.283 + ph) - math.sin((run - step) / wl * 6.283 + ph)))
            q, n, _, _ = tree.find_nearest(p); n = out(q, n); p = q + n * (lo + (hi - lo) * _smooth(1 - (base - q).length / D0))
            pts.append(p)
        e = Vector(ends[s]); pts += [p.lerp(e, k / 3) for k in (1, 2, 3)]
        X = np.array(pts); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        S = np.linspace(0, L[-1], P["points"]); strands.append(np.stack([np.interp(S, L, X[:, k]) for k in range(3)], 1))
    X = np.concatenate(strands); m = len(X)
    vi = np.empty((m, 3), np.int64); w = np.empty((m, 3)); off = np.empty(m)
    for i, x in enumerate(X):
        q, _, fi, _ = tree.find_nearest(Vector(x)); a, b, c = co[T[fi]]
        nn = np.cross(b - a, c - a); nn /= np.linalg.norm(nn); qq = np.array(q)
        v0, v1, v2 = b - a, c - a, qq - a; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01; bb = (d11 * d20 - d01 * d21) / den; cc = (d00 * d21 - d01 * d20) / den
        vi[i] = T[fi]; w[i] = (1 - bb - cc, bb, cc); off[i] = (x - qq) @ nn
    k = np.arange(P["points"]) / (P["points"] - 1)
    rad = np.tile(P["radius"] * (0.5 + 0.5 * np.minimum(1.0, k / 0.15)), len(strands))       # finer at the hairline
    old = bpy.data.objects.get("NapeHair")
    if old is not None:
        od = old.data; bpy.data.objects.remove(old); bpy.data.hair_curves.remove(od)
    mat = bpy.data.materials.get("PonyHair") or mhlib.hair_bsdf_material("PonyHair")
    ob = mhlib._curves("NapeHair", [P["points"]] * len(strands), X.ravel().tolist(), rad.tolist(), mat, rig, bone=None)
    at = ob.data.attributes
    for j in range(3): at.new("bind_v%d" % j, "INT", "POINT").data.foreach_set("value", vi[:, j].tolist())
    at.new("bind_w", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", w.ravel().tolist())
    at.new("bind_off", "FLOAT", "POINT").data.foreach_set("value", off.tolist())
    ob["bind_surface"] = ai.name
    return len(strands)

def _bra_panels(body, am, rig, skin):
    """The GLB's arms hung fused to its sides, and its bra went with them down to 6 cm under the armpit: with the arms
    raised (downward-facing dog) a window of our side showed in each armhole. There our skin is painted as the bra, up
    to PANEL_DROP under the crease of our armpit: between the GLB's bra in front and behind at each height, above its
    band (rest pose, the rig's space). Point attribute 'brapanel' (the height under that line, in cm: linear over
    each face, so the edge stays straight however coarse our mesh), read by the Skin material's BraPanel* nodes; its
    colour is the GLB's bra's by the armholes. Returns the painted vertices per side."""
    B = rig.data.bones; to_rig = np.array(rig.matrix_world.inverted())
    P = _co(body) @ to_rig[:3, :3].T + to_rig[:3, 3]
    names = [g.name for g in body.vertex_groups if g.name in B]; W = _dense_weights(body, names, rig)
    tot = np.maximum(W.sum(1), 1e-6)
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    opq = (_get_attr(am, "isbra") > 0.5) & (_get_attr(am, "aifade") > 0.9)
    zlo = co[opq & (np.abs(co[:, 0]) > 0.09), 2].min() + 0.03                    # well above the band's lower edge
    z0 = zlo - 0.1; nb = 200; k = np.clip(((P[:, 2] - z0) / 0.005).astype(int), 0, nb - 1)
    val = np.full(len(P), -1.0); out = {}; lines = []
    for s, sg in (("L", 1.0), ("R", -1.0)):
        ub = B["upperarm01." + s]; chain = {ub.name} | {b.name for b in ub.children_recursive}
        arm = W[:, [j for j, nm in enumerate(names) if nm in chain]].sum(1) / tot
        line = P[(arm > 0.4) & (arm < 0.6) & (sg * P[:, 0] > 0.05) & (P[:, 2] < ub.head_local.z), 2].min() - PANEL_DROP
        ob = opq & (sg * co[:, 0] > 0.05); kb = np.clip(((co[ob, 2] - z0) / 0.005).astype(int), 0, nb - 1)
        ymin = np.full(nb, np.inf); ymax = np.full(nb, -np.inf)
        np.minimum.at(ymin, kb, co[ob, 1]); np.maximum.at(ymax, kb, co[ob, 1])
        reg = ((sg * P[:, 0] > 0.07) & (sg * P[:, 0] < 0.16) & (P[:, 2] > zlo) & (P[:, 2] < line + 0.03)
               & (ymin[k] + 0.005 < P[:, 1]) & (P[:, 1] < ymax[k] - 0.005))
        val[reg] = np.clip((line - P[reg, 2]) / 0.01, -1, 1); out[s] = int((val[reg] > 0).sum()); lines.append(line)
    _set_attr(body.data, "brapanel", val)
    rgb = _vertex_rgb(am)[opq & (np.abs(co[:, 0]) > 0.09) & (co[:, 2] > min(lines) - 0.08) & (co[:, 2] < max(lines) + 0.04)]
    c = np.median(rgb, 0); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    nt = skin.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    def node(kind, name):
        n = nt.nodes.get(name)
        if n is None: n = nt.nodes.new(kind); n.name = name
        return n
    if nt.nodes.get("BraPanelF") is None:      # fabric over the skin's colour, roughness, subsurface and pores
        at = node("ShaderNodeAttribute", "BraPanelAttr"); at.attribute_name = "brapanel"
        mr = node("ShaderNodeMapRange", "BraPanelF"); mr.clamp = True; f = mr.outputs["Result"]
        nt.links.new(at.outputs["Fac"], mr.inputs["Value"])
        mc = node("ShaderNodeMix", "BraPanelColor"); mc.data_type = "RGBA"; nt.links.new(f, mc.inputs[0])
        nt.links.new(bs.inputs["Base Color"].links[0].from_socket, mc.inputs[6]); nt.links.new(mc.outputs[2], bs.inputs["Base Color"])
        mg = node("ShaderNodeMix", "BraPanelRough"); mg.data_type = "FLOAT"; mg.inputs[3].default_value = 0.55
        r = bs.inputs["Roughness"]
        if r.links: nt.links.new(r.links[0].from_socket, mg.inputs[2])
        else: mg.inputs[2].default_value = r.default_value
        nt.links.new(f, mg.inputs[0]); nt.links.new(mg.outputs[0], r)
        ss = node("ShaderNodeMath", "BraPanelSSS"); ss.operation = "MULTIPLY_ADD"
        w = bs.inputs["Subsurface Weight"].default_value; ss.inputs[1].default_value = -w; ss.inputs[2].default_value = w
        nt.links.new(f, ss.inputs[0]); nt.links.new(ss.outputs[0], bs.inputs["Subsurface Weight"])
        geo = node("ShaderNodeNewGeometry", "BraPanelGeo"); mn = node("ShaderNodeMix", "BraPanelNormal"); mn.data_type = "VECTOR"
        nrm = bs.inputs["Normal"]
        nt.links.new(f, mn.inputs[0]); nt.links.new(nrm.links[0].from_socket if nrm.links else geo.outputs["Normal"], mn.inputs[4])
        nt.links.new(geo.outputs["Normal"], mn.inputs[5]); nt.links.new(mn.outputs[1], bs.inputs["Normal"])
    e = PANEL_EDGE / 0.01 / 2; mr = nt.nodes["BraPanelF"]; mr.inputs["From Min"].default_value = -e; mr.inputs["From Max"].default_value = e
    skin["bra_panel"] = [float(c) for c in lin]; panel_light(rig)
    return out

def panel_light(rig):
    """The bra panel's colour (_bra_panels) for the pose the character is in: PANEL_TINT in full where the upper arms
    hang beside the torso, over the panel, none where they are raised (PANEL_ARMS: their mean angle from the torso's
    downward axis). mhpose.ground() calls it after every pose."""
    sk = bpy.data.materials.get("Skin")
    if sk is None or "bra_panel" not in sk: return None
    M = rig.matrix_world; P = rig.pose.bones
    down = (M @ P["spine05"].head - M @ P["neck01"].head).normalized()
    ang = np.mean([math.degrees((M @ P["upperarm01." + s].tail - M @ P["upperarm01." + s].head).angle(down)) for s in "LR"])
    k = 1.0 - _smooth((ang - PANEL_ARMS[0]) / (PANEL_ARMS[1] - PANEL_ARMS[0]))
    tint = 1.0 + k * (np.array(PANEL_TINT) - 1.0)
    sk.node_tree.nodes["BraPanelColor"].inputs[7].default_value = (*(np.array(sk["bra_panel"]) * tint), 1)
    return round(float(ang), 1), round(float(k), 2)

def _smooth_bra(am):
    """The GLB's bra had pits, a vertex or a few 0.5-2 mm under their neighbours: dark specks on the cups in any light
    (the texture there is clean). Taubin-smoothed (BRA_SMOOTH) where it is surely bra and opaque, its texture seams
    welded, and its loops' normals blended to the smoothed surface's. Rest pose. Returns the vertices moved over 0.1 mm."""
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    w = _smooth((_get_attr(am, "isbra") - 0.5) / 0.3) * _smooth((_get_attr(am, "aifade") - 0.9) / 0.1)
    _, first, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); m = inv.max() + 1
    ed = np.empty(len(am.edges) * 2, np.int64); am.edges.foreach_get("vertices", ed); e = inv[ed.reshape(-1, 2)]
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0); a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    deg = np.maximum(np.bincount(a, minlength=m), 1); wv = np.bincount(inv, weights=w, minlength=m) / np.bincount(inv, minlength=m)
    V = co[first].copy(); n, lam, mu = BRA_SMOOTH
    for _ in range(n):
        for f in (lam, mu):
            avg = np.stack([np.bincount(a, weights=V[b, k], minlength=m) for k in range(3)], 1) / deg[:, None]
            V += (f * wv)[:, None] * (avg - V)
    new = V[inv]; moved = int((np.linalg.norm(new - co, axis=1) > 1e-4).sum())
    am.vertices.foreach_set("co", new.ravel()); am.update()
    vn = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("normal", vn); vn = vn.reshape(-1, 3)
    gn = np.stack([np.bincount(inv, weights=vn[:, k], minlength=m) for k in range(3)], 1)
    gn /= np.maximum(np.linalg.norm(gn, axis=1), 1e-9)[:, None]
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
    am.calc_normals_split(); ln = np.empty(len(am.loops) * 3); am.loops.foreach_get("normal", ln); ln = ln.reshape(-1, 3)
    wl = w[vi][:, None]; ln = ln * (1 - wl) + gn[inv[vi]] * wl; ln /= np.linalg.norm(ln, axis=1)[:, None]
    am.normals_split_custom_set(ln.tolist()); am.update()
    return moved

def _lift_bra(am, body, to_rig):
    """The GLB's bra stands BRA_LIFT off our skin (rest pose, along our surface's normal; by how surely it is bra), as
    fabric does. Its narrow straps lay on the skin: over the shoulders only a vertex or two of ours fit under one, and
    our subdivided surface rose from them to the free ones beside it through the strap's outer edge (skin-coloured
    patches and flaps on the strap's top). Over the shoulders, above the shoulder joints, the straps stand STRAP_LIFT
    further off (the shoulder's skin still showed through the strap's top in a notch, 1 mm proud of it). The lift
    is smoothed along the surface (LIFT_BLUR): by vertex, its step followed the triangles' zigzag along the bra's
    edge while the colour's edge runs smooth (ai_texture.bra_rim), a pale, ragged rim catching the light."""
    from mathutils.bvhtree import BVHTree
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    w = _surface_blur(am, co, _smooth((_get_attr(am, "isbra") - 0.3) / 0.4), LIFT_BLUR); idx = np.nonzero(w > 0.01)[0]
    B = bpy.data.objects["Rig"].data.bones; z_sh = max(B["upperarm01." + s].head_local.z for s in "LR")
    lift = BRA_LIFT + STRAP_LIFT * _smooth((co[:, 2] - z_sh) / 0.03)
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(to_rig @ body.matrix_world); tree = BVHTree.FromBMesh(bm); bm.free()
    for i in idx:
        q, n, _, _ = tree.find_nearest(Vector(co[i]))
        if q is not None: co[i] += np.array(n) * lift[i] * w[i]
    am.vertices.foreach_set("co", co.ravel()); am.update()
    return len(idx)

def _fade_strays(am, body, to_rig, nz, z_sh):
    """Below the neck, GLB vertices standing more than STRAY_OFF off our (pressed) skin: half-faded ones fade out,
    and the straps' over the shoulders (above the shoulder joints, `z_sh`) are pressed back down to it, the skin
    cut from their edges' triangles (bracut) with them. Laid only partly onto our surface (_onto_ours), single
    vertices stood up as fins, and each strap's edge rose off the shoulder's curve: over each strap's top, a horn
    above the shoulder's outline. The strap's edge (bracut) is pressed further, to STRAY_EDGE: at STRAY_OFF, above
    the strap itself, its half-faded skin stood out level past the shoulder's slope, a pale tab by the strap's top
    (and faded, the same tab half transparent: its triangles' other corners are opaque). Returns how many of each."""
    from mathutils.bvhtree import BVHTree
    fade = _get_attr(am, "aifade"); bra = _get_attr(am, "isbra"); cut = _get_attr(am, "bracut")
    co = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(to_rig @ body.matrix_world); tree = BVHTree.FromBMesh(bm); bm.free()
    faded, pressed = [], 0
    for i in np.nonzero((fade > 0.0) & (co[:, 2] < nz + 0.03))[0]:
        strap = (bra[i] > 0.3 or cut[i] > 0.5) and co[i, 2] > z_sh
        if fade[i] >= 0.999 and not strap: continue
        q, n, _, _ = tree.find_nearest(Vector(co[i]))
        if q is None: continue
        h = (Vector(co[i]) - q).dot(n); off = STRAY_EDGE if strap and cut[i] > 0.5 else STRAY_OFF
        if h <= off: continue
        if strap: co[i] -= np.array(n) * (h - off); pressed += 1
        else: faded.append(i)
    fade[faded] = 0.0; _set_attr(am, "aifade", fade); am.vertices.foreach_set("co", co.ravel()); am.update()
    return {"faded": len(faded), "pressed": pressed}

def _shrink(me, mask, rings):
    """`mask` less its outer `rings` rings of vertices (a Mask modifier drops every face with a masked vertex)."""
    ed = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2); mask = mask.copy()
    for _ in range(rings):
        bad = np.zeros(len(mask), bool); np.logical_or.at(bad, ed[:, 0], ~mask[ed[:, 1]]); np.logical_or.at(bad, ed[:, 1], ~mask[ed[:, 0]])
        mask &= ~bad
    return mask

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

def _bra_cut_alpha(nt, fade):
    """fade x (1 - bracut x skin-coloured texel): the bra's edges cut out of the texture (_bra_edge_zone)."""
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    def node(kind, name, **kw):
        n = nt.nodes.get(name) or nt.nodes.new(kind); n.name = name
        for k, v in kw.items(): setattr(n, k, v)
        return n
    sep = node("ShaderNodeSeparateColor", "BraCutRGB"); nt.links.new(tex.outputs["Color"], sep.inputs[0])
    d = node("ShaderNodeMath", "BraCutBG", operation="SUBTRACT"); nt.links.new(sep.outputs[2], d.inputs[0]); nt.links.new(sep.outputs[1], d.inputs[1])
    sk = node("ShaderNodeMapRange", "BraCutSkin", clamp=True); nt.links.new(d.outputs[0], sk.inputs["Value"])
    sk.inputs["From Min"].default_value, sk.inputs["From Max"].default_value = BRA_TEXEL
    sk.inputs["To Min"].default_value, sk.inputs["To Max"].default_value = 1.0, 0.0
    zone = node("ShaderNodeAttribute", "BraCutAttr", attribute_name="bracut")
    cut = node("ShaderNodeMath", "BraCut", operation="MULTIPLY"); nt.links.new(sk.outputs[0], cut.inputs[0]); nt.links.new(zone.outputs["Fac"], cut.inputs[1])
    keep = node("ShaderNodeMath", "BraKeep", operation="SUBTRACT"); keep.inputs[0].default_value = 1.0; nt.links.new(cut.outputs[0], keep.inputs[1])
    out = node("ShaderNodeMath", "BraCutAlpha", operation="MULTIPLY"); nt.links.new(fade, out.inputs[0]); nt.links.new(keep.outputs[0], out.inputs[1])
    return out.outputs[0]

def _backface_fill(am, nt, bs):
    """The GLB is a shell with slits and pinholes, most at its hairline: round the dome closing the ponytail's opening
    and between its hair cap and the skin. Through them the far side of its inside showed: unlit, as black specks, or
    lit through the opening, as a fan of skin-coloured streaks under the hair. Its back faces now glow in its hair's
    colour (the dome's, linear), dimmed (BACK_GLOW), and keep the front's alpha: a slit reads as hair. The bra's glow
    in its own colour: its inside shows by the armpits, and there hair's brown read as tufts of hair."""
    def node(kind, name):
        n = nt.nodes.get(name) or nt.nodes.new(kind); n.name = name; return n
    c = np.median(_vertex_rgb(am)[_get_attr(am, "dome") > 0.5], 0); c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    geo = node("ShaderNodeNewGeometry", "BackGeo"); em = node("ShaderNodeEmission", "BackGlow")
    for lk in em.inputs["Color"].links: nt.links.remove(lk)
    em.inputs["Strength"].default_value = BACK_GLOW
    isb = node("ShaderNodeAttribute", "BackBraAttr"); isb.attribute_name = "isbra"
    fb = node("ShaderNodeMapRange", "BackBra"); fb.clamp = True; fb.inputs["From Min"].default_value = 0.3; fb.inputs["From Max"].default_value = 0.7
    nt.links.new(isb.outputs["Fac"], fb.inputs["Value"])
    mc = node("ShaderNodeMix", "BackColor"); mc.data_type = "RGBA"; mc.inputs[6].default_value = (*c, 1)
    nt.links.new(fb.outputs["Result"], mc.inputs[0]); nt.links.new(bs.inputs["Base Color"].links[0].from_socket, mc.inputs[7])
    nt.links.new(mc.outputs[2], em.inputs["Color"])
    tp = node("ShaderNodeBsdfTransparent", "BackClear"); cl = node("ShaderNodeMixShader", "BackAlpha")
    nt.links.new(bs.inputs["Alpha"].links[0].from_socket, cl.inputs[0]); nt.links.new(tp.outputs[0], cl.inputs[1]); nt.links.new(em.outputs[0], cl.inputs[2])
    mx = node("ShaderNodeMixShader", "BackFill"); nt.links.new(geo.outputs["Backfacing"], mx.inputs[0])
    nt.links.new(bs.outputs[0], mx.inputs[1]); nt.links.new(cl.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs["Surface"])

def attach(ai, hf):
    """Seam fades as alpha, mask what the GLB covers, hide our head and bra, tone our skin, tie our ponytail on."""
    import mhlib, mhpose
    from mathutils.bvhtree import BVHTree
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]; am = ai.data
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    mat = am.materials[0]; nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.get("AIFade") or nt.nodes.new("ShaderNodeAttribute"); at.name = "AIFade"; at.attribute_name = "aifade"
    nt.links.new(_bra_cut_alpha(nt, at.outputs["Fac"]), bs.inputs["Alpha"]); mat.blend_method = "HASHED"
    bs.inputs["Roughness"].default_value = 0.55
    evened = _even_lips(am, mhlib.eye_level(body)[0])
    lips = {**_clean_texture(ai, bs.inputs["Base Color"].links[0].from_node, mhlib.eye_level(body)[0]), "lips_evened": evened}
    _hair_shine(bs)
    shelf = _flatten_nape_shelf(am, rig)
    to_rig = rig.matrix_world.inverted(); hc = to_rig @ Vector(hf["head_c"])
    settled = _settle_top_strands(am, hc)
    flaps = _fold_tie_flaps(am, rig, hc)
    loose = _drop_loose(am)
    nape = _tint_nape(am, rig, bs)
    sk = bpy.data.materials["Skin"]; snt = sk.node_tree; sb = next(n for n in snt.nodes if n.type == "BSDF_PRINCIPLED")
    if snt.nodes.get("AITone") is None and sb.inputs["Base Color"].links:
        src = sb.inputs["Base Color"].links[0].from_socket
        tn = snt.nodes.new("ShaderNodeMix"); tn.name = "AITone"; tn.data_type = "RGBA"; tn.blend_type = "MULTIPLY"
        tn.inputs[0].default_value = 1.0; tn.inputs[7].default_value = (*BODY_TONE, 1)
        snt.links.new(src, tn.inputs[6]); snt.links.new(tn.outputs[2], sb.inputs["Base Color"])
    panels = _bra_panels(body, am, rig, sk)
    # what the opaque GLB covers (rest pose: both in the rig's rest space): along each of our vertices' normals, the
    # GLB's surface within COVER_NEAR is opaque. (Testing for nearby opaque GLB vertices instead hid our shoulder next
    # to the GLB's bra strap, where the GLB's own skin had faded out and been deleted: a hole showing its inside.)
    smoothed = _smooth_bra(am)
    lifted = _lift_bra(am, body, to_rig)
    fade = _get_attr(am, "aifade")
    vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
    ls = np.empty(len(am.polygons), np.int64); am.polygons.foreach_get("loop_start", ls)
    face_fade = np.minimum.reduceat(fade[vi], ls)
    ring = (_get_attr(am, "bracut") > 0.5) & (_get_attr(am, "isbra") <= 0.3)     # skin cut from the bra's edge's triangles:
    edge_face = np.maximum.reduceat(ring[vi].astype(np.int8), ls) > 0; face_cover = np.where(edge_face, 0.0, face_fade)
    # the band's hem is where the GLB's mesh ends (no cut texels): our back under it is pressed in all the way. Only
    # EDGE_DEPTH under the hem's 2-4 cm triangles, it rose through the band's lowest 5 mm over the back (a step at
    # each end of the overlap, the review said)
    aco = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", aco); aco = aco.reshape(-1, 3)
    abra = _get_attr(am, "isbra"); lt = np.empty(len(am.polygons), np.int64); am.polygons.foreach_get("loop_total", lt)
    fc = np.add.reduceat(aco[vi], ls) / lt[:, None]; fb = np.add.reduceat(abra[vi], ls) / lt
    hem = (fb > 0.5) & (fc[:, 2] < _band_bottom(aco, abra)(fc) + HEM_BAND); shallow = edge_face & ~hem
    bm = bmesh.new(); bm.from_mesh(am); tree = BVHTree.FromBMesh(bm); bm.free()
    bangs = _tint_bangs(am, hc, mhlib.eye_level(body)[0], tree, bs)
    _backface_fill(am, nt, bs)
    def covered(ob):           # shrunk by COVER_RINGS: our faces are ~1 cm, and masking one at the GLB's edge cut a
        M = to_rig @ ob.matrix_world; R3 = M.to_3x3()                  # jagged hole that showed the GLB's inside
        hid = np.zeros(len(ob.data.vertices), bool)
        for v in ob.data.vertices:
            n = (R3 @ v.normal).normalized(); h = tree.ray_cast(M @ v.co - n * COVER_NEAR, n, 2 * COVER_NEAR)
            hid[v.index] = h[0] is not None and face_cover[h[2]] > 0.99
        return np.nonzero(_shrink(ob.data, hid, COVER_RINGS))[0].tolist()
    B = rig.data.bones; z_sh = (rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)).z
    Pb = _co(body)
    above = Pb[:, 2] > z_sh + 0.022 + 0.9 * np.maximum(0.0, np.abs(Pb[:, 0]) - 0.032)                  # our neck and head,
    Pr = Pb @ np.array(to_rig)[:3, :3].T + np.array(to_rig)[:3, 3]          # where the GLB's surface nearest them is
    for i in np.nonzero(above)[0]: above[i] = face_cover[tree.find_nearest(Vector(Pr[i]))[2]] > 0.99  # opaque: beside
    above = _shrink(body.data, above, COVER_RINGS)          # the straps its skin is gone, and our shoulders showed a hole
    lg = bpy.data.objects.get("Leggings")
    info = {**lips, "nape_shelf": shelf, "top_strands_settled": settled, "tie_flaps": flaps, "loose_dropped": loose, "nape_tinted": nape, "bangs_tinted": bangs, "bra_smoothed": smoothed, "bra_lifted": lifted, "bra_panels": panels, "conformed": {"Body": _conform(body, tree, face_fade, to_rig, above, shallow=shallow)}}
    if lg is not None: info["conformed"]["Leggings"] = _conform(lg, tree, face_fade, to_rig, np.zeros(len(lg.data.vertices), bool), shallow=shallow)
    hidden = set(covered(body)) | set(np.nonzero(above)[0].tolist()) | set(mhlib.covered_by(body, ["Leggings"]))
    info["body_masked"] = _mask(body, "covered", sorted(hidden))
    info["strays"] = _fade_strays(am, body, to_rig, B["neck01"].head_local.z, (to_rig @ Vector((0, 0, z_sh))).z)
    if lg is not None: info["leggings_masked"] = _mask(lg, "aicovered", covered(lg))
    for n in HEAD_PARTS + BRA_PARTS:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True
    # our ponytail starts on the GLB's hair, where ours started on our head, in the same direction
    if "pony_tie" in rig.keys():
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
        info["nape_hair"] = _nape_hair(ai, rig, hc, tree)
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
    import ai_trim
    info["binding"] = ai_trim.build(ai, rig)              # the bra's edges bound (its own object), the GLB's cut under them
    return info
