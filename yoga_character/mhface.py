"""Face realism on top of the MakeHuman base (called from mhlib.build_full).

No photograph is used for colour: the skin is the MakeHuman texture plus colour zones (lips, blush, eye area)
built from the texture itself and from rest-pose vertex masks, so nothing can smear when the face moves.

- skin_zones / skin_shading : lip colour and moisture, cheek and nose blush, warmer skin around the eyes
- eyeball_material / add_cornea : matte iris recoloured to a natural brown, bright sclera, and the MakeHuman
  outer eye shell used as a wet cornea (Fresnel reflection only) so the key light gives a small catchlight
- soften_lashes : upper lashes kept, lower lashes mostly faded
- mouth_inner : dark-rose strip behind the lip line, so a closed mouth never shows a black gap
"""
import bpy, bmesh, math, os
from mathutils import Vector

SKIN_TINT = (1.02, 1.06, 1.21)            # linear multiplier on the MakeHuman skin texture (fair, warm like the reference)
LIP_COLOR = (0.53, 0.14, 0.15)            # linear rose the lips are pulled toward
LIP_STRENGTH = 0.80
LIP_ROUGHNESS = 0.30
SKIN_FLAT = (0.80, 0.48, 0.32)            # mean linear skin tone of the texture's cheeks
SKIN_MOTTLE = 0.07                        # depth of the faint red mottling over the whole skin
LIP_LINES = 0.5                           # strength of the fine vertical lip creases
BODY_EVEN = 0.35                          # same evening-out for the body skin, so face and body have one tone
SKIN_EVEN = 0.60                          # how far the face is evened out toward SKIN_FLAT (the texture has baked shading)
BLUSH_TINT, BLUSH_STRENGTH = (1.0, 0.84, 0.84), 0.75
EYE_SHADE_TINT, EYE_SHADE_STRENGTH = (0.92, 0.85, 0.83), 0.55
LINER_COLOR, LINER_STRENGTH = (0.035, 0.020, 0.014), 1.0     # soft dark-brown line along the upper lashes
BROW_POWDER_TINT, BROW_POWDER_STRENGTH = (0.62, 0.50, 0.44), 0.45
BRIDGE_GLOSS = 0.35                       # share of the sheen on the bridge of the nose (1 gave a bright stripe down the nose)
GLOSS_DROP = 0.16                         # roughness removed where the skin is naturally shinier
SKIN_BASE_ROUGHNESS = None                # None keeps the noise-driven roughness from mhlib.realism_materials
IRIS_HSV = (0.53, 0.95, 1.45)             # hue shift (0.5 = none), saturation, value applied to the red-brown iris
SCLERA_GAIN = (1.12, 1.09, 1.04)          # off-white and slightly warm: a bright blue-white sclera makes the eyes stare
LOWER_LASH_ALPHA, UPPER_LASH_ALPHA = 0.10, 0.45     # the textured lash cards stay only as a soft base under the strand lashes
LASHES = dict(upper=130, lower=36, upper_len=0.92, lower_len=0.55, radius=0.000070, curl=0.0016, clump=0.55)


def _principled(m):
    return next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

def _attr(me, name):
    return me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT")

def _smooth(x, lo, hi):
    t = max(0.0, min(1.0, (x - lo) / (hi - lo))); return t * t * (3 - 2 * t)

def _math(nt, op, a=None, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.links.new(v, n.inputs[i])
    return n.outputs[0]

def _mix(nt, fac, a, b, blend="MIX"):
    n = nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = blend
    for sock, v in ((n.inputs[0], fac), (n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(v, (int, float)): sock.default_value = v
        elif isinstance(v, tuple): sock.default_value = (*v, 1) if len(v) == 3 else v
        else: nt.links.new(v, sock)
    return n.outputs[2]

def _islands(bm):
    seen, out = set(), []
    for v in bm.verts:
        if v in seen: continue
        st, cur = [v], []; seen.add(v)
        while st:
            a = st.pop(); cur.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen: seen.add(b); st.append(b)
        out.append(cur)
    return out


# ------------------------------------------------------------------ landmarks on the rest mesh
def face_points(body, rig):
    """Rest-pose landmarks (mesh-local): mouth centre and half width, eye centres, nose tip."""
    import mhlib
    B = rig.data.bones
    up, lo, cl = B["oris05"].tail_local, B["oris01"].tail_local, B["oris03.L"].tail_local
    ez, ey = mhlib.eye_level(body)
    eyes = bpy.data.objects["Eyes"]
    xs = [v.co.x for v in eyes.data.vertices if v.co.x > 0]
    mc = (up + lo) / 2
    mid = [v.co for v in body.data.vertices if abs(v.co.x) < 0.004 and mc.z + 0.008 < v.co.z < ez - 0.008 and v.co.y < ey + 0.02]
    nose = min(mid, key=lambda c: c.y)
    return dict(mouth=mc, mouth_half=abs(cl.x), ez=ez, ey=ey, ex=sum(xs) / len(xs), nose=nose.copy())


# ------------------------------------------------------------------ skin
def skin_zones(body, rig):
    """Per-vertex masks in the rest pose: lipgate (loose ellipse around the mouth), blush, eyeshade."""
    me = body.data; F = face_points(body, rig)
    mc, ez, ey, ex, nose = F["mouth"], F["ez"], F["ey"], F["ex"], F["nose"]
    hw, hh = F["mouth_half"] + 0.012, 0.017
    names = ("lipgate", "blush", "eyeshade", "facegate")
    for n in names: _attr(me, n)                                  # create first: adding an attribute invalidates earlier handles
    gate, blush, shade, face = (me.attributes[n] for n in names)
    chin_z = min((v.co.z for v in me.vertices if abs(v.co.x) < 0.004 and mc.z - 0.06 < v.co.z < mc.z and v.co.y < ey + 0.02), default=mc.z - 0.04)
    cheek_z = ez - 0.036; cheek_x = ex + 0.014
    for v in me.vertices:
        c = v.co; g = b = s = 0.0
        if c.y < ey + 0.06 and c.z > mc.z - 0.06:
            e = ((c.x - mc.x) / hw) ** 2 + ((c.z - mc.z) / hh) ** 2
            if c.y < mc.y + 0.02: g = 1.0 - _smooth(e, 1.0, 1.7)
            front = _smooth(-v.normal.y, 0.15, 0.55)
            ax = abs(c.x)
            b = math.exp(-(((ax - cheek_x) / 0.021) ** 2 + ((c.z - cheek_z) / 0.017) ** 2)) * front
            b = max(b, 0.45 * math.exp(-((c - nose).length / 0.011) ** 2))
            s = math.exp(-(((ax - ex) / 0.023) ** 2 + ((c.z - ez) / 0.014) ** 2)) * front
        f = (1 - _smooth(c.y, ey + 0.040, ey + 0.075)) * _smooth(c.z, chin_z - 0.035, chin_z - 0.005) * (1 - _smooth(c.z, ez + 0.075, ez + 0.10))
        gate.data[v.index].value = g; blush.data[v.index].value = b; shade.data[v.index].value = s; face.data[v.index].value = f
    lip_mask(body)
    return F


def lip_mask(body):
    """Vertex mask "lipmask": how lip-coloured the skin texture is at each vertex near the mouth (5x5 pixel average).
    Per-pixel, the same test gave the lips a blotchy, smudged outline; per vertex the edge follows the mesh's lip border."""
    import numpy as np
    me = body.data; _attr(me, "lipmask")
    mat = bpy.data.materials.get("Skin")
    tex = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("young_")), None) if mat else None
    if tex is None: return 0
    im = tex.image; W, H = im.size; px = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(H, W, 4)
    gate = me.attributes["lipgate"]; uvl = me.uv_layers.active.data
    acc = {}
    for loop in me.loops:
        v = loop.vertex_index
        if gate.data[v].value <= 0.0 or v in acc: continue
        u, w = uvl[loop.index].uv; x = int(u * W) % W; y = int(w * H) % H
        blk = (px[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3, :3].reshape(-1, 3) ** 2.2).mean(0)    # pixels are sRGB-encoded: linearise first
        ratio = blk[1] / max(blk[0], 1e-4)                         # green / red (linear): low on the lips
        acc[v] = _smooth(0.50 - ratio, 0.0, 0.14) * gate.data[v].value
    lm = me.attributes["lipmask"]
    for v, val in acc.items(): lm.data[v].value = val
    return len(acc)

def skin_shading():
    """Colour zones on the Skin material. Run after mhlib.realism_materials() (it sets up AO and roughness)."""
    m = bpy.data.materials["Skin"]; nt = m.node_tree; b = _principled(m)
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n.image.name.startswith("young_"))
    col = b.inputs["Base Color"].links[0].from_socket
    if nt.nodes.get("FaceMix") is None:                      # the photo path applies its own tint
        col = _mix(nt, 1.0, col, SKIN_TINT, "MULTIPLY")
    # lips: where the texture itself is lip-coloured (green/red ratio), inside the mouth gate
    sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex.outputs["Color"], sep.inputs[0])
    ratio = _math(nt, "DIVIDE", sep.outputs[1], sep.outputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True
    mr.inputs[1].default_value = 0.50; mr.inputs[2].default_value = 0.36; mr.inputs[3].default_value = 0.0; mr.inputs[4].default_value = 1.0
    nt.links.new(ratio, mr.inputs[0])
    gate = nt.nodes.new("ShaderNodeAttribute"); gate.attribute_name = "lipmask"      # per-vertex version of the same test (lip_mask)
    lip = gate.outputs["Fac"]
    fg = nt.nodes.new("ShaderNodeAttribute"); fg.attribute_name = "facegate"       # even out the baked shading of the face texture
    even = _math(nt, "MULTIPLY", _math(nt, "SUBTRACT", 1.0, lip),                # the face fully, the body partly: the body texture
                 _math(nt, "ADD", BODY_EVEN, _math(nt, "MULTIPLY", fg.outputs["Fac"], SKIN_EVEN - BODY_EVEN)))    # is a shade more tanned than the face
    flat = tuple(a * b for a, b in zip(SKIN_FLAT, SKIN_TINT)) if nt.nodes.get("FaceMix") is None else SKIN_FLAT
    col = _mix(nt, even, col, flat)
    if SKIN_MOTTLE:                                           # faint uneven redness, as real skin has: perfectly even skin reads as plastic
        tcm = nt.nodes.new("ShaderNodeTexCoord"); nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 300.0; nz.inputs["Detail"].default_value = 4.0; nz.inputs["Roughness"].default_value = 0.65
        nt.links.new(tcm.outputs["Generated"], nz.inputs["Vector"])      # rest coordinates: the pattern moves with the skin
        mo = nt.nodes.new("ShaderNodeMapRange"); mo.clamp = True
        mo.inputs[1].default_value = 0.38; mo.inputs[2].default_value = 0.66; mo.inputs[3].default_value = 0.0; mo.inputs[4].default_value = SKIN_MOTTLE
        nt.links.new(nz.outputs["Fac"], mo.inputs[0])
        col = _mix(nt, mo.outputs[0], col, (1.0, 0.80, 0.78), "MULTIPLY")
    col = _mix(nt, _math(nt, "MULTIPLY", lip, LIP_STRENGTH), col, LIP_COLOR)
    bl = nt.nodes.new("ShaderNodeAttribute"); bl.attribute_name = "blush"
    col = _mix(nt, _math(nt, "MULTIPLY", bl.outputs["Fac"], BLUSH_STRENGTH), col, BLUSH_TINT, "MULTIPLY")
    es = nt.nodes.new("ShaderNodeAttribute"); es.attribute_name = "eyeshade"
    col = _mix(nt, _math(nt, "MULTIPLY", es.outputs["Fac"], EYE_SHADE_STRENGTH), col, EYE_SHADE_TINT, "MULTIPLY")
    bw = nt.nodes.new("ShaderNodeAttribute"); bw.attribute_name = "browzone"
    col = _mix(nt, _math(nt, "MULTIPLY", bw.outputs["Fac"], BROW_POWDER_STRENGTH), col, BROW_POWDER_TINT, "MULTIPLY")
    ln = nt.nodes.new("ShaderNodeAttribute"); ln.attribute_name = "lashline"
    col = _mix(nt, _math(nt, "MULTIPLY", ln.outputs["Fac"], LINER_STRENGTH), col, LINER_COLOR)
    nt.links.new(col, b.inputs["Base Color"])
    rl = b.inputs["Roughness"].links
    rough = rl[0].from_socket if rl else b.inputs["Roughness"].default_value
    rm = nt.nodes.new("ShaderNodeMix"); rm.data_type = "FLOAT"
    nt.links.new(lip, rm.inputs[0]); rm.inputs[3].default_value = LIP_ROUGHNESS
    if isinstance(rough, float): rm.inputs[2].default_value = rough
    else: nt.links.new(rough, rm.inputs[2])
    gz = nt.nodes.new("ShaderNodeAttribute"); gz.attribute_name = "gloss"
    nt.links.new(_math(nt, "SUBTRACT", rm.outputs[0], _math(nt, "MULTIPLY", gz.outputs["Fac"], GLOSS_DROP)), b.inputs["Roughness"])
    if LIP_LINES:                                             # fine vertical creases: smooth lips look painted on
        tcl = nt.nodes.new("ShaderNodeTexCoord"); wv = nt.nodes.new("ShaderNodeTexWave"); wv.wave_type = "BANDS"; wv.bands_direction = "Y"
        wv.inputs["Scale"].default_value = 420.0; wv.inputs["Distortion"].default_value = 3.0; wv.inputs["Detail"].default_value = 2.0
        wv.inputs["Detail Scale"].default_value = 2.0
        nt.links.new(tcl.outputs["UV"], wv.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Distance"].default_value = 0.0004
        nt.links.new(_math(nt, "MULTIPLY", lip, LIP_LINES), bp.inputs["Strength"]); nt.links.new(wv.outputs["Fac"], bp.inputs["Height"])
        nl = b.inputs["Normal"].links
        if nl: nt.links.new(nl[0].from_socket, bp.inputs["Normal"])
        nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])


# ------------------------------------------------------------------ eyes
def eyeball_material():
    import mhlib
    m = bpy.data.materials.new("Eyes"); m.use_nodes = True; nt = m.node_tree; b = _principled(m)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = mhlib.img(os.path.join(mhlib.ASSETS, "eyes/materials/brown_eye.png"))
    sep = nt.nodes.new("ShaderNodeSeparateColor"); sep.mode = "HSV"; nt.links.new(t.outputs["Color"], sep.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True            # iris = the saturated part of the texture
    mr.inputs[1].default_value = 0.45; mr.inputs[2].default_value = 0.75
    nt.links.new(sep.outputs[1], mr.inputs[0])
    dark = nt.nodes.new("ShaderNodeMapRange"); dark.clamp = True        # the pupil is black, not saturated: count it as iris too,
    dark.inputs[1].default_value = 0.30; dark.inputs[2].default_value = 0.12   # or it gets the sclera's sheen and turns grey
    dark.inputs[3].default_value = 0.0; dark.inputs[4].default_value = 1.0
    nt.links.new(sep.outputs[2], dark.inputs[0])
    iris = _math(nt, "MAXIMUM", mr.outputs[0], dark.outputs[0])
    hs = nt.nodes.new("ShaderNodeHueSaturation")
    hs.inputs["Hue"].default_value, hs.inputs["Saturation"].default_value, hs.inputs["Value"].default_value = IRIS_HSV
    nt.links.new(t.outputs["Color"], hs.inputs["Color"])
    sclera = _mix(nt, 1.0, t.outputs["Color"], SCLERA_GAIN, "MULTIPLY")
    nt.links.new(_mix(nt, iris, sclera, hs.outputs["Color"]), b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.30
    # the iris sits under the cornea: only the cornea shell reflects there; the sclera keeps a wet sheen
    nt.links.new(_math(nt, "MULTIPLY", _math(nt, "SUBTRACT", 1.0, iris), 0.5), b.inputs["Specular IOR Level"])
    nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"]); m.blend_method = "HASHED"
    return m

def add_cornea(eyes):
    """The MakeHuman high-poly eye has an outer shell (UVs in the lower-right corner of the texture).
    Give it a clear wet-surface material: Fresnel-weighted mirror reflection over full transparency."""
    m = bpy.data.materials.new("Cornea"); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL": nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    fr = nt.nodes.new("ShaderNodeFresnel"); fr.inputs["IOR"].default_value = 1.376
    gl = nt.nodes.new("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = 0.02
    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(fr.outputs[0], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(gl.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], out.inputs["Surface"])
    me = eyes.data; me.materials.append(m); idx = len(me.materials) - 1
    uvl = me.uv_layers.active.data; n = 0
    for poly in me.polygons:
        u = sum((uvl[li].uv for li in poly.loop_indices), Vector((0, 0))) / poly.loop_total
        if u.x > 0.85 and u.y < 0.15: poly.material_index = idx; n += 1
    return n

def soften_lashes(lash, body):
    """Lower lashes mostly fade out; upper lashes stay. Uses the alpha multiplier node of the lash material."""
    import mhlib
    ez, ey = mhlib.eye_level(body); me = lash.data
    low = _attr(me, "lower")
    bm = bmesh.new(); bm.from_mesh(me)
    flags = [0.0] * len(bm.verts)
    for isl in _islands(bm):
        cz = sum(v.co.z for v in isl) / len(isl)
        if cz < ez:
            for v in isl: flags[v.index] = 1.0
    bm.free()
    for i, f in enumerate(flags): low.data[i].value = f
    m = lash.data.materials[0]; nt = m.node_tree; b = _principled(m)
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "lower"
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = False
    mr.inputs[3].default_value = UPPER_LASH_ALPHA; mr.inputs[4].default_value = LOWER_LASH_ALPHA
    nt.links.new(at.outputs["Fac"], mr.inputs[0])
    nt.links.new(_math(nt, "MULTIPLY", tex.outputs["Alpha"], mr.outputs[0], clamp=True), b.inputs["Alpha"])
    for l in list(b.inputs["Base Color"].links): nt.links.remove(l)
    b.inputs["Base Color"].default_value = (0.012, 0.008, 0.006, 1)
    return int(sum(flags))


def _lash_grid(isl, bvh):
    """Rows of one lash card strip (a quad grid), root row first; columns run from the inner to the outer eye corner."""
    iset = set(isl)
    nb = {v: [e.other_vert(v) for e in v.link_edges if e.other_vert(v) in iset] for v in isl}
    corners = sorted((v for v in isl if len(nb[v]) == 2), key=lambda v: bvh.find_nearest(v.co)[3])
    if len(corners) != 4: return None
    def side(start, first):                                        # along the outline to the next corner
        path = [start, first]
        while len(nb[path[-1]]) != 2:
            cur, prev = path[-1], path[-2]
            path.append(next(e.other_vert(cur) for e in cur.link_edges if e.is_boundary and e.other_vert(cur) is not prev))
        return path
    rows = [max((side(corners[0], n) for n in nb[corners[0]]), key=len)]     # the long side through the corner nearest the lid
    seen = set(rows[0])
    while True:
        nxt = []
        for v in rows[-1]:
            cand = [n for n in nb[v] if n not in seen]
            if len(cand) != 1: nxt = None; break
            nxt.append(cand[0])
        if not nxt: break
        seen.update(nxt); rows.append(nxt)
    if abs(rows[0][0].co.x) > abs(rows[0][-1].co.x): rows = [r[::-1] for r in rows]
    return rows if len(rows) >= 3 else None


def make_lashes(body, rig, lash, seed=5):
    """Real lashes: tapered strands that follow the surface of the MakeHuman lash cards (so root line, direction and
    curve fit the lids), gathered in small clumps, longest two thirds of the way out. Lower lashes are few and short."""
    import random, mhlib
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed); ez, ey = mhlib.eye_level(body); L = LASHES
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    bm = bmesh.new(); bm.from_mesh(lash.data)
    pos, rad, sizes, lengths = [], [], [], []
    for isl in _islands(bm):
        grid = _lash_grid(isl, bvh)
        if grid is None: continue
        upper = sum(v.co.z for v in isl) / len(isl) > ez
        R, cols = len(grid), len(grid[0]); n = L["upper"] if upper else L["lower"]
        def card(uu, rr):                                          # bilinear point on the card
            uu = min(max(uu, 0.0), cols - 1.001); rr = min(max(rr, 0.0), R - 1.001)
            i, k = int(uu), int(rr); fu, fr = uu - i, rr - k
            return grid[k][i].co.lerp(grid[k][i + 1].co, fu).lerp(grid[k + 1][i].co.lerp(grid[k + 1][i + 1].co, fu), fr)
        made = 0
        while made < n:
            f = rnd.random(); u = f * (cols - 1)
            if rnd.random() > 0.25 + 0.75 * _smooth(f, 0.0, 0.22): continue             # sparse at the inner corner
            uc = (round(u * 2.0 + rnd.uniform(-0.3, 0.3))) / 2.0                           # clump centre: about two per card column
            reach = (0.62 + 0.38 * _smooth(f, 0.0, 0.6) - 0.14 * _smooth(f, 0.78, 1.0)) * rnd.uniform(0.82, 1.08)
            reach *= L["upper_len"] if upper else L["lower_len"]
            steps = 6; pts = []
            for k in range(steps):
                t = k / (steps - 1)
                q = card(u + (uc - u) * L["clump"] * t, t * (R - 1) * reach)
                q = q + Vector((0, -0.0003 * t, (L["curl"] if upper else -0.3 * L["curl"]) * t * t))     # a little extra curl
                pts.append(q)
            lengths.append(sum((pts[k + 1] - pts[k]).length for k in range(steps - 1)))
            sizes.append(steps); r0 = L["radius"] * (1.0 if upper else 0.6) * rnd.uniform(0.8, 1.1)
            for k, q in enumerate(pts): pos.extend(q); rad.append(r0 * (1 - 0.86 * k / (steps - 1)))
            made += 1
    bm.free()
    if not sizes: return None
    print("lashes", len(sizes), "mean length mm %.1f" % (1000 * sum(lengths) / len(lengths)))
    m = bpy.data.materials.new("LashMat"); m.use_nodes = True; b = _principled(m)      # opaque and near black: the hair shader lets
    b.inputs["Base Color"].default_value = (0.012, 0.008, 0.006, 1); b.inputs["Roughness"].default_value = 0.45   # light through such thin strands and they turn pale brown
    return mhlib._curves("Lashes", sizes, pos, rad, m, rig)


# ------------------------------------------------------------------ mouth
def mouth_inner(body, rig):
    """Dark-rose strip a few millimetres behind the lip surface. It is hidden inside the lips and cheeks except
    where the camera looks between the lips, so the lip line reads as a soft dark line instead of a black gap.
    Hide the object "MouthInner" for open-mouth expressions."""
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    F = face_points(body, rig); mc = F["mouth"]; hw = F["mouth_half"] + 0.007
    nx, nz = 28, 6; verts = []
    def front_y(x, z):
        h = bvh.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0))); return h[0].y if h[0] is not None else None
    for j in range(nz + 1):
        z = mc.z - 0.009 + 0.018 * j / nz
        for i in range(nx + 1):
            x = (i / nx - 0.5) * 2 * hw
            ys = [y for y in (front_y(x, mc.z + dz) for dz in (-0.010, -0.006, -0.003, 0.003, 0.006, 0.010)) if y is not None]
            verts.append(Vector((x, (min(ys) if ys else mc.y) + 0.0055, z)))
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(nz) for i in range(nx)]
    me = bpy.data.meshes.new("MouthInner"); me.from_pydata(verts, [], faces); me.update()
    for p in me.polygons: p.use_smooth = True
    m = bpy.data.materials.new("MouthInner"); m.use_nodes = True; b = _principled(m)
    b.inputs["Base Color"].default_value = (0.30, 0.08, 0.09, 1); b.inputs["Roughness"].default_value = 0.6
    b.inputs["Emission Color"].default_value = (0.20, 0.045, 0.05, 1); b.inputs["Emission Strength"].default_value = 0.7   # it sits in shadow: unlit it rendered as a black line
    me.materials.append(m)
    ob = bpy.data.objects.new("MouthInner", me); bpy.context.scene.collection.objects.link(ob)
    g = ob.vertex_groups.new(name="head"); g.add(list(range(len(verts))), 1.0, "REPLACE")
    ob.parent = rig; md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig
    return ob


# ------------------------------------------------------------------ brows
BROW = dict(count=1400, x_in=-0.0150, x_out=0.0188, z=0.0160, rise=0.0020, drop=0.0012, half=0.0044, head_low=0.0018,
            melanin=0.68, redness=0.45, radius=0.000021)

def _brow_centre(ez, s):
    """Height of the brow's centre line: nearly straight, a slight rise to 65 %, then a gentle fall to the tail."""
    return (ez + BROW["z"] + BROW["rise"] * math.sin(math.pi * min(s / 0.65, 1.0) / 2) - BROW["drop"] * max(0.0, (s - 0.62) / 0.38) ** 1.5
            - BROW["head_low"] * (1 - _smooth(s, 0.0, 0.3)))          # the head's hairs grow upward, so its roots sit lower

def _brow_half(s):
    if s < 0.5: return BROW["half"] * (0.78 + 0.22 * math.sin(math.pi * min(s / 0.3, 1.0) / 2))
    return BROW["half"] * (1.0 - 0.80 * ((s - 0.5) / 0.5) ** 1.2)

def make_brows(body, rig, seed=13):
    """Soft, fairly straight brows drawn as real hairs on the skin (s = 0 at the head near the nose, 1 at the tail).
    Hairs at the head grow upward, turn sideways along the body and sweep slightly down at the tail; the upper and
    lower rows lean toward the centre line. Also writes the vertex mask "browzone" for a faint powder under the hairs."""
    import random, mhlib
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed); B = BROW
    F = face_points(body, rig); ez, ex = F["ez"], F["ex"]
    bm = bmesh.new(); bm.from_mesh(body.data); bvh = BVHTree.FromBMesh(bm); bm.free()
    def skin(x, z):
        h = bvh.ray_cast(Vector((x, -1.0, z)), Vector((0, 1, 0)))
        return (h[0], h[1]) if h[0] is not None else (None, None)
    pos, rad, sizes = [], [], []
    for side in (1, -1):
        made = tries = 0
        while made < B["count"] and tries < B["count"] * 20:
            tries += 1
            s = rnd.random() ** 0.9
            if s < 0.10 and rnd.random() > 0.35 + 6.5 * s: continue          # the head fades in softly
            v = max(-1.0, min(1.0, rnd.gauss(0, 0.5)))                         # denser along the centre line
            x = side * (ex + B["x_in"] + (B["x_out"] - B["x_in"]) * s)
            z = _brow_centre(ez, s) + v * _brow_half(s)
            if skin(x, z)[0] is None: continue
            ang = 60.0 + (16.0 - 60.0) * _smooth(s, 0.0, 0.30) if s < 0.30 else 16.0 + (-6.0 - 16.0) * _smooth(s, 0.45, 1.0)
            ang += -v * 16.0 * _smooth(s, 0.1, 0.4) + rnd.gauss(0, 7.0)
            a = math.radians(ang); dx, dz = side * math.cos(a), math.sin(a)
            L = rnd.uniform(0.0055, 0.0085) * (1.0 - 0.35 * _smooth(s, 0.6, 1.0)) * (0.72 + 0.28 * _smooth(s, 0.0, 0.3)); steps = 5
            pts = []; qx, qz = x, z
            for k in range(steps):
                pk, nk = skin(qx, qz)
                if pk is None: break
                pts.append(pk + nk * (0.00025 + 0.0005 * k / (steps - 1)))
                qx += dx * L / (steps - 1); qz += dz * L / (steps - 1)
            if len(pts) < 3: continue
            sizes.append(len(pts))
            for k, pk in enumerate(pts): pos.extend(pk); rad.append(B["radius"] * (1 - 0.65 * k / (len(pts) - 1)))
            made += 1
    ob = mhlib._curves("BrowHairs", sizes, pos, rad, mhlib.hair_bsdf_material("BrowHairMat", melanin=B["melanin"], redness=B["redness"]), rig)
    me = body.data; _attr(me, "browzone"); bz = me.attributes["browzone"]
    for vtx in me.vertices:
        c = vtx.co; s = (abs(c.x) - (ex + B["x_in"])) / (B["x_out"] - B["x_in"]); w = 0.0
        if -0.1 < s < 1.05 and c.y < F["ey"] + 0.05:
            sc = min(max(s, 0.0), 1.0); d = (c.z - _brow_centre(ez, sc)) / (_brow_half(sc) * 1.25 + 0.0008)
            w = math.exp(-d * d) * _smooth(s, -0.1, 0.12) * (1 - _smooth(s, 0.9, 1.05))
        bz.data[vtx.index].value = w
    return ob


# ------------------------------------------------------------------ eye make-up and skin sheen masks
def lash_line(body, lash, radius=0.0017):
    """Vertex mask "lashline": the skin along the upper lid margin, where the upper lashes are rooted."""
    import mhlib
    from mathutils import kdtree
    from mathutils.bvhtree import BVHTree
    ez, ey = mhlib.eye_level(body); me = body.data
    bmb = bmesh.new(); bmb.from_mesh(me); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    bm = bmesh.new(); bm.from_mesh(lash.data)
    upper = [v.co.copy() for isl in _islands(bm) if sum(v.co.z for v in isl) / len(isl) > ez for v in isl]
    bm.free()
    dist = [bvh.find_nearest(c)[3] for c in upper]
    roots = [c for c, d in zip(upper, dist) if d <= min(dist) + 0.0005]
    kd = kdtree.KDTree(len(roots))
    for i, c in enumerate(roots): kd.insert(c, i)
    kd.balance()
    _attr(me, "lashline"); ll = me.attributes["lashline"]; n = 0
    for v in me.vertices:
        w = 0.0
        if abs(v.co.z - ez) < 0.02 and v.co.y < ey + 0.03:
            d = kd.find(v.co)[2]; w = 1.0 - _smooth(d, radius * 0.45, radius); n += w > 0
        ll.data[v.index].value = w
    return n

def gloss_zone(body, rig):
    """Vertex mask "gloss": where skin is naturally shinier (nose bridge and tip, centre of the forehead, top of the cheeks, chin)."""
    me = body.data; F = face_points(body, rig); ez, ey, ex, nose, mc = F["ez"], F["ey"], F["ex"], F["nose"], F["mouth"]
    _attr(me, "gloss"); gl = me.attributes["gloss"]
    for v in me.vertices:
        c = v.co; g = 0.0
        if c.y < ey + 0.06 and c.z > mc.z - 0.05:
            ax = abs(c.x)
            bridge = math.exp(-(ax / 0.006) ** 2) * _smooth(c.z, nose.z - 0.004, nose.z + 0.006) * (1 - _smooth(c.z, ez + 0.004, ez + 0.016))
            tip = math.exp(-((c - nose).length / 0.008) ** 2)
            forehead = 0.6 * math.exp(-((ax / 0.030) ** 2 + ((c.z - (ez + 0.048)) / 0.020) ** 2))
            cheek = 0.7 * math.exp(-(((ax - ex - 0.012) / 0.014) ** 2 + ((c.z - (ez - 0.024)) / 0.010) ** 2))
            chin = 0.4 * math.exp(-((ax / 0.012) ** 2 + ((c.z - (mc.z - 0.026)) / 0.010) ** 2))
            g = max(bridge * BRIDGE_GLOSS, tip, forehead, cheek, chin) * _smooth(-v.normal.y, 0.1, 0.5)
        gl.data[v.index].value = g
