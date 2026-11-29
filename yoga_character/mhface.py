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

SKIN_TINT = (1.03, 0.94, 0.90)            # linear multiplier on the MakeHuman skin texture (fair, warm like the reference)
LIP_COLOR = (0.40, 0.095, 0.105)          # linear rose the lips are pulled toward
LIP_STRENGTH = 0.65
LIP_ROUGHNESS = 0.30
SKIN_FLAT = (0.80, 0.48, 0.32)            # mean linear skin tone of the texture's cheeks
SKIN_EVEN = 0.60                          # how far the face is evened out toward SKIN_FLAT (the texture has baked shading)
BLUSH_TINT, BLUSH_STRENGTH = (1.0, 0.84, 0.84), 0.50
EYE_SHADE_TINT, EYE_SHADE_STRENGTH = (0.92, 0.85, 0.83), 0.55
IRIS_HSV = (0.54, 0.86, 2.0)              # hue shift (0.5 = none), saturation, value applied to the red-brown iris
SCLERA_GAIN = (1.32, 1.30, 1.28)
LOWER_LASH_ALPHA, UPPER_LASH_ALPHA = 0.35, 1.15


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
    return F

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
    gate = nt.nodes.new("ShaderNodeAttribute"); gate.attribute_name = "lipgate"
    lip = _math(nt, "MULTIPLY", mr.outputs[0], gate.outputs["Fac"], clamp=True)
    fg = nt.nodes.new("ShaderNodeAttribute"); fg.attribute_name = "facegate"       # even out the baked shading of the face texture
    even = _math(nt, "MULTIPLY", _math(nt, "MULTIPLY", fg.outputs["Fac"], _math(nt, "SUBTRACT", 1.0, lip)), SKIN_EVEN)
    flat = tuple(a * b for a, b in zip(SKIN_FLAT, SKIN_TINT)) if nt.nodes.get("FaceMix") is None else SKIN_FLAT
    col = _mix(nt, even, col, flat)
    col = _mix(nt, _math(nt, "MULTIPLY", lip, LIP_STRENGTH), col, LIP_COLOR)
    bl = nt.nodes.new("ShaderNodeAttribute"); bl.attribute_name = "blush"
    col = _mix(nt, _math(nt, "MULTIPLY", bl.outputs["Fac"], BLUSH_STRENGTH), col, BLUSH_TINT, "MULTIPLY")
    es = nt.nodes.new("ShaderNodeAttribute"); es.attribute_name = "eyeshade"
    col = _mix(nt, _math(nt, "MULTIPLY", es.outputs["Fac"], EYE_SHADE_STRENGTH), col, EYE_SHADE_TINT, "MULTIPLY")
    nt.links.new(col, b.inputs["Base Color"])
    rl = b.inputs["Roughness"].links
    rough = rl[0].from_socket if rl else b.inputs["Roughness"].default_value
    rm = nt.nodes.new("ShaderNodeMix"); rm.data_type = "FLOAT"
    nt.links.new(lip, rm.inputs[0]); rm.inputs[3].default_value = LIP_ROUGHNESS
    if isinstance(rough, float): rm.inputs[2].default_value = rough
    else: nt.links.new(rough, rm.inputs[2])
    nt.links.new(rm.outputs[0], b.inputs["Roughness"])


# ------------------------------------------------------------------ eyes
def eyeball_material():
    import mhlib
    m = bpy.data.materials.new("Eyes"); m.use_nodes = True; nt = m.node_tree; b = _principled(m)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = mhlib.img(os.path.join(mhlib.ASSETS, "eyes/materials/brown_eye.png"))
    sep = nt.nodes.new("ShaderNodeSeparateColor"); sep.mode = "HSV"; nt.links.new(t.outputs["Color"], sep.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.clamp = True            # iris = the saturated part of the texture
    mr.inputs[1].default_value = 0.45; mr.inputs[2].default_value = 0.75
    nt.links.new(sep.outputs[1], mr.inputs[0]); iris = mr.outputs[0]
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
    me.materials.append(m)
    ob = bpy.data.objects.new("MouthInner", me); bpy.context.scene.collection.objects.link(ob)
    g = ob.vertex_groups.new(name="head"); g.add(list(range(len(verts))), 1.0, "REPLACE")
    ob.parent = rig; md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig
    return ob
