"""Build a rigged character matching the reference image, pose it, render it."""
import bpy, bmesh, math, os
from mathutils import Vector, Matrix, Quaternion

OUT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(OUT, "ref.jpg")
SPX = 1.615 / (1507 - 204)            # metres per reference pixel; feet at z=0
RK = 1.12
HIPX = 0.13
W_IMG, H_IMG, CX, EYE_PX, EYE_Z = 1048, 1562, 525, 204, 1.615

def zpx(py): return (1507 - py) * SPX
def lin(c): return tuple((v / 255) ** 2.2 for v in c)

# ------------------------------------------------------------------ materials
def mat(name, rgb, rough=0.6, sss=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*lin(rgb), 1)
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 0.02
    return m

# ------------------------------------------------------------------ skeleton
def joints():
    J = {}
    import json
    fp = os.path.join(OUT, "fit.json"); FIT = json.load(open(fp)) if os.path.exists(fp) else {}
    def P(n, ox, py, w, d=None, dy=0.0):
        if n in FIT:
            f = FIT[n]; d = (d or w) * min(f["w"] / w, 1.08); ox, w = f["ox"], f["w"]
        J[n] = (Vector((ox * SPX, dy, zpx(py))), (w * SPX * RK, (d or w) * SPX * RK))
    P("pelvis", 0, 790, 136, 98); P("waist", 0, 612, 90, 70); P("ribs", 0, 540, 112, 78)
    P("chest", 0, 462, 118, 80); P("neck0", 0, 352, 66, 54, 0.01); P("neck1", 0, 300, 41, 41, 0.01)
    for s, k in ((1, "L"), (-1, "R")):
        P("hip" + k, s * 82, 850, 98, 88); P("thigh" + k, s * 79, 950, 68, 71)
        P("knee" + k, s * 78, 1195, 37, 42); P("calf" + k, s * 76, 1280, 40, 44, 0.012)
        P("ankle" + k, s * 80, 1395, 22, 24); P("heel" + k, s * 80, 1478, 22, 24, 0.02)
        P("ball" + k, s * 88, 1492, 29, 12, -0.095)
        P("shoulder" + k, s * 130, 378, 54, 48); P("upper" + k, s * 202, 500, 41, 37)
        P("elbow" + k, s * 255, 605, 33, 31); P("fore" + k, s * 302, 682, 32, 28, -0.005)
        P("wrist" + k, s * 343, 767, 20, 15, -0.01)
    return J

EDGES = [("pelvis", "waist"), ("waist", "ribs"), ("ribs", "chest"), ("chest", "neck0"), ("neck0", "neck1")]
for k in "LR":
    EDGES += [("pelvis", "hip" + k), ("hip" + k, "thigh" + k), ("thigh" + k, "knee" + k), ("knee" + k, "calf" + k),
              ("calf" + k, "ankle" + k), ("ankle" + k, "heel" + k), ("heel" + k, "ball" + k),
              ("chest", "shoulder" + k), ("shoulder" + k, "upper" + k), ("upper" + k, "elbow" + k),
              ("elbow" + k, "fore" + k), ("fore" + k, "wrist" + k)]

def add_hand(J, E, k, s):
    """Palm + five three-segment fingers; palm faces forward-in like the reference."""
    w = J["wrist" + k][0]
    tip_ref = Vector((s * 402 * SPX, -0.02, zpx(852)))
    d = (tip_ref - w).normalized()
    out = Vector((s, 0, 0)); lat = (out - d * out.dot(d)).normalized()       # lateral, away from body
    fwd = Vector((0, -1, 0))
    spread = (fwd * 0.8 + lat * 0.35); spread = (spread - d * spread.dot(d)).normalized()  # thumb side
    palm_n = d.cross(spread).normalized()
    J["palm" + k] = (w + d * 0.04, (0.024, 0.011)); E.append(("wrist" + k, "palm" + k))
    lengths = [0.072, 0.080, 0.075, 0.060]
    for i, L in enumerate(lengths):                    # index..pinky
        off = (1.5 - i) * 0.0185
        base = w + d * 0.085 + spread * off
        fd = (d + spread * (off * 2.2)).normalized()
        r = 0.0088 - i * 0.0006
        prev = "palm" + k
        for j, f in enumerate((0.0, 0.42, 0.75, 1.0)):
            n = f"f{i}{j}{k}"
            J[n] = (base + fd * L * f + palm_n * (0.006 * f * f), (r * (1 - 0.2 * f), r * (0.9 - 0.2 * f)))
            E.append((prev, n)); prev = n
    tb = w + d * 0.025 + spread * 0.022
    tdir = (d * 0.55 + spread * 0.8 - palm_n * 0.2).normalized()
    prev = "palm" + k
    for j, f in enumerate((0.0, 0.035, 0.065)):
        n = f"t{j}{k}"; J[n] = (tb + tdir * f, (0.011 - j * 0.0015, 0.010 - j * 0.0015)); E.append((prev, n)); prev = n

def add_toes(J, E, k, s):
    b = J["ball" + k][0]
    for i in range(5):
        x = s * (-0.022 + i * 0.012)
        L = 0.03 - i * 0.003
        r = 0.011 if i == 0 else 0.0065 - i * 0.0004
        n0, n1 = f"to{i}a{k}", f"to{i}b{k}"
        J[n0] = (b + Vector((x, -0.035 + i * 0.006, -0.004)), (r, r * 0.85))
        J[n1] = (b + Vector((x * 1.05, -0.035 - L + i * 0.008, -0.006)), (r * 0.9, r * 0.75))
        E += [("ball" + k, n0), (n0, n1)]

BONES = [  # name, head joint, tail joint, parent
    ("hips", "pelvis", "waist", None), ("spine", "waist", "ribs", "hips"), ("chest", "ribs", "chest", "spine"),
    ("upperchest", "chest", "neck0", "chest"), ("neck", "neck0", "neck1", "upperchest"), ("head", "neck1", "headtop", "neck"),
]
for k in "LR":
    BONES += [(f"clav.{k}", "chest", "shoulder" + k, "chest"), (f"upperarm.{k}", "shoulder" + k, "elbow" + k, f"clav.{k}"),
              (f"forearm.{k}", "elbow" + k, "wrist" + k, f"upperarm.{k}"), (f"hand.{k}", "wrist" + k, "f13" + k, f"forearm.{k}"),
              (f"pelvis.{k}", "pelvis", "hip" + k, "hips"), (f"thigh.{k}", "hip" + k, "knee" + k, f"pelvis.{k}"),
              (f"shin.{k}", "knee" + k, "ankle" + k, f"thigh.{k}"), (f"foot.{k}", "ankle" + k, "ball" + k, f"shin.{k}"),
              (f"toes.{k}", "ball" + k, "to2b" + k, f"foot.{k}")]

# ------------------------------------------------------------------ build
def build():
    sc = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.curves, bpy.data.lights, bpy.data.cameras):
        for d in list(coll): coll.remove(d)
    M = dict(skin=mat("Skin", (214, 172, 150), 0.45, 0.2), bra=mat("Bra", (176, 112, 122), 0.75),
             leg=mat("Leggings", (58, 57, 64), 0.7), hair=mat("Hair", (66, 40, 28), 0.45),
             ground=mat("Ground", (215, 215, 215), 0.9))

    J = joints(); E = list(EDGES)
    for s, k in ((1, "L"), (-1, "R")): add_hand(J, E, k, s); add_toes(J, E, k, s)
    names = list(J); idx = {n: i for i, n in enumerate(names)}
    me = bpy.data.meshes.new("Body"); me.from_pydata([J[n][0] for n in names], [(idx[a], idx[b]) for a, b in E], []); me.update()
    body = bpy.data.objects.new("Body", me); sc.collection.objects.link(body)
    sk = body.modifiers.new("Skin", "SKIN"); sk.branch_smoothing = 0.5
    for n in names: me.skin_vertices[0].data[idx[n]].radius = J[n][1]
    me.skin_vertices[0].data[idx["pelvis"]].use_root = True
    ss = body.modifiers.new("Sub", "SUBSURF"); ss.levels = 2
    bpy.context.view_layer.objects.active = body
    for o in bpy.context.selected_objects: o.select_set(False)
    body.select_set(True)
    bpy.ops.object.modifier_apply(modifier="Skin"); bpy.ops.object.modifier_apply(modifier="Sub")
    for p in me.polygons: p.use_smooth = True
    me.materials.append(M["skin"])
    for v in me.vertices:                                     # pelvis depth: x-fit must not inflate y
        k = 1 - 0.31 * math.exp(-((v.co.z - 0.86) / 0.10) ** 2)
        if abs(v.co.x) < 0.25: v.co.y = 0.012 + (v.co.y - 0.012) * k
        if abs(v.co.x) < 0.25: v.co.x *= 1 + HIPX * math.exp(-((v.co.z - 0.84) / 0.10) ** 2)
    for v in me.vertices:                                     # bust + glutes shaping
        c = v.co
        if c.y < 0.02 and 1.20 < c.z < 1.48:
            for sx in (1, -1):
                d2 = ((c.x - sx * 0.072) / 0.068) ** 2 + ((c.z - zpx(488)) / 0.065) ** 2
                c.y -= 0.058 * math.exp(-d2)
        if c.y > 0.0 and 0.72 < c.z < 0.98:
            for sx in (1, -1):
                d2 = ((c.x - sx * 0.07) / 0.075) ** 2 + ((c.z - 0.86) / 0.08) ** 2
                c.y += 0.035 * math.exp(-d2)

    # ---- armature from the same joints
    J["headtop"] = (Vector((0, 0.0, zpx(99))), None)
    arm_d = bpy.data.armatures.new("Rig"); rig = bpy.data.objects.new("Rig", arm_d); sc.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig; rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for n, h, t, par in BONES:
        eb = arm_d.edit_bones.new(n); eb.head = J[h][0]; eb.tail = J[t][0]
        eb.roll = 0
        if par: eb.parent = arm_d.edit_bones[par]; eb.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in bpy.context.selected_objects: o.select_set(False)
    body.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    sub = body.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 1

    def shell(name, m, keep, cuts, push):
        o = body.copy(); o.data = body.data.copy(); o.name = name; sc.collection.objects.link(o)
        for md in list(o.modifiers):
            if md.type == "SUBSURF": o.modifiers.remove(md)
        o.data.materials.clear(); o.data.materials.append(m)
        bm = bmesh.new(); bm.from_mesh(o.data)
        for co, no in cuts:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f.calc_center_median())], context="FACES")
        bm.normal_update()
        for v in bm.verts: v.co += v.normal * push
        bm.to_mesh(o.data); bm.free()
        o.modifiers.new("Sub", "SUBSURF").levels = 1
        sol = o.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = 0.003; sol.offset = 1
        return o
    TOP = zpx(338)
    bra = shell("Bra", M["bra"], lambda c: zpx(576) < c.z < TOP and abs(c.x) < 0.162,
                [((0, 0, zpx(576)), (0, 0, 1)), ((0, 0, TOP), (0, 0, 1)), ((0.162, 0, 0), (1, 0, 0)), ((-0.162, 0, 0), (1, 0, 0))], 0.004)
    def top_front(ax):
        if ax < 0.074: return zpx(446) + (TOP - zpx(446)) * (ax / 0.074) ** 1.6
        if ax < 0.098: return TOP
        return max(TOP - (ax - 0.098) * 2.4, zpx(440))
    def top_back(ax):
        if ax < 0.05: return zpx(420)
        if ax < 0.098: return TOP
        return max(TOP - (ax - 0.098) * 2.4, zpx(440))
    for v in bra.data.vertices:
        c = v.co; ax = abs(c.x)
        c.z = min(c.z, top_front(ax) if c.y < 0 else top_back(ax))
    shell("Leggings", M["leg"], lambda c: zpx(1395) < c.z < zpx(633) and abs(c.x) < 0.21,
          [((0, 0, zpx(1395)), (0, 0, 1)), ((0, 0, zpx(633)), (0, 0, 1))], 0.003)
    shell("Waistband", M["leg"], lambda c: zpx(700) < c.z < zpx(633) and abs(c.x) < 0.21,
          [((0, 0, zpx(700)), (0, 0, 1)), ((0, 0, zpx(633)), (0, 0, 1))], 0.0055)

    build_head(sc, rig, M)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, location=(0, 0.10, zpx(140)))
    bun = bpy.context.object; bun.name = "Bun"; bun.scale = (0.04, 0.038, 0.04); bun.data.materials.append(M["hair"])
    bpy.ops.object.shade_smooth(); _rigid_skin(bun, rig, "head")

    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0))
    g = bpy.context.object; g.name = "Ground"; g.is_shadow_catcher = True; g.data.materials.append(M["ground"])
    setup_scene(sc)
    return "built"

def _rigid_skin(obj, rig, bone, convert=False):
    if convert:
        for o in bpy.context.selected_objects: o.select_set(False)
        bpy.context.view_layer.objects.active = obj; obj.select_set(True)
        bpy.ops.object.convert(target="MESH"); obj = bpy.context.object
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj; obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    g = obj.vertex_groups.new(name=bone); g.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    obj.parent = rig; md = obj.modifiers.new("Rig", "ARMATURE"); md.object = rig
    return obj

def _bone_parent(obj, rig, bone):
    mw = obj.matrix_world.copy()
    obj.parent = rig; obj.parent_type = "BONE"; obj.parent_bone = bone
    bpy.context.view_layer.update()
    pb = rig.pose.bones[bone]
    obj.matrix_parent_inverse = (rig.matrix_world @ pb.matrix @ Matrix.Translation((0, pb.length, 0))).inverted()
    obj.matrix_world = mw

# ------------------------------------------------------------------ head (projected face)
PROF = [(99, 0), (101, 20), (105, 35), (111, 49), (119, 59), (130, 67), (147, 73), (167, 75), (200, 75), (225, 72),
        (240, 70), (250, 63), (262, 55), (272, 48), (282, 39), (290, 29), (295, 19), (298, 9), (299.5, 0)]
NPROF = [(262, 40), (290, 41), (305, 43), (320, 50), (335, 60)]
def _interp(prof, py):
    for (y0, a0), (y1, a1) in zip(prof, prof[1:]):
        if y0 <= py <= y1: return a0 + (a1 - a0) * (py - y0) / (y1 - y0)
    return 0.0
def _z(py): return EYE_Z - (py - EYE_PX) * SPX

def _loft(rows, halff, depth, cy):
    bm = bmesh.new(); N = 96; rings = []
    for py in rows:
        a = halff(py) * SPX; b = a * depth(py); c = cy(py)
        if a < 1e-6: rings.append([bm.verts.new((0, c, _z(py)))]); continue
        ring = []
        for k in range(N):
            t = 2 * math.pi * k / N; y = c + b * math.sin(t)
            if y < c: y = c + (y - c) * 0.92
            ring.append(bm.verts.new((a * math.cos(t), y, _z(py))))
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        if len(r0) == 1: [bm.faces.new((r0[0], r1[(k + 1) % N], r1[k])) for k in range(N)]
        elif len(r1) == 1: [bm.faces.new((r0[k], r0[(k + 1) % N], r1[0])) for k in range(N)]
        else: [bm.faces.new((r0[k], r0[(k + 1) % N], r1[(k + 1) % N], r1[k])) for k in range(N)]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm

def _proj_mesh(name, bm, sc, mat_, hair_below_px):
    uv = bm.loops.layers.uv.new("proj")
    for f in bm.faces:
        for l in f.loops:
            x, _, z = l.vert.co
            l[uv].uv = ((CX + x / SPX) / W_IMG, 1 - (EYE_PX - (z - EYE_Z) / SPX) / H_IMG)
    bm.normal_update()
    me = bpy.data.meshes.new(name); bm.to_mesh(me)
    # per-vertex masks baked at rest: front = use photo, hair = fill colour for sides/back
    front = me.attributes.new("front", "FLOAT", "POINT"); hair = me.attributes.new("hairzone", "FLOAT", "POINT")
    for i, v in enumerate(bm.verts):
        ny = v.normal.y
        front.data[i].value = min(max((-ny - 0.18) / 0.30, 0.0), 1.0)
        back = min(max((v.normal.y + 0.1) / 0.5, 0.0), 1.0)          # 0 at sides, 1 at the back
        cut = _z(hair_below_px) - back * (_z(hair_below_px) - _z(max(hair_below_px, 292))) if hair_below_px else -1
        hair.data[i].value = 1.0 if (hair_below_px and v.co.z > cut) else 0.0
    bm.free()
    for p in me.polygons: p.use_smooth = True
    me.materials.append(mat_)
    o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    return o

def _face_material():
    img = bpy.data.images.get("ref.jpg") or bpy.data.images.load(REF)
    m = bpy.data.materials.new("FaceProj"); m.use_nodes = True; nt = m.node_tree; N = nt.nodes; L = nt.links
    for n in list(N):
        if n.type != "OUTPUT_MATERIAL": N.remove(n)
    tex = N.new("ShaderNodeTexImage"); tex.image = img; tex.extension = "EXTEND"
    uvn = N.new("ShaderNodeUVMap"); uvn.uv_map = "proj"; L.new(uvn.outputs[0], tex.inputs[0])
    # background-coloured pixels around the hair outline -> hair colour
    sep = N.new("ShaderNodeSeparateColor"); L.new(tex.outputs[0], sep.inputs[0])
    m1 = N.new("ShaderNodeMath"); m1.operation = "MINIMUM"; L.new(sep.outputs[0], m1.inputs[0]); L.new(sep.outputs[1], m1.inputs[1])
    m2 = N.new("ShaderNodeMath"); m2.operation = "MINIMUM"; L.new(m1.outputs[0], m2.inputs[0]); L.new(sep.outputs[2], m2.inputs[1])
    bg = N.new("ShaderNodeMapRange"); bg.inputs[1].default_value = 0.55; bg.inputs[2].default_value = 0.75; L.new(m2.outputs[0], bg.inputs[0])
    hz = N.new("ShaderNodeAttribute"); hz.attribute_name = "hairzone"
    fr = N.new("ShaderNodeAttribute"); fr.attribute_name = "front"
    bgh = N.new("ShaderNodeMath"); bgh.operation = "MULTIPLY"; L.new(bg.outputs[0], bgh.inputs[0]); L.new(hz.outputs["Fac"], bgh.inputs[1])
    HAIR, SKIN = (*lin((92, 60, 44)), 1), (*lin((196, 156, 133)), 1)
    fill = N.new("ShaderNodeMix"); fill.data_type = "RGBA"; fill.inputs[6].default_value = SKIN; fill.inputs[7].default_value = HAIR
    L.new(hz.outputs["Fac"], fill.inputs[0])
    photo = N.new("ShaderNodeMix"); photo.data_type = "RGBA"; photo.inputs[7].default_value = HAIR
    L.new(bgh.outputs[0], photo.inputs[0]); L.new(tex.outputs[0], photo.inputs[6])
    fin = N.new("ShaderNodeMix"); fin.data_type = "RGBA"
    L.new(fr.outputs["Fac"], fin.inputs[0]); L.new(fill.outputs[2], fin.inputs[6]); L.new(photo.outputs[2], fin.inputs[7])
    em = N.new("ShaderNodeEmission"); L.new(fin.outputs[2], em.inputs[0])
    L.new(em.outputs[0], N["Material Output"].inputs["Surface"])
    return m

def build_head(sc, rig, M):
    fm = _face_material()
    rows = [99 + i * 0.5 for i in range(int((299.5 - 99) / 0.5) + 1)]
    def depth(py): t = min(max((py - 150) / 60, 0), 1); return 1.15 - 0.10 * t
    def cy(py): t = min(max((py - 150) / 60, 0), 1); return 0.02 - 0.008 * t
    head = _proj_mesh("FaceHead", _loft(rows, lambda p: _interp(PROF, p), depth, cy), sc, fm, 250)
    nrows = list(range(262, 336))
    neck = _proj_mesh("FaceNeck", _loft(nrows, lambda p: _interp(NPROF, p), lambda p: 0.95, lambda p: 0.012), sc, fm, 0)
    for o in (head, neck):
        o.parent = rig
        md = o.modifiers.new("Rig", "ARMATURE"); md.object = rig
    gh = head.vertex_groups.new(name="head"); gh.add(list(range(len(head.data.vertices))), 1.0, "REPLACE")
    gH = neck.vertex_groups.new(name="head"); gN = neck.vertex_groups.new(name="neck"); gU = neck.vertex_groups.new(name="upperchest")
    for v in neck.data.vertices:
        t = min(max((v.co.z - _z(320)) / (_z(290) - _z(320)), 0), 1)
        u = min(max((_z(320) - v.co.z) / (_z(320) - _z(336)), 0), 1)
        gH.add([v.index], t, "REPLACE"); gN.add([v.index], (1 - t) * (1 - u), "REPLACE"); gU.add([v.index], u, "REPLACE")

# ------------------------------------------------------------------ scene
def setup_scene(sc):
    w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World"); sc.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader")
    dim = nt.nodes.new("ShaderNodeBackground"); dim.inputs[1].default_value = 0.30
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[1].default_value = 0.92
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(dim.outputs[0], mix.inputs[1])
    nt.links.new(bg.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])
    for name, loc, e, size in (("Key", (-1.8, -2.5, 2.4), 110, 2.0), ("Fill", (2.2, -2.2, 1.6), 50, 2.5),
                               ("Rim", (0.5, 2.5, 2.5), 80, 2.0), ("Back", (-1.5, 2.5, 1.8), 50, 2.5)):
        Ld = bpy.data.lights.new(name, "AREA"); Ld.energy = e; Ld.size = size
        o = bpy.data.objects.new(name, Ld); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector((0, 0, 1.0)) - o.location).to_track_quat("-Z", "Y").to_euler()
    cam = bpy.data.cameras.new("Cam"); cam.lens = 85
    co = bpy.data.objects.new("Camera", cam); sc.collection.objects.link(co); sc.camera = co
    co.location = (0, -4.571, 0.9); co.rotation_euler = (math.radians(90), 0, 0)
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 160; sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 704, 1050
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = True; sc.use_nodes = True; ct = sc.node_tree; ct.nodes.clear()
    rl = ct.nodes.new("CompositorNodeRLayers"); ao = ct.nodes.new("CompositorNodeAlphaOver")
    ao.inputs[1].default_value = (0.95, 0.95, 0.95, 1); cmp = ct.nodes.new("CompositorNodeComposite")
    ct.links.new(rl.outputs["Image"], ao.inputs[2]); ct.links.new(ao.outputs[0], cmp.inputs[0])

# ------------------------------------------------------------------ posing
def reset_pose():
    rig = bpy.data.objects["Rig"]
    for pb in rig.pose.bones: pb.matrix_basis = Matrix.Identity(4)
    rig.location = (0, 0, 0); rig.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()

def apply_pose(dirs, ground=True):
    """dirs: bone -> world direction (bone y-axis). Unlisted bones keep their pose relative to the parent."""
    reset_pose()
    rig = bpy.data.objects["Rig"]; arm = rig.data
    delta = {}
    order = [b for b in arm.bones if b.parent is None]
    q = list(order); seq = []
    while q:
        b = q.pop(0); seq.append(b); q.extend(b.children)
    for b in seq:
        pb = rig.pose.bones[b.name]
        rest = b.matrix_local
        if b.parent:
            pd = delta[b.parent.name]
            head = pd @ rest.translation
            Rp = pd.to_quaternion()
        else:
            head = rest.translation.copy(); Rp = Quaternion()
        rest_dir = (rest.to_3x3() @ Vector((0, 1, 0))).normalized()
        cur = Rp @ rest_dir
        R = Rp
        if b.name in dirs:
            R = cur.rotation_difference(Vector(dirs[b.name]).normalized()) @ Rp
        new = Matrix.Translation(head) @ R.to_matrix().to_4x4() @ rest.to_3x3().to_4x4()
        pb.matrix = new
        bpy.context.view_layer.update()
        delta[b.name] = new @ rest.inverted()
    if ground:
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        mz = min((dg.objects[n].matrix_world @ v.co).z for n in ("Body",) for v in dg.objects[n].data.vertices) if False else None
        ob = bpy.data.objects["Body"].evaluated_get(dg); me = ob.to_mesh()
        mz = min((ob.matrix_world @ v.co).z for v in me.vertices); ob.to_mesh_clear()
        rig.location.z -= mz
        bpy.context.view_layer.update()

def frame(cam_dir_deg, elev_deg=0.0, pad=1.12, aspect=(704, 1050)):
    """Point the camera at the posed character's bounding box from an orbit angle (0 = front)."""
    sc = bpy.context.scene; dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for n in ("Body", "FaceHead", "Bun"):
        ob = bpy.data.objects[n].evaluated_get(dg); me = ob.to_mesh()
        pts += [ob.matrix_world @ v.co for v in list(me.vertices)[::7]]; ob.to_mesh_clear()
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    c = (lo + hi) / 2; ext = (hi - lo)
    a = math.radians(cam_dir_deg); e = math.radians(elev_deg)
    view = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    right = Vector((math.cos(a), math.sin(a), 0))
    # extent of bbox projected on screen axes
    corners = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    up = right.cross(-view).normalized() if False else view.cross(right).normalized() * -1
    up = (-view).cross(right).normalized() * -1
    w_ = max(abs((p - c).dot(right)) for p in corners) * 2; h_ = max(abs((p - c).dot(up)) for p in corners) * 2
    sc.render.resolution_x, sc.render.resolution_y = aspect
    cam = sc.camera; cam.data.sensor_fit = "AUTO"; cam.data.lens = 85
    ar = aspect[0] / aspect[1]
    need = max(h_, w_ / ar) * pad if ar < 1 else max(w_, h_ * ar) * pad
    dist = need * cam.data.lens / 36
    cam.location = c + view * dist
    cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()

def render(path, samples=160):
    sc = bpy.context.scene; sc.cycles.samples = samples
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)

POSES = {
    "tree": {
        "thigh.R": (0, 0, -1), "shin.R": (0, 0, -1), "foot.R": (0, -1, -0.45),
        "thigh.L": (0.62, -0.42, -0.42), "shin.L": (-0.80, 0.22, -0.05), "foot.L": (0.1, 0.15, -1),
        "clav.L": (1, 0, 0.35), "clav.R": (-1, 0, 0.35),
        "upperarm.L": (0.22, -0.08, 1), "forearm.L": (-0.78, -0.12, 0.62), "hand.L": (-0.05, -0.12, 1),
        "upperarm.R": (-0.22, -0.08, 1), "forearm.R": (0.78, -0.12, 0.62), "hand.R": (0.05, -0.12, 1),
    },
    "warrior2": {
        "hips": (0, 0, 1),
        "thigh.L": (1, -0.05, -0.18), "shin.L": (0.05, 0, -1), "foot.L": (1, 0, -0.35),
        "thigh.R": (-0.9, 0, -0.43), "shin.R": (-0.9, 0, -0.43), "foot.R": (-0.25, -1, -0.4),
        "clav.L": (1, 0, 0.12), "clav.R": (-1, 0, 0.12),
        "upperarm.L": (1, 0, 0), "forearm.L": (1, 0, 0), "hand.L": (1, 0, -0.05),
        "upperarm.R": (-1, 0, 0), "forearm.R": (-1, 0, 0), "hand.R": (-1, 0, -0.05),
    },
    "downdog": {
        "hips": (0, -0.72, -0.69), "spine": (0, -0.72, -0.69), "chest": (0, -0.70, -0.71),
        "upperchest": (0, -0.66, -0.75), "neck": (0, -0.55, -0.83), "head": (0, -0.45, -0.89),
        "upperarm.L": (0.08, -0.88, -0.47), "forearm.L": (0.05, -0.88, -0.47), "hand.L": (0.15, -1, -0.05),
        "upperarm.R": (-0.08, -0.88, -0.47), "forearm.R": (-0.05, -0.88, -0.47), "hand.R": (-0.15, -1, -0.05),
        "thigh.L": (0.02, 0.36, -0.93), "shin.L": (0.0, 0.32, -0.95), "foot.L": (0, -0.95, -0.32),
        "thigh.R": (-0.02, 0.36, -0.93), "shin.R": (0.0, 0.32, -0.95), "foot.R": (0, -0.95, -0.32),
    },
    "triangle": {
        "thigh.L": (0.42, 0, -0.91), "shin.L": (0.42, 0, -0.91), "foot.L": (1, -0.2, -0.3),
        "thigh.R": (-0.42, 0, -0.91), "shin.R": (-0.42, 0, -0.91), "foot.R": (-0.1, -1, -0.35),
        "hips": (0.55, 0, 0.83), "spine": (0.85, 0, 0.52), "chest": (0.92, 0, 0.38), "upperchest": (0.95, 0, 0.3),
        "neck": (0.95, -0.05, 0.3), "head": (0.92, -0.15, 0.35),
        "clav.L": (0.3, 0, -1), "clav.R": (-0.3, 0, 1),
        "upperarm.L": (0, -0.05, -1), "forearm.L": (0, -0.05, -1), "hand.L": (0, -0.05, -1),
        "upperarm.R": (0, -0.05, 1), "forearm.R": (0, -0.05, 1), "hand.R": (0, -0.05, 1),
    },
}
