import bpy, bmesh, math
from mathutils import Vector

for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)
for m in list(bpy.data.materials): bpy.data.materials.remove(m)
sc = bpy.context.scene

def mat(name, col, rough=0.6, sss=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 0.02
    return m
SKIN  = mat("Skin", (0.78, 0.52, 0.40), 0.45, 0.25)
BRA   = mat("Bra", (0.40, 0.13, 0.17), 0.75)
LEG   = mat("Leggings", (0.03, 0.03, 0.036), 0.7)
HAIR  = mat("Hair", (0.12, 0.055, 0.03), 0.4)
EYE   = mat("Eye", (0.02, 0.012, 0.01), 0.15)
WHITE = mat("EyeWhite", (0.85, 0.83, 0.8), 0.3)
LIP   = mat("Lip", (0.45, 0.12, 0.12), 0.4, 0.2)
BROW  = mat("Brow", (0.10, 0.05, 0.03), 0.8)

# ---- body: skin-modifier skeleton (x, y, z, rx, ry) ----
J = {}
verts, rads, edges = [], [], []
def v(name, x, y, z, rx, ry=None):
    J[name] = len(verts); verts.append((x, y, z)); rads.append((rx, ry or rx))
def e(a, b): edges.append((J[a], J[b]))

# skeleton measured on the reference image (pixel offsets from the body centre line)
SPX = 1.615 / (1507 - 204)          # metres per reference pixel; feet at z=0
RK = 1.12                            # skin+subsurf shrink compensation
def P(name, ox, py, w, d=None, dy=0.0):
    v(name, ox*SPX, dy, (1507-py)*SPX, w*SPX*RK, (d or w)*SPX*RK)
P("pelvis", 0, 790, 124, 95)
P("waist", 0, 612, 90, 70)
P("ribs",  0, 540, 112, 78)
P("chest", 0, 462, 118, 80)
P("neck0", 0, 352, 50, 48, 0.01)
P("neck1", 0, 300, 41, 41, 0.01)
e("pelvis","waist"); e("waist","ribs"); e("ribs","chest"); e("chest","neck0"); e("neck0","neck1")
for s in (1, -1):
    k = "L" if s > 0 else "R"
    P("hip"+k,   s*80, 850, 88, 84)
    P("thigh"+k, s*80, 950, 68, 70)
    P("knee"+k,  s*86, 1195, 42, 45)
    P("calf"+k,  s*81, 1280, 45, 46, 0.012)
    P("ankle"+k, s*80, 1395, 22, 24)
    P("heel"+k,  s*80, 1478, 22, 24, 0.02)
    P("toe"+k,   s*92, 1496, 27, 11, -0.135)
    e("pelvis","hip"+k); e("hip"+k,"thigh"+k); e("thigh"+k,"knee"+k); e("knee"+k,"calf"+k)
    e("calf"+k,"ankle"+k); e("ankle"+k,"heel"+k); e("heel"+k,"toe"+k)
    P("shoulder"+k, s*128, 388, 50, 46)
    P("upper"+k,    s*190, 500, 34, 33)
    P("elbow"+k,    s*238, 605, 28, 28)
    P("fore"+k,     s*290, 682, 28, 25, -0.005)
    P("wrist"+k,    s*343, 767, 18, 13, -0.01)
    P("palm"+k,     s*372, 805, 26, 9, -0.015)
    P("finger"+k,   s*402, 852, 20, 6, -0.02)
    e("chest","shoulder"+k); e("shoulder"+k,"upper"+k); e("upper"+k,"elbow"+k)
    e("elbow"+k,"fore"+k); e("fore"+k,"wrist"+k); e("wrist"+k,"palm"+k); e("palm"+k,"finger"+k)

me = bpy.data.meshes.new("Body"); me.from_pydata(verts, edges, []); me.update()
body = bpy.data.objects.new("Body", me); sc.collection.objects.link(body)
sk = body.modifiers.new("Skin", "SKIN"); sk.branch_smoothing = 0.6
for i, r in enumerate(rads):
    body.data.skin_vertices[0].data[i].radius = r
body.data.skin_vertices[0].data[J["pelvis"]].use_root = True
ss = body.modifiers.new("Sub", "SUBSURF"); ss.levels = 3; ss.render_levels = 3
bpy.context.view_layer.objects.active = body; body.select_set(True)
bpy.ops.object.modifier_apply(modifier="Skin")
bpy.ops.object.modifier_apply(modifier="Sub")
bpy.ops.object.shade_smooth()

body.data.materials.append(SKIN)
# bust shaping directly on the body mesh
for vv in body.data.vertices:
    c = vv.co
    if c.y < 0.02 and 1.20 < c.z < 1.48:
        for sx in (1, -1):
            d2 = ((c.x - sx*0.072)/0.068)**2 + ((c.z - 1.2630)/0.065)**2
            c.y -= 0.058 * math.exp(-d2)

def shell(name, m, keep, cuts, push):
    o = body.copy(); o.data = body.data.copy(); o.name = name; sc.collection.objects.link(o)
    o.data.materials.clear(); o.data.materials.append(m)
    bm = bmesh.new(); bm.from_mesh(o.data)
    for co, no in cuts:
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=co, plane_no=no)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f.calc_center_median())], context='FACES')
    bm.normal_update()
    for vv in bm.verts: vv.co += vv.normal * push
    bm.to_mesh(o.data); bm.free()
    sol = o.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = 0.003; sol.offset = 1
    return o

bra = shell("Bra", BRA, lambda c: 1.1539 < c.z < 1.3473 and abs(c.x) < 0.162,
            [((0,0,1.1539),(0,0,1)), ((0,0,1.3473),(0,0,1)), ((0.162,0,0),(1,0,0)), ((-0.162,0,0),(1,0,0))], 0.004)
# neckline scoop at front, sloping sides down to the armpits
for vv in bra.data.vertices:
    c = vv.co; ax = abs(c.x)
    if c.y < -0.02 and ax < 0.11:
        c.z = min(c.z, 1.3076 + 0.050*(ax/0.11)**2)
    elif ax >= 0.11:
        c.z = min(c.z, 1.3473 - (ax-0.11)*0.55)
leg = shell("Leggings", LEG, lambda c: 0.1388 < c.z < 1.0833 and abs(c.x) < 0.21,
            [((0,0,0.1388),(0,0,1)), ((0,0,1.0833),(0,0,1))], 0.003)
# straps: curves from bra front over the shoulder to the back
for sx in (1, -1):
    cu = bpy.data.curves.new("Strap", "CURVE"); cu.dimensions = "3D"
    cu.bevel_depth = 0.009; cu.bevel_resolution = 3
    sp = cu.splines.new("BEZIER"); pts = [(sx*0.092, -0.075, 1.3374), (sx*0.095, -0.025, 1.4316), (sx*0.06, 0.06, 1.3969)]
    sp.bezier_points.add(len(pts)-1)
    for bp, co in zip(sp.bezier_points, pts):
        bp.co = co; bp.handle_left_type = bp.handle_right_type = "AUTO"
    so = bpy.data.objects.new("Strap", cu); sc.collection.objects.link(so)
    so.data.materials.append(BRA)
    so.scale = (1, 1, 1)

def sphere(name, loc, scale, m, seg=48, smooth=True):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=seg//2, location=loc)
    o = bpy.context.object; o.name = name; o.scale = scale
    if smooth: bpy.ops.object.shade_smooth()
    o.data.materials.append(m); return o

# ---- head ----
head = sphere("Head", (0, -0.005, 1.60), (0.080, 0.092, 0.106), SKIN, 64)
jaw = sphere("Jaw", (0, -0.025, 1.540), (0.058, 0.060, 0.055), SKIN, 48)
for s in (1, -1):
    sphere("Ear", (s*0.077, 0.0, 1.590), (0.010, 0.020, 0.028), SKIN, 24)
# eyes
for s in (1, -1):
    w = sphere("EyeWhite", (s*0.030, -0.0885, 1.615), (0.015, 0.006, 0.0085), WHITE, 24)
    sphere("Iris", (s*0.030, -0.0935, 1.615), (0.0085, 0.003, 0.0082), EYE, 24)
    br = sphere("Brow", (s*0.032, -0.0870, 1.638), (0.017, 0.004, 0.003), BROW, 24)
    br.rotation_euler = (0, s*0.12, 0)
sphere("Nose", (0, -0.0985, 1.585), (0.007, 0.008, 0.013), SKIN, 24)
# smile: curved torus segment
bpy.ops.mesh.primitive_torus_add(major_radius=0.019, minor_radius=0.0038, location=(0, -0.0945, 1.565),
                                 rotation=(math.radians(90), 0, 0))
mouth = bpy.context.object; mouth.scale = (1, 0.45, 1); mouth.data.materials.append(LIP)
bm = bmesh.new(); bm.from_mesh(mouth.data)
bmesh.ops.delete(bm, geom=[vv for vv in bm.verts if vv.co.y > -0.004], context='VERTS')
bm.to_mesh(mouth.data); bm.free(); bpy.ops.object.shade_smooth()

# ---- hair ----
cap = sphere("HairCap", (0, 0.006, 1.615), (0.084, 0.095, 0.108), HAIR, 64)
bm = bmesh.new(); bm.from_mesh(cap.data)
bmesh.ops.delete(bm, geom=[vv for vv in bm.verts if (vv.co.z < -0.05 and vv.co.y < 0.2) or (vv.co.y < -0.55 and vv.co.z < 0.45)], context='VERTS')
bm.to_mesh(cap.data); bm.free()
sol = cap.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = 0.008
sphere("Bun", (0, 0.08, 1.675), (0.042, 0.040, 0.040), HAIR, 32)
# bangs: several flattened strands across forehead
for i, x in enumerate([-0.05, -0.03, -0.01, 0.012, 0.033, 0.052]):
    st = sphere("Bang", (x, -0.082, 1.678), (0.016, 0.006, 0.024), HAIR, 24)
    st.rotation_euler = (math.radians(-15), x*2.5, 0)
for s in (1, -1):  # side wisps
    w = sphere("Wisp", (s*0.074, -0.03, 1.555), (0.006, 0.008, 0.045), HAIR, 16)
    w.rotation_euler = (0, s*0.15, 0)

# ---- toes / feet detail: slight nails ignored; ground ----
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, 0))
ground = bpy.context.object; ground.is_shadow_catcher = True
gm = mat("Ground", (0.85, 0.85, 0.85), 0.9); ground.data.materials.append(gm)

# ---- world, lights, camera ----
w = bpy.data.worlds.get("World") or bpy.data.worlds.new("World"); sc.world = w
w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader")
dim = nt.nodes.new("ShaderNodeBackground"); dim.inputs[0].default_value = (1,1,1,1); dim.inputs[1].default_value = 0.30
bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs[0].default_value = (1,1,1,1); bg.inputs[1].default_value = 0.92
out = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(dim.outputs[0], mix.inputs[1])
nt.links.new(bg.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])
def area(name, loc, energy, size):
    L = bpy.data.lights.new(name, "AREA"); L.energy = energy; L.size = size
    o = bpy.data.objects.new(name, L); sc.collection.objects.link(o); o.location = loc
    d = Vector((0, 0, 1.0)) - o.location; o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
area("Key", (-1.8, -2.5, 2.4), 110, 2.0)
area("Fill", (2.2, -2.2, 1.6), 50, 2.5)
area("Rim", (0.5, 2.5, 2.5), 80, 2.0)
cam = bpy.data.cameras.new("Cam"); cam.lens = 85
co = bpy.data.objects.new("Camera", cam); sc.collection.objects.link(co); sc.camera = co
co.location = (0, -4.571, 0.900); co.rotation_euler = (math.radians(90), 0, 0)

sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 64
sc.cycles.use_denoising = False; sc.cycles.samples = 256
sc.render.resolution_x = 704; sc.render.resolution_y = 1050
sc.view_settings.view_transform = "Standard"
print("built", len(bpy.data.objects), "objects")

sc.render.film_transparent = True
sc.use_nodes = True; ct = sc.node_tree; ct.nodes.clear()
rl = ct.nodes.new("CompositorNodeRLayers"); ao = ct.nodes.new("CompositorNodeAlphaOver")
ao.inputs[1].default_value = (0.95, 0.95, 0.95, 1)
cmp = ct.nodes.new("CompositorNodeComposite")
ct.links.new(rl.outputs["Image"], ao.inputs[2]); ct.links.new(ao.outputs[0], cmp.inputs[0])
