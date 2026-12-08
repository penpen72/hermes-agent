"""Build the minimalist yoga studio around the character (run on a copy of character_yoga.blend, saves studio.blend).

Room: oak floor, off-white plaster walls, three tall windows on the left (-x) wall with low morning sun streaming
across the floor, a slatted oak panel and low bench on the back wall, a few plants, a sage mat under the character.
"""
import bpy, bmesh, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))                  # yoga_character/film
OUT = os.path.join(HERE, "out"); ASSETS = os.path.join(HERE, "assets"); YC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(YC, "py312"))
from mathutils import Vector, Matrix

V = OUT; os.makedirs(OUT, exist_ok=True)
A = os.path.join(ASSETS, "polyhaven")
X0, X1, Y0, Y1, ZT = -4.5, 4.5, -6.5, 3.2, 3.4        # room bounds (m)
WIN_Y = (-3.4, -1.0, 1.4); WIN_W = 1.8; WIN_Z = (0.35, 3.05)
SUN = dict(elev=15.0, azim=28.0, energy=4.2, color=(1.0, 0.86, 0.70))

sc = bpy.context.scene
col = bpy.data.collections.new("Studio"); sc.collection.children.link(col)

def link(o): col.objects.link(o); return o

def mat(name, base, rough=0.8, spec=0.3):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*base, 1); b.inputs["Roughness"].default_value = rough
    for k in ("Specular IOR Level", "Specular"):
        if k in b.inputs: b.inputs[k].default_value = spec; break
    return m, b

def box(name, lo, hi, m):
    me = bpy.data.meshes.new(name); bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0); bm.to_mesh(me); bm.free()
    o = link(bpy.data.objects.new(name, me))
    o.scale = [h - l for l, h in zip(lo, hi)]; o.location = [(l + h) / 2 for l, h in zip(lo, hi)]
    me.materials.append(m); return o

# ---------------------------------------------------------------- hide the turnaround studio
for n in ("Ground", "Key", "Fill", "Back", "Rim", "FitCam"):
    o = bpy.data.objects.get(n)
    if o: o.hide_render = True; o.hide_viewport = True

# ---------------------------------------------------------------- materials
def floor_mat():
    m = bpy.data.materials.new("OakFloor"); m.use_nodes = True; nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nt.nodes.new("ShaderNodeNewGeometry"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / 1.7, 1 / 1.7, 1); mp.inputs["Rotation"].default_value = (0, 0, math.radians(90))
    nt.links.new(tc.outputs["Position"], mp.inputs["Vector"])
    d = os.path.join(A, "laminate_floor_02")
    def img(stem, non_color):
        f = next(x for x in os.listdir(d) if stem in x)
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(d, f))
        if non_color: t.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"]); return t
    dif = img("diff", False); rough = img("rough", True); nor = img("nor_gl", True)
    hsv = nt.nodes.new("ShaderNodeHueSaturation"); hsv.inputs["Saturation"].default_value = 0.85
    hsv.inputs["Value"].default_value = 1.12
    nt.links.new(dif.outputs["Color"], hsv.inputs["Color"]); nt.links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.inputs["To Min"].default_value = 0.35; mr.inputs["To Max"].default_value = 0.75
    nt.links.new(rough.outputs["Color"], mr.inputs["Value"]); nt.links.new(mr.outputs["Result"], b.inputs["Roughness"])
    nm = nt.nodes.new("ShaderNodeNormalMap"); nm.inputs["Strength"].default_value = 0.6
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"]); nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m

def plaster_mat():
    m, b = mat("Plaster", (0.80, 0.78, 0.74), rough=0.92, spec=0.2); nt = m.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 60.0; nz.inputs["Detail"].default_value = 6.0
    gp = nt.nodes.new("ShaderNodeNewGeometry"); nt.links.new(gp.outputs["Position"], nz.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.04; bp.inputs["Distance"].default_value = 0.002
    nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m

def wood_mat(name="Oak", tint=(0.55, 0.40, 0.27)):
    """Light oak: fine grain running along z (the slats stand upright), from world position."""
    m, b = mat(name, tint, rough=0.55, spec=0.35); nt = m.node_tree
    gp = nt.nodes.new("ShaderNodeNewGeometry"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (70.0, 70.0, 3.0)
    nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 1.0; nz.inputs["Detail"].default_value = 4.0
    nz.inputs["Distortion"].default_value = 0.6
    nt.links.new(gp.outputs["Position"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    cr = nt.nodes.new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].position = 0.35; cr.color_ramp.elements[1].position = 0.65
    cr.color_ramp.elements[0].color = (*[c * 0.86 for c in tint], 1)
    cr.color_ramp.elements[1].color = (*[min(c * 1.10, 1) for c in tint], 1)
    nt.links.new(nz.outputs["Fac"], cr.inputs["Fac"]); nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
    return m

M_FLOOR = floor_mat(); M_WALL = plaster_mat(); M_OAK = wood_mat()
M_FRAME, _ = mat("WindowFrame", (0.035, 0.033, 0.03), rough=0.5)
M_CEIL, _ = mat("Ceiling", (0.82, 0.81, 0.79), rough=0.95)
M_MAT, bm_ = mat("YogaMat", (0.30, 0.36, 0.27), rough=0.9, spec=0.15)

# ---------------------------------------------------------------- shell
fl = box("Floor", (X0, Y0, -0.02), (X1, Y1, 0.0), M_FLOOR)
box("Ceiling", (X0 - 0.6, Y0 - 0.5, ZT), (X1 + 0.5, Y1 + 0.5, ZT + 0.12), M_CEIL)
box("WallBack", (X0 - 0.6, Y1, -0.1), (X1 + 0.5, Y1 + 0.15, ZT + 0.12), M_WALL)
box("WallRight", (X1, Y0 - 0.5, -0.1), (X1 + 0.15, Y1 + 0.5, ZT + 0.12), M_WALL)
box("WallFront", (X0 - 0.6, Y0 - 0.15, -0.1), (X1 + 0.5, Y0, ZT + 0.12), M_WALL)
box("SkirtBack", (X0, Y1 - 0.012, 0), (X1, Y1, 0.08), M_WALL)
box("SkirtRight", (X1 - 0.012, Y0, 0), (X1, Y1, 0.08), M_WALL)
# left wall with three window openings: solid pieces between/around the windows
T = 0.25
edges = [Y0]
for wy in WIN_Y: edges += [wy - WIN_W / 2, wy + WIN_W / 2]
edges.append(Y1)
for a, b in zip(edges[0::2], edges[1::2]): box("WallLeft", (X0 - T, a - 0.002, -0.1), (X0, b + 0.002, ZT + 0.12), M_WALL)
for wy in WIN_Y:
    a, b = wy - WIN_W / 2, wy + WIN_W / 2
    box("WallLeftSill", (X0 - T, a - 0.002, -0.1), (X0, b + 0.002, WIN_Z[0]), M_WALL)
    box("WallLeftHead", (X0 - T, a - 0.002, WIN_Z[1]), (X0, b + 0.002, ZT + 0.12), M_WALL)
    f = 0.045                                                  # slim dark frames, a transom and one mullion
    box("Frame", (X0 - T * 0.6, a, WIN_Z[0]), (X0 - T * 0.4, a + f, WIN_Z[1]), M_FRAME)
    box("Frame", (X0 - T * 0.6, b - f, WIN_Z[0]), (X0 - T * 0.4, b, WIN_Z[1]), M_FRAME)
    box("Frame", (X0 - T * 0.6, a, WIN_Z[0]), (X0 - T * 0.4, b, WIN_Z[0] + f), M_FRAME)
    box("Frame", (X0 - T * 0.6, a, WIN_Z[1] - f), (X0 - T * 0.4, b, WIN_Z[1]), M_FRAME)
    box("Frame", (X0 - T * 0.6, a, 2.35), (X0 - T * 0.4, b, 2.35 + f * 0.8), M_FRAME)
    box("Frame", (X0 - T * 0.6, wy - f * 0.4, WIN_Z[0]), (X0 - T * 0.4, wy + f * 0.4, WIN_Z[1]), M_FRAME)

# ---------------------------------------------------------------- back wall: oak slat panel + low bench
for i in range(44):
    x = 0.6 + i * 0.055
    box("Slat", (x, Y1 - 0.045, 0.0), (x + 0.032, Y1, 2.75), M_OAK)
box("Bench", (0.9, Y1 - 0.48, 0.40), (2.9, Y1 - 0.08, 0.45), M_OAK)
for x in (1.0, 2.72): box("BenchLeg", (x, Y1 - 0.44, 0), (x + 0.08, Y1 - 0.12, 0.40), M_OAK)

# ---------------------------------------------------------------- props (Poly Haven, CC0)
def import_gltf(aid, loc, height=None, rot=0.0):
    d = os.path.join(A, aid); f = next(x for x in os.listdir(d) if x.endswith(".gltf"))
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=os.path.join(d, f))
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        for c in list(o.users_collection): c.objects.unlink(o)
        col.objects.link(o)
    roots = [o for o in new if o.parent is None]
    pts = [o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    s = (height / (hi.z - lo.z)) if height else 1.0
    piv = bpy.data.objects.new(aid + "_root", None); col.objects.link(piv)
    for r in roots: r.parent = piv; r.location -= Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    piv.scale = (s, s, s); piv.location = loc; piv.rotation_euler.z = math.radians(rot)
    print("PROP", aid, "size", tuple(round(v, 3) for v in (hi - lo)), "scale", round(s, 3))
    return piv

import_gltf("potted_plant_02", (-3.7, 2.55, 0.0), height=1.05, rot=30)
import_gltf("ceramic_vase_03", (1.35, Y1 - 0.28, 0.45), height=0.42)
import_gltf("potted_plant_04", (2.35, Y1 - 0.28, 0.45), height=0.26, rot=15)
import_gltf("potted_plant_02", (4.0, -0.6, 0.0), height=0.85, rot=-70)

# ---------------------------------------------------------------- yoga mat under the character
MAT_C = (-0.12, 0.0)
me = bpy.data.meshes.new("YogaMat"); bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0); bm.to_mesh(me); bm.free()
ym = link(bpy.data.objects.new("YogaMat", me)); ym.scale = (1.83, 0.61, 0.005); ym.location = (MAT_C[0], MAT_C[1], 0.0025)
me.materials.append(M_MAT)
bv = ym.modifiers.new("bevel", "BEVEL"); bv.width = 0.002; bv.segments = 2
nt = M_MAT.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 900.0
bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.15
nt.links.new(nz.outputs["Fac"], bp.inputs["Height"]); nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])

# ---------------------------------------------------------------- light
el, az = math.radians(SUN["elev"]), math.radians(SUN["azim"])
d = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el)))      # direction of travel
sun = link(bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN")))
sun.data.energy = SUN["energy"]; sun.data.color = SUN["color"]; sun.data.angle = math.radians(0.8)
sun.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
try: sun.data.shadow_cascade_max_distance = 12.0; sun.data.shadow_cascade_count = 3
except AttributeError: pass
for i, wy in enumerate(WIN_Y):                                # skylight entering each window, soft, no shadows
    L = link(bpy.data.objects.new("WinFill%d" % i, bpy.data.lights.new("WinFill%d" % i, "AREA")))
    L.data.shape = "RECTANGLE"; L.data.size = WIN_W; L.data.size_y = WIN_Z[1] - WIN_Z[0]
    L.data.energy = 130.0; L.data.color = (0.86, 0.92, 1.0); L.data.use_shadow = False
    L.location = (X0 + 0.05, wy, (WIN_Z[0] + WIN_Z[1]) / 2); L.rotation_euler = (0, math.radians(90), 0)
bounce = link(bpy.data.objects.new("Bounce", bpy.data.lights.new("Bounce", "AREA")))   # warm floor/wall bounce on the
bounce.data.shape = "DISK"; bounce.data.size = 4.0; bounce.data.energy = 110.0           # shadow side, from the right
bounce.data.color = (1.0, 0.93, 0.85); bounce.data.use_shadow = False
bounce.location = (2.6, -1.8, 1.3); bounce.rotation_euler = (Vector((0, 0, 1.0)) - bounce.location).to_track_quat("-Z", "Y").to_euler()

for L in bpy.data.objects:                                    # catchlight only: no shadow maps to render
    if L.type == "LIGHT" and L.name == "EyeLight": L.data.use_shadow = False; print("EYELIGHT", L.data.type)

# ---------------------------------------------------------------- world: HDRI seen through the windows, soft ambient
w = bpy.data.worlds.new("StudioWorld"); sc.world = w; w.use_nodes = True; nt = w.node_tree; nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputWorld")
env = nt.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(os.path.join(A, "hdri", os.listdir(os.path.join(A, "hdri"))[0]))
mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord")
mp.inputs["Rotation"].default_value = (0, 0, math.radians(200))
nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
bg_cam = nt.nodes.new("ShaderNodeBackground"); bg_cam.inputs["Strength"].default_value = 1.25
nt.links.new(env.outputs["Color"], bg_cam.inputs["Color"])
bg_amb = nt.nodes.new("ShaderNodeBackground"); bg_amb.inputs["Color"].default_value = (0.95, 0.93, 0.90, 1)
bg_amb.inputs["Strength"].default_value = 0.38
lp = nt.nodes.new("ShaderNodeLightPath"); mx = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs["Fac"])
nt.links.new(bg_amb.outputs["Background"], mx.inputs[1]); nt.links.new(bg_cam.outputs["Background"], mx.inputs[2])
nt.links.new(mx.outputs["Shader"], out.inputs["Surface"])

# ---------------------------------------------------------------- EEVEE
sc.render.engine = "BLENDER_EEVEE"; ee = sc.eevee
ee.taa_render_samples = 8; ee.use_soft_shadows = False
ee.use_gtao = True; ee.gtao_distance = 0.6; ee.gtao_factor = 1.0
ee.use_bloom = True; ee.bloom_threshold = 1.1; ee.bloom_intensity = 0.03; ee.bloom_radius = 5.0
ee.use_ssr = False
ee.shadow_cube_size = "512"; ee.shadow_cascade_size = "2048"; ee.use_shadow_high_bitdepth = True
sc.render.resolution_x, sc.render.resolution_y = 1280, 536; sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(V, "studio.blend"))
print("STUDIO saved")
