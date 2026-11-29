import bpy, bmesh, math
REF = "/tmp/claude-0/-home-user-hermes-agent/1efdad20-44c1-5b13-b4b8-a426b30aae9d/scratchpad/ref.jpg"
sc = bpy.context.scene
for o in list(bpy.data.objects):
    if o.name.split(".")[0] in ("Head","Jaw","Ear","EyeWhite","Iris","Brow","Nose","Torus","HairCap","Bang","Wisp","FaceHead","FaceNeck"):
        bpy.data.objects.remove(o, do_unlink=True)
for o in list(bpy.data.objects):
    if o.type == "MESH" and o.data.materials and o.data.materials[0].name.startswith("Lip"):
        bpy.data.objects.remove(o, do_unlink=True)

# colours sampled from the reference (sRGB -> linear)
def lin(c): return tuple((v/255)**2.2 for v in c)
def setcol(name, rgb, rough=None):
    b = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*lin(rgb), 1)
    if rough is not None: b.inputs["Roughness"].default_value = rough
setcol("Skin", (214, 172, 150)); setcol("Bra", (176, 112, 122)); setcol("Leggings", (58, 57, 64))
setcol("Hair", (66, 40, 28))

# reference mapping: pixel <-> world (front view)
W, H = 1048, 1562
S_ = 1.615/1303; CX, EYE_PX, EYE_Z = 525, 204, 1.615
def z_of(py): return EYE_Z - (py - EYE_PX) * S_
# head silhouette: (pixel row, half-width px)  measured from the reference
prof = [(99,0),(101,20),(105,35),(111,49),(119,59),(130,67),(147,73),(167,75),(200,75),(225,72),
        (240,70),(250,63),(262,55),(272,48),(282,39),(290,29),(295,19),(298,9),(299.5,0)]
def half(py):
    for (y0,a0),(y1,a1) in zip(prof, prof[1:]):
        if y0 <= py <= y1: return a0 + (a1-a0)*(py-y0)/(y1-y0)
    return 0
bm = bmesh.new(); N = 96; rings = []
py = 90.0
rows = [99 + i*0.5 for i in range(0, int((299.5-99)/0.5)+1)]
for py in rows:
    a = half(py) * S_
    t_ = min(max((py - 150) / 60.0, 0.0), 1.0)   # smooth blend skull -> face
    b = a * (1.15 - 0.10*t_)
    cy = 0.02 - 0.008*t_
    ring = []
    if a < 1e-6:
        ring = [bm.verts.new((0, cy, z_of(py)))]
    else:
        for k in range(N):
            t = 2*math.pi*k/N
            x = a*math.cos(t); y = cy + b*math.sin(t)
            # flatten the front slightly so the projected face isn't distorted at the edges
            if y < cy: y = cy + (y-cy)*0.92
            ring.append(bm.verts.new((x, y, z_of(py))))
    rings.append(ring)
for r0, r1 in zip(rings, rings[1:]):
    if len(r0) == 1 and len(r1) > 1:
        for k in range(N): bm.faces.new((r0[0], r1[(k+1)%N], r1[k]))
    elif len(r1) == 1 and len(r0) > 1:
        for k in range(N): bm.faces.new((r0[k], r0[(k+1)%N], r1[0]))
    elif len(r0) > 1:
        for k in range(N): bm.faces.new((r0[k], r0[(k+1)%N], r1[(k+1)%N], r1[k]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
# small nose/cheek relief so lighting reads, from reference landmarks
for v in bm.verts:
    x, y, z = v.co
    if y < 0:
        d = (x/0.012)**2 + ((z - z_of(232))/0.022)**2
        v.co.y -= 0.010*math.exp(-d)
uv = bm.loops.layers.uv.new("proj")
for f in bm.faces:
    for l in f.loops:
        x, _, z = l.vert.co
        l[uv].uv = ((CX + x/S_)/W, 1 - (EYE_PX - (z-EYE_Z)/S_)/H)
me = bpy.data.meshes.new("FaceHead"); bm.to_mesh(me); bm.free()
head = bpy.data.objects.new("FaceHead", me); sc.collection.objects.link(head)
for p in me.polygons: p.use_smooth = True

img = bpy.data.images.get("ref.jpg") or bpy.data.images.load(REF)
m = bpy.data.materials.new("FaceProj"); m.use_nodes = True
nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.extension = "EXTEND"
bsdf.inputs["Base Color"].default_value = (0, 0, 0, 1)
# background-coloured pixels inside the hair zone -> hair colour (clean silhouette)
sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex.outputs["Color"], sep.inputs[0])
mn1 = nt.nodes.new("ShaderNodeMath"); mn1.operation = "MINIMUM"
nt.links.new(sep.outputs[0], mn1.inputs[0]); nt.links.new(sep.outputs[1], mn1.inputs[1])
mn2 = nt.nodes.new("ShaderNodeMath"); mn2.operation = "MINIMUM"
nt.links.new(mn1.outputs[0], mn2.inputs[0]); nt.links.new(sep.outputs[2], mn2.inputs[1])
bgm = nt.nodes.new("ShaderNodeMapRange"); bgm.inputs[1].default_value = 0.55; bgm.inputs[2].default_value = 0.75
nt.links.new(mn2.outputs[0], bgm.inputs[0])
geo = nt.nodes.new("ShaderNodeNewGeometry"); sxyz = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(geo.outputs["Position"], sxyz.inputs[0])
zone_z = nt.nodes.new("ShaderNodeMath"); zone_z.operation = "GREATER_THAN"; zone_z.inputs[1].default_value = z_of(178)
nt.links.new(sxyz.outputs[2], zone_z.inputs[0])
ax = nt.nodes.new("ShaderNodeMath"); ax.operation = "ABSOLUTE"; nt.links.new(sxyz.outputs[0], ax.inputs[0])
zone_x = nt.nodes.new("ShaderNodeMath"); zone_x.operation = "GREATER_THAN"; zone_x.inputs[1].default_value = 62*S_
nt.links.new(ax.outputs[0], zone_x.inputs[0])
zone = nt.nodes.new("ShaderNodeMath"); zone.operation = "MAXIMUM"
nt.links.new(zone_z.outputs[0], zone.inputs[0]); nt.links.new(zone_x.outputs[0], zone.inputs[1])
fac = nt.nodes.new("ShaderNodeMath"); fac.operation = "MULTIPLY"
nt.links.new(bgm.outputs[0], fac.inputs[0]); nt.links.new(zone.outputs[0], fac.inputs[1])
mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
mixc.inputs[7].default_value = (*lin((88, 56, 40)), 1)
nt.links.new(fac.outputs[0], mixc.inputs[0]); nt.links.new(tex.outputs["Color"], mixc.inputs[6])
em = nt.nodes.new("ShaderNodeEmission"); em.inputs[1].default_value = 1.0
nt.links.new(mixc.outputs[2], em.inputs[0])
nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
bsdf.inputs["Emission Strength"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.5; bsdf.inputs["Specular IOR Level"].default_value = 0.15
me.materials.append(m)
# bun sits behind; keep it but push back inside the head silhouette
bun = bpy.data.objects.get("Bun")
if bun: bun.location = (0, 0.095, z_of(130)); bun.scale = (0.04, 0.04, 0.04)

# neck tube, projected with the same mapping so skin continues from the photo
nprof = [(262,40),(290,41),(305,42),(320,45),(335,50)]
def nhalf(py):
    for (y0,a0),(y1,a1) in zip(nprof, nprof[1:]):
        if y0 <= py <= y1: return a0 + (a1-a0)*(py-y0)/(y1-y0)
nb = bmesh.new(); nrings = []
for i in range(0, int((335-262)/1)+1):
    py = 262 + i; a = nhalf(py)*S_; b = a*0.95
    nrings.append([nb.verts.new((a*math.cos(2*math.pi*k/N), 0.012 + b*math.sin(2*math.pi*k/N), z_of(py))) for k in range(N)])
for r0, r1 in zip(nrings, nrings[1:]):
    for k in range(N): nb.faces.new((r0[k], r0[(k+1)%N], r1[(k+1)%N], r1[k]))
bmesh.ops.recalc_face_normals(nb, faces=nb.faces)
nuv = nb.loops.layers.uv.new("proj")
for f in nb.faces:
    for l in f.loops:
        x, _, z = l.vert.co
        l[nuv].uv = ((CX + x/S_)/W, 1 - (EYE_PX - (z-EYE_Z)/S_)/H)
nme = bpy.data.meshes.new("FaceNeck"); nb.to_mesh(nme); nb.free()
for pp in nme.polygons: pp.use_smooth = True
nme.materials.append(m)
neck = bpy.data.objects.new("FaceNeck", nme); sc.collection.objects.link(neck)
print("head built", len(me.vertices))
