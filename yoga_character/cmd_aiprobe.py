# Which surfaces lie under given pixels? Rays from the camera through each pixel (500 x 600 frame, stand pose), listing
# the first hits in order: object, front or back face, |cos| to the ray and, on the AI mesh, its fade, bra share and UV.
# Distances are along the ray (mm, from the first hit): at grazing angles they are many times the normal distance.
# Set the camera and pixels in PROBE below (c may use sh = left shoulder, nk = top of the neck).
import bpy, bmesh, numpy as np, mhpose
from mathutils import Vector
from mathutils.bvhtree import BVHTree
PROBE = {"view": (0.4, 1, 0.15), "c": "sh + Vector((-0.06, 0, -0.06))", "dist": 0.65, "px": [(250, 150), (250, 200)]}
mhpose.POSES["stand"]()
rig = bpy.data.objects["Rig"]; sh = rig.matrix_world @ rig.pose.bones["upperarm01.L"].head
nk = rig.matrix_world @ rig.pose.bones["neck01"].tail
sc = bpy.context.scene; cam = sc.camera; ai = bpy.data.objects["AIBody"]
view = Vector(PROBE["view"]).normalized(); c = eval(PROBE["c"])
cam.location = c + view * PROBE["dist"]; cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = 50
sc.render.resolution_x, sc.render.resolution_y = 500, 600
ai.hide_viewport = False; bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
trees = {}; attrs = {}
for o in bpy.data.objects:
    if o.type != "MESH" or o.hide_render: continue
    ev = o.evaluated_get(dg); me = ev.to_mesh(); bm = bmesh.new(); bm.from_mesh(me); bm.transform(ev.matrix_world)
    if o is ai:
        for nm in ("aifade", "isbra"):
            f = np.empty(len(me.vertices), np.float32); me.attributes[nm].data.foreach_get("value", f)
            attrs[nm] = np.array([min(f[v.index] for v in fc.verts) for fc in bm.faces])
        uvl = bm.loops.layers.uv.active; attrs["uv"] = [tuple(round(x, 3) for x in fc.loops[0][uvl].uv) for fc in bm.faces]
    trees[o.name] = (BVHTree.FromBMesh(bm), bm); ev.to_mesh_clear()
fr = [cam.matrix_world @ v for v in cam.data.view_frame(scene=sc)]; o0 = cam.matrix_world.translation
for px, py in PROBE["px"]:
    u, v = px / 500, py / 600; d = (fr[3].lerp(fr[0], u).lerp(fr[2].lerp(fr[1], u), v) - o0).normalized(); hits = []
    for n, (t, bm) in trees.items():
        q = o0.copy()
        for _ in range(3):
            h = t.ray_cast(q, d)
            if h[0] is None: break
            extra = (round(float(attrs["aifade"][h[2]]), 2), round(float(attrs["isbra"][h[2]]), 2), attrs["uv"][h[2]]) if n == ai.name else ""
            hits.append(((h[0] - o0).length, n, "back" if h[1].dot(d) > 0 else "front", round(abs(h[1].dot(d)), 2), extra))
            q = h[0] + d * 1e-4
    hits.sort(); print("px", (px, py), [(round((a - hits[0][0]) * 1000, 1), n, s, cs, x) for a, n, s, cs, x in hits[:4]])
for t, bm in trees.values(): bm.free()
ai.hide_viewport = True; mhpose.reset(); mhpose.ground()
