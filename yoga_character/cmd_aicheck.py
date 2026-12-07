# Check sheet for the AI upper body (after cmd_aibody.py): standing front/back, four poses, close-ups of the front and
# back shoulder, the waistband and the nape. Writes bind_*.png (git-ignored).
import bpy, mhpose, time
from mathutils import Vector
t0 = time.time()
for p, ang in [("stand", 0), ("stand", 180), ("warrior2", 0), ("triangle", 0), ("downdog", 90), ("tree", 0)]:
    mhpose.POSES[p]()
    mhpose.frame_and_render("@@WS@@/bind_%s_%d.png" % (p, ang), ang, elev=3, pad=1.08, res=(500, 600), samples=24)
mhpose.POSES["stand"]()
rig = bpy.data.objects["Rig"]; sh = rig.matrix_world @ rig.pose.bones["upperarm01.L"].head
nk = rig.matrix_world @ rig.pose.bones["neck01"].tail
sc = bpy.context.scene; cam = sc.camera
for name, view, c, dist in (("shoulder", Vector((0.5, -1, 0.15)), sh + Vector((-0.03, 0, -0.06)), 0.55),
                            ("back", Vector((0.4, 1, 0.15)), sh + Vector((-0.06, 0, -0.06)), 0.65),
                            ("waist", Vector((0.3, -1, 0.05)), Vector((0, sh.y, sh.z - 0.33)), 0.75),
                            ("nape", Vector((0.15, 1, 0.1)), nk, 0.45)):
    view.normalize(); cam.location = c + view * dist; cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = 50
    sc.render.resolution_x, sc.render.resolution_y = 500, 600; sc.cycles.samples = 24
    sc.render.filepath = "@@WS@@/bind_zoom_%s.png" % name; bpy.ops.render.render(write_still=True)
mhpose.reset(); mhpose.ground(); print("ok", round(time.time() - t0, 1))
