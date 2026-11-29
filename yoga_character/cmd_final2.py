import importlib, bpy, mathutils, mhpose, mhlib, mpskel
importlib.reload(mhpose); importlib.reload(mpskel)
V = mathutils.Vector
mhpose.reset(); mhpose.ground(); mpskel.build()
for o in bpy.data.objects:
    if o.name.startswith("MP_"): o.hide_render = True
for a in (0, 45, 90, 135, 180, 270):
    mhpose.reset(); mhpose.relax_hands(1.0); mhpose.ground()
    mhpose.frame_and_render("@@WS@@/fin_angle_%03d.png" % a, a, elev=3, pad=1.05, res=(600, 900), samples=128)
views = {"tadasana": (0, 3), "tree": (15, 4), "warrior2": (0, 4), "triangle": (8, 4), "downdog": (90, 3)}
for n, (a, el) in views.items():
    mhpose.POSES[n]()
    mhpose.frame_and_render("@@WS@@/fin_pose_%s.png" % n, a, elev=el, samples=128, res=(800, 800))
mhpose.POSES["downdog"]()
mhpose.frame_and_render("@@WS@@/fin_pose_downdog_34.png", 35, elev=8, samples=128, res=(800, 800))
mhpose.POSES["tadasana"]()
r = bpy.data.objects["Rig"]; hp = mhlib.head_point(r)
for a in (0, 30, 70):
    mhlib.shot("@@WS@@/fin_face_%d.png" % a, hp + V((0, 0, -0.035)), 0.6, a, 2, res=(600, 720), samples=192)
mhpose.reset(); mhpose.ground()
for o in bpy.data.objects:
    if o.name.startswith(("MP_", "IKT_", "FitCam")): o.hide_render = True
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath="@@WS@@/character_yoga.blend")
print("ok")
