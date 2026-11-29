import importlib, bpy, mhpose, mhlib, mathutils; importlib.reload(mhpose)
V = mathutils.Vector
mhpose.POSES["tadasana"]()
r = bpy.data.objects["Rig"]; hp = mhlib.head_point(r)
for a in (0, 30, 70):
    mhlib.shot("@@WS@@/f2_%d.png" % a, hp + V((0, 0, -0.035)), 0.6, a, 2, res=(500, 600), samples=96)
mhpose.reset(); mhpose.ground()
print("ok")
