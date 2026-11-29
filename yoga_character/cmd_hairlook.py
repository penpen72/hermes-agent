import importlib, bpy, mhpose, mhlib, mathutils
r = bpy.data.objects["Rig"]; hp = mhlib.head_point(r)
for a in (30, 120, 200):
    mhlib.shot("@@WS@@/hair_%d.png" % a, hp + mathutils.Vector((0, 0.02, 0.0)), 0.85, a, 8, res=(600, 650), samples=64)
print("ok")
