import importlib, bpy, mhpose, mhlib, mathutils; importlib.reload(mhpose)
V = mathutils.Vector
mhpose.POSES["tadasana"]()
r = bpy.data.objects["Rig"]; hp = mhlib.head_point(r)
mhlib.shot("@@WS@@/ra_face.png", hp + V((0, 0, -0.03)), 0.65, 25, 3, res=(560, 640), samples=96)
hand = r.matrix_world @ r.pose.bones["wrist.L"].head
mhlib.shot("@@WS@@/ra_hand.png", hand + V((0.0, -0.03, -0.06)), 0.55, 40, 5, res=(560, 640), samples=96)
knee = r.matrix_world @ r.pose.bones["lowerleg01.L"].head
mhlib.shot("@@WS@@/ra_legs.png", V((0, knee.y, knee.z + 0.1)), 1.6, 20, 5, res=(560, 640), samples=96)
mhlib.shot("@@WS@@/ra_torso.png", V((0, -0.05, 1.15)), 1.3, 20, 5, res=(560, 640), samples=96)
mhpose.reset(); mhpose.ground()
print("ok")
