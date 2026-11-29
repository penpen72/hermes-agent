import importlib, bpy, mhpose, mpskel; importlib.reload(mhpose); importlib.reload(mpskel)
if not bpy.data.objects.get("MP_00_nose"):
    mhpose.reset(); mhpose.ground(); mpskel.build()
views = {"tadasana": (20, 3), "tree": (15, 4), "warrior2": (0, 4), "triangle": (8, 4)}
for n, (a, el) in views.items():
    mhpose.POSES[n]()
    A = mpskel.joint_angles(mpskel.landmarks())
    print(n, {k: v for k, v in A.items() if k.endswith(("knee", "elbow", "hip", "shoulder")) or k in ("torso_incline", "legs_spread")})
    mhpose.frame_and_render("@@WS@@/audit_%s.png" % n, a, elev=el, samples=40, res=(600, 600))
mhpose.reset(); mhpose.ground()
print("ok")
