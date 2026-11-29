import importlib, json, bpy, mhpose, mpskel
importlib.reload(mhpose); importlib.reload(mpskel)
mhpose.reset(); mhpose.ground()
print("landmarks", mpskel.build())
out = {}
poses = ["tadasana", "tree", "warrior2", "triangle", "downdog"]
for n in poses:
    mhpose.POSES[n]()
    mhpose.frame_and_render("@@WS@@/kp_%s.png" % n, 0, elev=2, pad=1.15, res=(720, 900), samples=32)
    out[n] = mpskel.export_pose(n)
    print(n, out[n]["angles_deg"])
# side view of downward dog: the game will likely show it from the side
mhpose.POSES["downdog"]()
mhpose.frame_and_render("@@WS@@/kp_downdog_side.png", 90, elev=2, pad=1.15, res=(900, 720), samples=32)
out["downdog_side_view"] = mpskel.export_pose("downdog")
mhpose.reset(); mhpose.ground()
json.dump(out, open("@@WS@@/yoga_poses_mediapipe.json", "w"), indent=1)
print("ok")
