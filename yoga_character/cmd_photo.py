import importlib, json, bpy, mhpose, mpskel
importlib.reload(mhpose); importlib.reload(mpskel)
det = json.load(open("@@WS@@/det_ref.json"))["ref.jpg"]
A = mpskel.retarget(det["world"], depth_scale=0.4, snap_straight=160, head_trust=0.3, feet_flat=True)
print("retargeted from photo:", A)
mhpose.frame_and_render("@@WS@@/rt_photo.png", 0, elev=2, pad=1.08, res=(600, 900), samples=48)
mhpose.reset(); mhpose.ground()
print("ok")
