import importlib, json, bpy, mhpose, mpskel
importlib.reload(mhpose); importlib.reload(mpskel)
gt = json.load(open("@@WS@@/yoga_poses_mediapipe.json"))
for n in ["tadasana", "tree", "warrior2", "triangle", "downdog"]:
    A = mpskel.retarget(gt[n]["world_landmarks"])
    G = gt[n]["angles_deg"]
    keys = [k for k in G if k != "neck"]
    errs = {k: abs(A[k] - G[k]) for k in keys}
    worst = sorted(errs.items(), key=lambda kv: -kv[1])[:3]
    print(n, "mean err %.1f" % (sum(errs.values()) / len(errs)), "worst", [(k, round(v, 1)) for k, v in worst])
    mhpose.frame_and_render("@@WS@@/rt_%s.png" % n, 0 if n != "downdog" else 90, elev=2, pad=1.12, res=(480, 600) if n != "downdog" else (600, 480), samples=16)
mhpose.reset(); mhpose.ground()
print("ok")
