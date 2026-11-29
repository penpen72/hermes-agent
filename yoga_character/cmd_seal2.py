import importlib, time, bpy, mhpose
importlib.reload(mhpose); t = time.time()
print("lip seal", mhpose.calibrate_lip_seal(), round(time.time() - t, 1), "s")
mhpose.reset(); mhpose.ground()
