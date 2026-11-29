import importlib, time, bpy, yogalib, mhlib, mhpose, mhface
for m in (mhface, mhlib, mhpose, yogalib): importlib.reload(m)
t0 = time.time()
body, rig, P = mhlib.build_full(height=0.2)
yogalib.setup_scene(bpy.context.scene)
print("hdri", mhlib.studio_lighting())
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0)); g = bpy.context.object; g.name = "Ground"; g.is_shadow_catcher = True
print("loose edges before subsurf (must be {})", mhlib.loose_edges_before_subsurf())
print("lip seal", mhpose.calibrate_lip_seal())
mhpose.reset(); mhpose.ground()
print("gain", mhlib.calibrate_face("@@WS@@/calib.png", iters=3))
print("ok", round(time.time() - t0, 1), "s")
