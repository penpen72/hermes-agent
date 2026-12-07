# Build the character on the user's AI-generated model (ai_ref/3d_result.glb, see ai_body.py), after cmd_rebuild.py.
import importlib, time, bpy, mhlib, mhpose, ai_face, ai_body
for m in (mhlib, mhpose, ai_face, ai_body): importlib.reload(m)
t0 = time.time()
for k, v in ai_body.build().items(): print(k, v)
print("ok", round(time.time() - t0, 1), "s")
