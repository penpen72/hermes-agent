# Put the AI-generated head (ai_ref/3d_result.glb, see ai_face.py) on the character, after cmd_rebuild.py.
import importlib, time, bpy, mhlib, mhpose, ai_face
importlib.reload(ai_face)
t0 = time.time()
ai = ai_face.import_ai()
print("align", ai_face.align_neck(ai))
print("attach", ai_face.attach_head(ai))
print("ok", round(time.time() - t0, 1), "s")
