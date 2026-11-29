MODE = "measure"
import importlib, json, bpy, numpy as np, face_fit
importlib.reload(face_fit)
cam = face_fit.render_fit_view("@@WS@@/fit_view.png")
ours = face_fit.detect("@@WS@@/fit_view.png", "@@WS@@/face_fit_view.json")
ref = np.array(json.load(open("@@WS@@/face_ref.json"))["ref_face_crop.png"]["lm"])
w = face_fit.shape_weights()
print("NME before this layer (%):", round(face_fit.nme(ours, ref, w), 2))
if MODE == "solve":
    n, mx = face_fit.solve_layer(cam, ours, ref)
    print("layer added from", n, "landmarks, max delta mm", round(mx * 1000, 2))
