"""MediaPipe Face Landmarker: 478 landmarks (x, y normalised to the image, z relative depth in x-units)."""
import sys, json, os
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
HERE = os.path.dirname(os.path.abspath(__file__))
opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=os.path.join(HERE, "face_landmarker.task")),
                                    running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True)
out = {}
with vision.FaceLandmarker.create_from_options(opts) as det:
    for path in sys.argv[2:]:
        img = mp.Image.create_from_file(path); r = det.detect(img)
        if not r.face_landmarks: out[os.path.basename(path)] = None; continue
        out[os.path.basename(path)] = {"size": [img.width, img.height],
            "lm": [[p.x, p.y, p.z] for p in r.face_landmarks[0]],
            "blend": {b.category_name: round(b.score, 3) for b in r.face_blendshapes[0]}}
json.dump(out, open(sys.argv[1], "w"))
print({k: (v is not None) for k, v in out.items()})
