"""Run MediaPipe Pose Landmarker on images; print/save the 33 world + image landmarks as JSON."""
import sys, json, os
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
HERE = os.path.dirname(os.path.abspath(__file__))
opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=os.path.join(HERE, "pose_landmarker_heavy.task")),
                                    running_mode=vision.RunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=0.3)
out = {}
with vision.PoseLandmarker.create_from_options(opts) as det:
    for path in sys.argv[2:]:
        img = mp.Image.create_from_file(path)
        r = det.detect(img)
        if not r.pose_world_landmarks:
            out[os.path.basename(path)] = None; continue
        out[os.path.basename(path)] = {
            "world": [[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]],
            "image": [[p.x, p.y, p.z, p.visibility] for p in r.pose_landmarks[0]]}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: (v is not None) for k, v in out.items()})
