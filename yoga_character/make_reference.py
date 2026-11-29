"""Build yoga_reference.json: per pose, the angles the game should check, from the same detector the game uses."""
import json, math, sys
sys.path.insert(0, sys.argv[1]); S = sys.argv[1]
exec(open(f"{S}/compare.py").read().split("rows = []")[0])          # reuse angles() from compare.py
def angles2d(img, W, H): return angles([[p[0] * W, p[1] * H, 0.0] for p in img])
gt = json.load(open(f"{S}/yoga_poses_mediapipe.json")); det = json.load(open(f"{S}/det_renders.json"))
POSES = {
  "tadasana":  dict(zh="山式", view="front", img="kp_tadasana.png", res=(720, 900),
                    keys=["left_elbow", "right_elbow", "left_shoulder", "right_shoulder", "left_knee", "right_knee", "legs_spread", "torso_incline"]),
  "tree":      dict(zh="樹式", view="front", img="kp_tree.png", res=(720, 900),
                    keys=["right_knee", "left_knee", "left_hip", "left_shoulder", "right_shoulder", "arms_spread", "torso_incline"]),
  "warrior2":  dict(zh="戰士二式", view="front", img="kp_warrior2.png", res=(720, 900),
                    keys=["left_knee", "right_knee", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "arms_spread", "legs_spread", "torso_incline"]),
  "triangle":  dict(zh="三角式", view="front", img="kp_triangle.png", res=(720, 900),
                    keys=["left_knee", "right_knee", "left_elbow", "right_elbow", "arms_spread", "legs_spread", "torso_incline"]),
  "downdog":   dict(zh="下犬式", view="side", img="kp_downdog_side.png", res=(900, 720), gt="downdog_side_view",
                    keys=["left_elbow", "right_elbow", "left_knee", "right_knee", "left_hip", "right_hip", "left_shoulder", "right_shoulder", "torso_incline"]),
}
MISDETECT_DEG = 30      # a key angle this far from the skeleton's exact value means MediaPipe misread the reference render
TOL = {"default": 15, "left_hip": 20, "right_hip": 20, "left_ankle": 25, "right_ankle": 25, "torso_incline": 12}
out = {"format": "mediapipe_pose_33", "angle_space": "2d_image",
       "notes": "Angles in degrees, measured in the image plane from MediaPipe pose_landmarks (x*width, y*height). "
                "target = MediaPipe run on the reference render (same detector as the player, so its biases cancel); "
                "model_truth = exact value from the character's skeleton. Compare with left/right swapped too and keep the better score.",
       "poses": {}}
for name, cfg in POSES.items():
    W, H = cfg["res"]; g = gt[cfg.get("gt", name)]
    model2d = angles2d(g["image_landmarks_front"], W, H)
    d = det.get(cfg["img"]); det2d = None
    if d:                                  # resolve the detector's left/right swaps against the model truth first
        import itertools
        from pose_judge import _swap, ARM_PAIRS, LEG_PAIRS
        best = None
        for sa, sl in itertools.product((False, True), repeat=2):
            img = d["image"]
            if sa: img = _swap(img, ARM_PAIRS)
            if sl: img = _swap(img, LEG_PAIRS)
            a2 = angles2d(img, W, H); e = sum(abs(a2[k] - model2d[k]) for k in cfg["keys"]) + 10.0 * (sa + sl)   # prefer no swap on ties
            if best is None or e < best[0]: best = (e, a2, sa, sl)
        det2d = best[1]
        if best[2] or best[3]: print("  ", name, "detector swapped", "arms" if best[2] else "", "legs" if best[3] else "")
        worst = max(cfg["keys"], key=lambda k: abs(det2d[k] - model2d[k]))
        if abs(det2d[worst] - model2d[worst]) > MISDETECT_DEG:          # a failed detection must never become the target
            print("  WARNING", name, "detector failed on the reference render (%s off by %.0f deg): using the model's angles"
                  % (worst, abs(det2d[worst] - model2d[worst])))
            det2d = None
    out["poses"][name] = {
        "name_zh": cfg["zh"], "camera_view": cfg["view"], "target_source": "detector" if det2d else "model_truth",
        "key_angles": {k: {"target": round((det2d or model2d)[k], 1), "model_truth": round(model2d[k], 1),
                           "tolerance": TOL.get(k, TOL["default"])} for k in cfg["keys"]},
        "all_angles_model_3d": g["angles_deg"],
        "image_landmarks": g["image_landmarks_front"], "world_landmarks": g["world_landmarks"]}
json.dump(out, open(f"{S}/yoga_reference.json", "w"), indent=1, ensure_ascii=False)
for n, p in out["poses"].items():
    print(n, p["camera_view"], {k: (v["target"], v["model_truth"]) for k, v in p["key_angles"].items()})
