import json, sys
sys.path.insert(0, sys.argv[1]); S = sys.argv[1]
from pose_judge import judge
ref = json.load(open(f"{S}/yoga_reference.json"))["poses"]; det = json.load(open(f"{S}/det_renders.json"))
imgs = {"tadasana": ("kp_tadasana.png", 720, 900), "tree": ("kp_tree.png", 720, 900), "warrior2": ("kp_warrior2.png", 720, 900),
        "triangle": ("kp_triangle.png", 720, 900), "downdog": ("kp_downdog_side.png", 900, 720)}
names = list(imgs)
print("rows = detected render, columns = reference pose (score, PASS if every key angle is within tolerance)")
print(" " * 10 + "".join(f"{n:>13s}" for n in names))
for rn, (img, W, H) in imgs.items():
    row = f"{rn:10s}"
    for cn in names:
        r = judge(det[img]["image"], W, H, ref[cn])
        row += f"{r['score']:>7d} {'PASS' if r['passed'] else '----':>5s}"
    print(row)
