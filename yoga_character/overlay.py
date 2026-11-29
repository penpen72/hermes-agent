"""Draw MediaPipe-33 skeletons on renders: green = exported ground truth, magenta = MediaPipe detection."""
import json, sys
from PIL import Image, ImageDraw
S = sys.argv[1]
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(15,17),(15,19),(15,21),(17,19),(16,18),(16,20),(16,22),(18,20),(11,23),(12,24),(23,24),
         (23,25),(25,27),(27,29),(29,31),(27,31),(24,26),(26,28),(28,30),(30,32),(28,32),(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),(9,10)]
gt = json.load(open(f"{S}/yoga_poses_mediapipe.json")); det = json.load(open(f"{S}/det_renders.json"))
tiles = []
for key, img_name in [("tadasana","kp_tadasana.png"),("tree","kp_tree.png"),("warrior2","kp_warrior2.png"),("triangle","kp_triangle.png"),("downdog_side_view","kp_downdog_side.png")]:
    im = Image.open(f"{S}/{img_name}").convert("RGB"); W, H = im.size; d = ImageDraw.Draw(im)
    for pts, col, w in ((gt[key]["image_landmarks_front"], (40, 200, 90), 4), ((det.get(img_name) or {}).get("image"), (230, 40, 200), 2)):
        if not pts: continue
        P = [(p[0] * W, p[1] * H) for p in pts]
        for a, b in EDGES: d.line([P[a], P[b]], fill=col, width=w)
        for x, y in P: d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
    im.thumbnail((520, 520)); tiles.append(im)
sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)), "white"); x = 0
for t in tiles: sheet.paste(t, (x, 0)); x += t.width
sheet.save(f"{S}/kp_sheet.png"); print("saved")
