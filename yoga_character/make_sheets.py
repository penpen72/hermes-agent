"""Compose the review sheets from the renders written by cmd_final2.py (run: uv run --with pillow python make_sheets.py)."""
import os
from PIL import Image, ImageDraw
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
os.makedirs(P("renders"), exist_ok=True)
A = (0, 45, 90, 135, 180, 270)
sh = Image.new("RGB", (1800, 1800), "white"); d = ImageDraw.Draw(sh)
for i, a in enumerate(A):
    sh.paste(Image.open(P("fin_angle_%03d.png" % a)).convert("RGB"), ((i % 3) * 600, (i // 3) * 900))
    d.text(((i % 3) * 600 + 12, (i // 3) * 900 + 10), f"{a} deg", fill=(60, 60, 60))
sh.save(P("renders/final_angles.png"))
N = [("tadasana", "Mountain / Tadasana"), ("tree", "Tree / Vrikshasana"), ("warrior2", "Warrior II / Virabhadrasana II"),
     ("triangle", "Triangle / Trikonasana"), ("downdog", "Downward Dog (side)"), ("downdog_34", "Downward Dog (3/4)")]
sh = Image.new("RGB", (1800, 1200), "white"); d = ImageDraw.Draw(sh)
for i, (n, label) in enumerate(N):
    sh.paste(Image.open(P("fin_pose_%s.png" % n)).convert("RGB").resize((600, 600)), ((i % 3) * 600, (i // 3) * 600))
    d.text(((i % 3) * 600 + 12, (i // 3) * 600 + 10), label, fill=(60, 60, 60))
sh.save(P("renders/final_poses.png"))
ref = Image.open(P("ref.jpg")).convert("RGB").crop((420, 95, 630, 345)).resize((600, 720))
sh = Image.new("RGB", (2400, 720), "white"); sh.paste(ref, (0, 0))
for i, a in enumerate((0, 30, 70)): sh.paste(Image.open(P("fin_face_%d.png" % a)).convert("RGB"), ((i + 1) * 600, 0))
sh.save(P("renders/final_face.png")); print("sheets written to renders/")
