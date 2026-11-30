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
faces = [Image.open(P("fin_face_%d.png" % a)).convert("RGB") for a in (0, 30, 70)]
# character sheet in the layout of the reference: front, side, back and three face views (our renders only)
sh = Image.new("RGB", (3 * 720 + 300, 1080), "white")
for i, a in enumerate((0, 90, 180)): sh.paste(Image.open(P("fin_angle_%03d.png" % a)).convert("RGB").resize((720, 1080), Image.LANCZOS), (i * 720, 0))
for i, f in enumerate(faces): sh.paste(f.resize((300, 360), Image.LANCZOS), (3 * 720, i * 360))
sh.save(P("renders/final_sheet.png"))
# face views next to the reference face (local only: the reference is not in the repository)
if os.path.exists(P("ref_face_crop.png")):
    ref = Image.open(P("ref_face_crop.png")).convert("RGB"); ref = ref.resize((600, int(ref.height * 600 / ref.width)))
    cell = Image.new("RGB", (600, 720), "white"); cell.paste(ref.crop((0, max(0, (ref.height - 720) // 2), 600, max(0, (ref.height - 720) // 2) + 720)), (0, 0))
    sh = Image.new("RGB", (2400, 720), "white"); sh.paste(cell, (0, 0))
    for i, f in enumerate(faces): sh.paste(f, ((i + 1) * 600, 0))
    sh.save(P("renders/final_face.png"))
print("sheets written to renders/")
