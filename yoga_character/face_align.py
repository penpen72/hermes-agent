"""Reference and render scaled/rotated so the pupils coincide: side by side, then split (left half reference, right half
render) and a 50 % blend. Shows at a glance where outline and features differ.
Usage: mpenv/.venv/bin/python face_align.py out.png render.png [more.png ...]"""
import json, math, os, subprocess, sys
from PIL import Image, ImageDraw
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
W, H, IPD, EYE_Y = 440, 560, 110, 250          # output cell: pupils 110 px apart on the line y = 250
def lm(path):
    out = path + ".lm.json"
    subprocess.run([sys.executable, P("mpenv/face_detect.py"), out, path], capture_output=True)
    d = json.load(open(out))[os.path.basename(path)]; os.remove(out)
    w, h = d["size"]; return [(x * w, y * h) for x, y, z in d["lm"]]
def aligned(path):
    L = lm(path); (x0, y0), (x1, y1) = L[468], L[473]
    if x0 > x1: (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
    s = math.dist((x0, y0), (x1, y1)) / IPD; a = math.atan2(y1 - y0, x1 - x0); c, n = math.cos(a) * s, math.sin(a) * s
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # output (u, v) -> source: rotate/scale about the eye midpoint
    coef = (c, -n, cx - c * W / 2 + n * EYE_Y, n, c, cy - n * W / 2 - c * EYE_Y)
    return Image.open(path).convert("RGB").transform((W, H), Image.AFFINE, coef, Image.BICUBIC, fillcolor=(245, 245, 245))
ref = aligned(P("ref_face_crop.png"))
rows = []
for f in sys.argv[2:]:
    r = aligned(os.path.abspath(f))
    split = ref.copy(); split.paste(r.crop((W // 2, 0, W, H)), (W // 2, 0))
    row = Image.new("RGB", (W * 4, H), "white")
    for i, im in enumerate((ref, r, split, Image.blend(ref, r, 0.5))): row.paste(im, (i * W, 0))
    d = ImageDraw.Draw(row)
    for y in (EYE_Y, EYE_Y + int(0.73 * IPD), EYE_Y + int(1.035 * IPD), EYE_Y + int(1.73 * IPD)):     # reference eye, nose base, mouth, chin lines
        d.line([(0, y), (W * 4, y)], fill=(0, 160, 255), width=1)
    d.text((W + 6, 4), os.path.basename(f), fill=(0, 0, 0)); rows.append(row)
sh = Image.new("RGB", (W * 4, H * len(rows)), "white")
for i, r in enumerate(rows): sh.paste(r, (0, i * H))
sh.save(P(sys.argv[1])); print(sys.argv[1])
