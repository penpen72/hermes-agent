"""Reference body views next to our turnaround renders, scaled so that the figure is equally tall and centred:
side by side, then our render with the reference outline drawn over it (red). White background expected.
Usage: mpenv/.venv/bin/python body_align.py out.png            (uses ref2_front/side/back.png and fin_angle_000/090/180.png)"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
Hc, Wc = 1000, 520                                    # cell: the figure spans 940 px from top of head to soles
def mask(im):
    a = np.asarray(im.convert("RGB"), float); return (a.min(2) < 236) | ((a.max(2) - a.min(2)) > 22)
def fit(path, flip=False):
    im = Image.open(path).convert("RGB")
    if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    m = mask(im); rows = np.nonzero(m.sum(1) > 3)[0]; top, bot = rows[0], rows[-1]
    s = 940.0 / (bot - top); im2 = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS); m2 = mask(im2)
    rows = np.nonzero(m2.sum(1) > 3)[0]; top = rows[0]
    band = m2[top + 380: top + 520]                   # centre on the waist-to-hip band (the ponytail does not reach it)
    cols = np.nonzero(band.sum(0) > 3)[0]; cx = (cols[0] + cols[-1]) // 2
    cell = Image.new("RGB", (Wc, Hc), "white"); cell.paste(im2, (Wc // 2 - cx, 30 - top)); return cell
def outline(cell):
    m = mask(cell); e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]); return e
views = [("front", "ref2_front.png", "fin_angle_000.png", False), ("side", "ref2_side.png", "fin_angle_090.png", False), ("back", "ref2_back.png", "fin_angle_180.png", False)]
sh = Image.new("RGB", (Wc * 3 * len(views), Hc), "white")
for i, (name, r, o, flip) in enumerate(views):
    a = fit(P(r)); b = fit(P(o), flip); c = np.asarray(b).copy(); e = outline(a); c[e] = (230, 30, 30)
    for j, im in enumerate((a, b, Image.fromarray(c))): sh.paste(im, ((i * 3 + j) * Wc, 0))
    ImageDraw.Draw(sh).text((i * 3 * Wc + 8, 6), name + ": reference | ours | ours + reference outline", fill=(0, 0, 0))
sh.save(P(sys.argv[1])); print(sys.argv[1], sh.size)
