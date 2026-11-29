"""Grid of the face-lab renders: one column per variant (front above 3/4). Usage: lab_sheet.py out.png name1 name2 ..."""
import os, sys
from PIL import Image, ImageDraw
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
out, names = sys.argv[1], sys.argv[2:]
tags = os.environ.get("TAGS", "f,q").split(","); cols = int(os.environ.get("COLS", "0"))
if cols:      # one image per variant (first tag), laid out in a grid with `cols` columns
    ims = [Image.open(P("lab_%s_%s.png" % (n, tags[0]))).convert("RGB") for n in names]
    W, H = ims[0].size; rows = -(-len(ims) // cols)
    sh = Image.new("RGB", (W * cols, H * rows), "white"); d = ImageDraw.Draw(sh)
    for i, (n, im) in enumerate(zip(names, ims)):
        sh.paste(im, ((i % cols) * W, (i // cols) * H)); d.text(((i % cols) * W + 6, (i // cols) * H + 4), n, fill=(0, 0, 0))
else:         # one column per variant, one row per tag
    ims = [[Image.open(P("lab_%s_%s.png" % (n, t))).convert("RGB") for t in tags] for n in names]
    W, H = ims[0][0].size
    sh = Image.new("RGB", (W * len(names), H * len(tags)), "white"); d = ImageDraw.Draw(sh)
    for i, (n, pair) in enumerate(zip(names, ims)):
        for j, im in enumerate(pair): sh.paste(im, (i * W, j * H))
        d.text((i * W + 6, 4), n, fill=(0, 0, 0))
sh.save(P(out)); print(out)
