"""Reference crop followed by the front lab renders of the given variants. Usage: lab_ref_sheet.py out.png name1 ..."""
import os, sys
from PIL import Image, ImageDraw
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
out, names = sys.argv[1], sys.argv[2:]
ims = [Image.open(P("lab_%s_f.png" % n)).convert("RGB") for n in names]
W, H = ims[0].size
ref = Image.open(P("ref.jpg")).convert("RGB").crop((405, 72, 645, 341)).resize((W, H), Image.LANCZOS)
sh = Image.new("RGB", (W * (len(ims) + 1), H), "white"); d = ImageDraw.Draw(sh); sh.paste(ref, (0, 0))
for i, (n, im) in enumerate(zip(names, ims)): sh.paste(im, ((i + 1) * W, 0)); d.text(((i + 1) * W + 6, 4), n, fill=(0, 0, 0))
sh.save(P(out)); print(out)
