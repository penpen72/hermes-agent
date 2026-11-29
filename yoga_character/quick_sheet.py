"""Reference crop next to the quick front and 3/4 renders (fa_<tag>.png, fa_<tag>_34.png)."""
import os, sys
from PIL import Image
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
tag = sys.argv[1] if len(sys.argv) > 1 else "q"
ref = Image.open(P("ref.jpg")).convert("RGB").crop((409, 62, 641, 325)).resize((600, 680), Image.LANCZOS)
sh = Image.new("RGB", (1800, 680), "white"); sh.paste(ref, (0, 0))
for i, n in enumerate(("fa_%s.png" % tag, "fa_%s_34.png" % tag)): sh.paste(Image.open(P(n)).convert("RGB"), ((i + 1) * 600, 0))
sh.save(P("fa_quick.png")); print("fa_quick.png")
