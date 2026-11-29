"""Compose the face audit sheet: reference crop | front | 3/4, with eye and mouth close-ups below."""
import os
from PIL import Image
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
ref = Image.open(P("ref.jpg")).convert("RGB").crop((415, 80, 635, 325)).resize((720, 800), Image.LANCZOS)
sh = Image.new("RGB", (2160, 1280), "white")
sh.paste(ref, (0, 0)); sh.paste(Image.open(P("fa_front.png")).convert("RGB"), (720, 0)); sh.paste(Image.open(P("fa_34.png")).convert("RGB"), (1440, 0))
refe = Image.open(P("ref.jpg")).convert("RGB").crop((455, 180, 595, 239)).resize((900, 380), Image.LANCZOS)
sh.paste(refe.resize((560, 236)), (0, 820)); sh.paste(Image.open(P("fa_eyes.png")).convert("RGB"), (580, 820))
sh.paste(Image.open(P("fa_mouth.png")).convert("RGB").resize((670, 460)), (1490, 820))
sh.save(P("fa_sheet.png")); print("fa_sheet.png")
