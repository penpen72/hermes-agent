"""Minimal typography for the film: Noto Sans/Serif TC (split fontsource subsets, picked per character from the
CSS unicode-range) and Inter for Latin. Draws text with letter-spacing onto RGBA PIL images."""
import re, os
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont

FD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
INTER = {"thin": "Inter Thin", "xlight": "Inter ExtraLight", "light": "Inter Light", "regular": "Inter"}

@lru_cache(None)
def _ranges(family, weight):
    pkg = os.path.join(FD, family, "package"); css = open(os.path.join(pkg, "%d.css" % weight)).read()
    out = []
    for block in re.findall(r"@font-face\s*{(.*?)}", css, re.S):
        f = re.search(r"url\(\./files/([^)]+?\.woff)\)", block)
        u = re.search(r"unicode-range:\s*([^;]+);", block)
        if not f or not u: continue
        rs = []
        for part in u.group(1).split(","):
            part = part.strip()[2:]
            lo, _, hi = part.partition("-")
            rs.append((int(lo, 16), int(hi or lo, 16)))
        out.append((rs, os.path.join(pkg, "files", f.group(1))))
    return out

@lru_cache(None)
def _font_file(family, weight, ch):
    c = ord(ch)
    for rs, path in _ranges(family, weight):
        if any(lo <= c <= hi for lo, hi in rs): return path
    return None

@lru_cache(None)
def _inter_path(style):
    import subprocess
    out = subprocess.run(["fc-match", "-f", "%{file}", INTER[style]], capture_output=True, text=True).stdout
    return out

@lru_cache(None)
def font(path, size): return ImageFont.truetype(path, size)

def _glyph_font(ch, cjk, size, latin):
    if ord(ch) < 0x2E80 and latin:                     # Latin, digits, punctuation -> Inter
        return font(_inter_path(latin), size)
    fam, w = cjk
    p = _font_file(fam, w, ch)
    return font(p, size) if p else font(_inter_path("light"), size)

def measure(text, size, cjk=("noto-sans-tc", 300), latin="light", track=0.0):
    w = 0.0
    for i, ch in enumerate(text):
        f = _glyph_font(ch, cjk, size, latin); w += f.getlength(ch) + (track * size if i < len(text) - 1 else 0)
    return w

def draw(img, xy, text, size, fill=(255, 255, 255, 255), cjk=("noto-sans-tc", 300), latin="light", track=0.0,
         anchor="ls"):
    """Draw `text` with per-character fonts at baseline xy. anchor: 'ls' left-baseline, 'ms' centre, 'rs' right."""
    d = ImageDraw.Draw(img); x, y = xy
    w = measure(text, size, cjk, latin, track)
    if anchor == "ms": x -= w / 2
    elif anchor == "rs": x -= w
    for ch in text:
        f = _glyph_font(ch, cjk, size, latin)
        d.text((x, y), ch, font=f, fill=fill, anchor="ls")
        x += f.getlength(ch) + track * size
    return w
