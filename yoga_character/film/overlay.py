"""Frame finishing: 2.39:1 letterbox on a 1920x1080 canvas, gentle grade (warm highlights, lifted blacks, vignette,
fine grain) and the minimalist captions. Timeline in seconds, matched to music.py (7.5 s sections)."""
import math, sys, os
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typo

W, H = 1920, 1080
IH = 804                                    # 2.39:1 picture
TOP = (H - IH) // 2                         # 138 px bars
FPS = 24
SEC = 7.5

POSES = [
    # start, end, index, zh, latin, cue
    (9.8, 14.7, "01", "山式", "Tadasana · Mountain", "雙腳踩穩地面，脊椎向上延伸"),
    (17.8, 22.3, "02", "樹式", "Vrksasana · Tree", "重心落在單腳，雙手向上合十"),
    (23.8, 29.7, "03", "戰士二式", "Virabhadrasana II · Warrior II", "前膝彎曲對齊腳踝，雙臂向兩側延展"),
    (32.6, 37.3, "04", "三角式", "Trikonasana · Triangle", "側身延展，視線望向上方的手"),
    (38.9, 45.1, "05", "下犬式", "Adho Mukha Svanasana · Downward Dog", "臀部推向天花板，腳跟沉向地面"),
]
TITLE = (0.7, 4.3)
OUTRO = (53.0, 59.0)

def ease(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def fade(t, t0, t1, fin=0.8, fout=0.8):
    return ease((t - t0) / fin) * (1 - ease((t - (t1 - fout)) / fout))

def grade(rgb, t, seed):
    x = rgb.astype(np.float32) / 255.0
    # soft filmic: lift blacks a touch, roll highlights, warm the highlights, cool the shadows a hair
    x = 0.025 + 0.965 * x
    lum = (x * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True)
    x = x + (lum - 0.5) * np.array([0.018, 0.004, -0.022]) * 2 * (lum > 0.5) + (0.5 - lum) * np.array([-0.01, 0.0, 0.012]) * (lum <= 0.5)
    x = x / (1 + 0.12 * x)  * 1.12
    h, w = x.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2 * 0.6)
    x *= (1 - 0.22 * np.clip(r - 0.55, 0, None) ** 1.6)[..., None]
    g = np.random.default_rng(seed).standard_normal((h, w, 1)).astype(np.float32) * 0.010
    x = x + g * (0.4 + 0.6 * (1 - np.abs(lum - 0.5) * 2))
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)

def captions(t):
    """RGBA 1920x1080 layer with every caption visible at time t."""
    L = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    base = TOP + IH + 62                    # first caption baseline in the bottom bar
    for t0, t1, idx, zh, lat, cue in POSES:
        a = fade(t, t0, t1)
        if a <= 0: continue
        dy = (1 - ease((t - t0) / 0.8)) * 6
        A = lambda v: int(255 * a * v)
        x = 120
        typo.draw(L, (x, base + dy), idx, 17, fill=(255, 255, 255, A(0.45)), latin="light", track=0.12)
        w = typo.draw(L, (x + 52, base + dy), zh, 34, fill=(255, 255, 255, A(0.95)), track=0.08)
        typo.draw(L, (x + 52 + w + 22, base + dy), lat.upper(), 14, fill=(255, 255, 255, A(0.55)), latin="regular", track=0.22)
        a2 = fade(t, t0 + 0.5, t1)
        typo.draw(L, (x + 52, base + 40 + dy), cue, 20, fill=(255, 255, 255, int(255 * a2 * 0.72)), track=0.10)
        # thin hairline that fills over the hold
        p = min(max((t - t0) / (t1 - t0), 0), 1)
        y = base - 46
        from PIL import ImageDraw
        d = ImageDraw.Draw(L)
        d.line([(x + 52, y), (x + 52 + 260, y)], fill=(255, 255, 255, A(0.16)), width=1)
        d.line([(x + 52, y), (x + 52 + 260 * p, y)], fill=(255, 255, 255, A(0.65)), width=1)
    a = fade(t, *TITLE, fin=1.4, fout=1.2)
    if a > 0:
        cy = TOP + IH * 0.47
        typo.draw(L, (W / 2, cy), "晨光瑜伽", 64, fill=(255, 255, 255, int(255 * a)), cjk=("noto-serif-tc", 300),
                  track=0.42, anchor="ms")
        a2 = fade(t, TITLE[0] + 0.6, TITLE[1], fin=1.4, fout=1.2)
        typo.draw(L, (W / 2, cy + 54), "MORNING  FLOW", 15, fill=(255, 255, 255, int(255 * a2 * 0.75)), latin="regular",
                  track=0.55, anchor="ms")
    a = fade(t, *OUTRO, fin=1.4, fout=1.6)
    if a > 0:
        cy = TOP + IH * 0.47
        typo.draw(L, (W / 2, cy), "呼吸，回到當下", 46, fill=(255, 255, 255, int(255 * a)), cjk=("noto-serif-tc", 300),
                  track=0.30, anchor="ms")
        a2 = fade(t, OUTRO[0] + 0.7, OUTRO[1], fin=1.4, fout=1.6)
        typo.draw(L, (W / 2, cy + 50), "BREATHE  ·  BE PRESENT", 14, fill=(255, 255, 255, int(255 * a2 * 0.7)),
                  latin="regular", track=0.5, anchor="ms")
    return L

def finish_arr(pic, t, fno, dim=1.0):
    """1920x804 RGB uint8 picture -> graded, faded, letterboxed, captioned 1920x1080 RGB (PIL)."""
    if dim > 0.0:
        g = grade(pic, t, fno)
        if dim < 1.0: g = (g.astype(np.float32) * dim).astype(np.uint8)
    else:
        g = np.zeros_like(pic)
    can = Image.new("RGB", (W, H), (0, 0, 0)); can.paste(Image.fromarray(g), (0, TOP))
    can = can.convert("RGBA"); can.alpha_composite(captions(t))
    return can.convert("RGB")

def finish(frame_path, t, fno, dim=1.0):
    """Rendered picture (any size with 2.39:1 aspect) -> graded, letterboxed, captioned 1920x1080 RGB."""
    im = Image.open(frame_path).convert("RGB")
    if im.size != (W, IH): im = im.resize((W, IH), Image.LANCZOS)
    pic = grade(np.asarray(im), t, fno)
    if dim != 1.0: pic = (pic.astype(np.float32) * dim).astype(np.uint8)
    can = Image.new("RGB", (W, H), (0, 0, 0)); can.paste(Image.fromarray(pic), (0, TOP))
    can = can.convert("RGBA"); can.alpha_composite(captions(t))
    return can.convert("RGB")

if __name__ == "__main__":
    src, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    im = Image.open(src).convert("RGB"); w, h = im.size; ch = int(w / 2.39)
    im = im.crop((0, (h - ch) // 2, w, (h - ch) // 2 + ch)); im.save(out + ".crop.png")
    finish(out + ".crop.png", t, 0).save(out)
