"""Edit + finish: shot frames -> cuts, dissolves, fades -> graded letterboxed captioned frames -> H.264 with music."""
import os, sys, subprocess, math
import numpy as np
from PIL import Image, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.join(HERE, "out")
sys.path.insert(0, HERE)
import overlay
FPS = 24; N = 60 * FPS
SRC = os.path.join(V, sys.argv[2] if len(sys.argv) > 2 else "frames")
# (shot, t0, t1); consecutive shots either cut (t1 == next t0) or dissolve over [next t0, t1]
EDIT = [("A", 3.6, 9.5), ("B", 9.5, 15.0), ("C", 15.0, 23.5), ("D", 22.5, 30.0), ("E", 30.0, 38.5),
        ("F", 37.5, 46.5), ("G", 45.5, 53.5)]
FADE_IN = (3.6, 5.4); FADE_OUT = (51.6, 53.4)

def sm(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

def load(shot, f):
    p = os.path.join(SRC, shot, "%04d.png" % f)
    if not os.path.exists(p):                         # preview renders: nearest rendered frame
        d = os.path.join(SRC, shot); fs = sorted(int(x[:-4]) for x in os.listdir(d)) if os.path.isdir(d) else []
        if not fs: return None
        p = os.path.join(d, "%04d.png" % min(fs, key=lambda g: abs(g - f)))
    im = Image.open(p).convert("RGB").resize((overlay.W, overlay.IH), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.4, percent=55, threshold=2))
    return np.asarray(im).astype(np.float32)

def picture(f):
    t = f / FPS; layers = []
    for i, (s, t0, t1) in enumerate(EDIT):
        if not (t0 <= t < t1): continue
        w = 1.0
        if i + 1 < len(EDIT) and EDIT[i + 1][1] < t1 and t >= EDIT[i + 1][1]:          # dissolving out
            w = 1 - sm((t - EDIT[i + 1][1]) / (t1 - EDIT[i + 1][1]))
        if i > 0 and t0 < EDIT[i - 1][2] and t < EDIT[i - 1][2]:                        # dissolving in
            w = sm((t - t0) / (EDIT[i - 1][2] - t0))
        layers.append((s, w))
    if not layers: return None
    acc = None; tot = 0.0
    for s, w in layers:
        im = load(s, f)
        if im is None: continue
        acc = im * w if acc is None else acc + im * w; tot += w
    return None if acc is None else np.clip(acc / max(tot, 1e-6), 0, 255).astype(np.uint8)

def main(out):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "%dx%d" % (overlay.W, overlay.H), "-r", str(FPS), "-i", "-", "-i", os.path.join(V, "music.wav"),
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-tune", "film",
           "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    blank = np.zeros((overlay.IH, overlay.W, 3), np.uint8)
    for f in range(N):
        t = f / FPS
        pic = picture(f)
        dim = sm((t - FADE_IN[0]) / (FADE_IN[1] - FADE_IN[0])) * (1 - sm((t - FADE_OUT[0]) / (FADE_OUT[1] - FADE_OUT[0])))
        if pic is None: pic, dim = blank, 0.0
        fr = overlay.finish_arr(pic, t, f, dim)
        p.stdin.write(fr.tobytes())
        if f % 120 == 0: print("compose", f, flush=True)
        if f in (100, 300, 420, 600, 800, 1000, 1150, 1330): fr.save(os.path.join(V, "still_%04d.png" % f))
    p.stdin.close(); p.wait(); print("wrote", out)

if __name__ == "__main__":
    main(sys.argv[1])
