"""Clean the texture of the user's AI model (see ai_body.py) where it shows on the body.

Runs outside Blender:  uv run --with "numpy>=1.26,<3" --with "scipy>=1.11,<2" --with "pillow>=10,<12" python -I \
                       ai_texture.py IN SRC OUT
IN  (written by ai_body._clean_texture), per GLB triangle: uv (faces, 3, 2) in texture space, tri (faces, 3) vertex
     indices, low = below the shoulders (the trim left no hair there) or on the bra, mouth = in a box round the lips.
SRC the GLB's base colour; OUT the cleaned copy.

The generator fills the atlas around its islands with hair-brown, and the islands' edges carry slivers of it. On the
body they showed as dark smudges along the texture seams: on the bra's straps and the waistband. Hair-brown texels
below the shoulders take the colour of the nearest clean texel of their own island (another island's colour put
skin-coloured notches into the waistband); texels no triangle covers take the nearest clean texel's colour. (Cleaning
the neck too, judging hair by how brown its island was, recoloured patches of the back of the head.) So are the
lips' (a row of dark specks along the lower lip, and the corners of the mouth drawn in dark lines), whose colour edge,
hard as a sticker's, is then softened (LIP_SOFT, within each island). The line where the closed lips meet is drawn in
(SEAM; IN's seam / seamw: per triangle corner, the signed distance to that line and the line's weight).
Dark texels tinted violet (about 850, mostly in the hair: one showed as a violet dot on the bangs) lose their blue
down to the hair's share of green.
"""
import sys
import numpy as np, scipy.sparse as sp
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

BROWN_LUMA = 0.38     # hair-brown: darker than this ...
BROWN_SAT = 0.45      # ... and more saturated (max - min) / max, with red over blue (skin in shadow stays below)
GROW = 2              # texels: the slivers' soft edges go with them
VIOLET = (0.35, 1.4, 0.75, 0.85)    # darker than this, blue over this x green and this x red: blue := this x green
LIP_SOFT = 1.5        # texels: the lips' colour blurred this much (sigma; about 0.5 mm)
SEAM = (0.00045, (0.70, 0.56, 0.56))   # the line where the lips meet: its half-width (m, gaussian) and the colour
                                       # multiplied in on it (the GLB drew none: the closed lips read as one blob)

def raster(tri, ids, size):
    """Each triangle painted with its id + 1 (0: no triangle)."""
    m = Image.new("I", size, 0); dr = ImageDraw.Draw(m)
    for t, i in zip(tri, ids): dr.polygon([tuple(p) for p in t], fill=int(i) + 1)
    return np.asarray(m, np.int64)

def interp(uv, vals, faces, size):
    """Per texel, the barycentric interpolation of vals (faces, 3) over the triangles `faces` (NaN elsewhere)."""
    W, H = size; out = np.full((H, W), np.nan, np.float32)
    for f in faces:
        t = uv[f]; (x0, y0), (x1, y1) = np.floor(t.min(0)).astype(int), np.ceil(t.max(0)).astype(int)
        ys, xs = np.mgrid[max(y0, 0):min(y1 + 1, H), max(x0, 0):min(x1 + 1, W)]
        (ax, ay), (bx, by), (cx, cy) = t; den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12: continue
        l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den; l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        l3 = 1 - l1 - l2; m = (l1 > -0.02) & (l2 > -0.02) & (l3 > -0.02)
        out[ys[m], xs[m]] = (l1 * vals[f, 0] + l2 * vals[f, 1] + l3 * vals[f, 2])[m]
    return out

def nearest(valid):
    return ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)

def main(src_npz, src_png, out_png):
    d = np.load(src_npz); im = Image.open(src_png).convert("RGB"); W, H = im.size
    tex = np.asarray(im).astype(np.float32) / 255
    uv = d["uv"].astype(np.float64) * (W, H); uv[..., 1] = H - uv[..., 1]
    t = d["tri"]; n = int(t.max()) + 1                       # islands: the GLB is split along its texture seams
    g = sp.coo_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, 1).ravel())), shape=(n, n))
    piece = connected_components(g, directed=False)[1][t[:, 0]]
    pid = raster(uv, piece, (W, H)) - 1; covered = pid >= 0
    low = raster(uv, d["low"].astype(int), (W, H)) == 2                  # painted 1 + 1 by triangles below the shoulders
    r, b = tex[..., 0], tex[..., 2]; mx = tex.max(2)
    brown = (tex @ np.array([0.30, 0.59, 0.11]) < BROWN_LUMA) & ((mx - tex.min(2)) / np.maximum(mx, 1e-6) > BROWN_SAT) & (r > b)
    mouth = raster(uv, d["mouth"].astype(int), (W, H)) == 2
    bad = ndimage.binary_dilation(brown & covered, iterations=GROW) & covered & (low | mouth)
    valid = covered & ~bad; out = tex.copy(); replaced = int(bad.sum()); boxes = ndimage.find_objects(pid + 1)
    for p in np.unique(pid[bad]):                             # from the island's own clean texels
        sl = boxes[p]
        own = (pid[sl] == p) & valid[sl]
        if not own.any(): continue
        iy, ix = nearest(own); fix = bad[sl] & (pid[sl] == p)
        out[sl][fix] = tex[sl][iy[fix], ix[fix]]
        bad[sl][fix] = False
    iy, ix = nearest(valid); rest = ~covered | bad            # padding, and islands with nothing clean
    out[rest] = tex[iy[rest], ix[rest]]
    soft = mouth & covered                                   # within each island: another island lies next to it
    for p in np.unique(pid[soft]):
        sl = boxes[p]; own = (pid[sl] == p).astype(np.float32)
        den = ndimage.gaussian_filter(own, LIP_SOFT); fix = soft[sl] & (pid[sl] == p)
        for k in range(3):
            num = ndimage.gaussian_filter(out[sl][..., k] * own, LIP_SOFT)
            out[sl][..., k][fix] = (num / np.maximum(den, 1e-6))[fix]
    seamed = 0
    if "seam" in d.files:                  # the lips' meeting line: signed distance to it and its weight, per corner
        faces = np.nonzero(d["seamw"].max(1) > 0)[0]
        dist, w = interp(uv, d["seam"], faces, (W, H)), interp(uv, d["seamw"], faces, (W, H))
        on = np.isfinite(dist) & np.isfinite(w)
        f = np.where(on, np.nan_to_num(w) * np.exp(-(np.nan_to_num(dist) / SEAM[0]) ** 2), 0.0)
        out *= 1 - f[..., None] * (1 - np.array(SEAM[1], np.float32)); seamed = int((f > 0.1).sum())
    lum, k_g, k_r, to = VIOLET; r, g, b = out[..., 0], out[..., 1], out[..., 2]
    violet = (out @ np.array([0.30, 0.59, 0.11]) < lum) & (b > k_g * g) & (b > k_r * r)
    out[..., 2] = np.where(violet, to * g, b)
    Image.fromarray(np.round(out * 255).astype(np.uint8)).save(out_png)
    print("islands", piece.max() + 1, "texels replaced", replaced, "lips softened", int(soft.sum()), "seam", seamed, "violet", int(violet.sum()))

if __name__ == "__main__":
    main(*sys.argv[1:4])
