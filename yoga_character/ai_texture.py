"""Clean the texture of the user's AI model (see ai_body.py) where it shows on the body.

Runs outside Blender:  uv run --with "numpy>=1.26,<3" --with "scipy>=1.11,<2" --with "pillow>=10,<12" python -I \
                       ai_texture.py IN SRC OUT
IN  (written by ai_body._clean_texture), per GLB triangle: uv (faces, 3, 2) in texture space, tri (faces, 3) vertex
     indices, body = below the head (the face keeps its brows and lashes), low = below the shoulders (no hair there).
SRC the GLB's base colour; OUT the cleaned copy.

The generator fills the atlas around its islands with hair-brown, and the islands' edges carry slivers of it. On the
body they showed as dark smudges along the texture seams: on the bra's straps, the waistband, the neck. Hair-brown
texels below the shoulders, and those of the neck in islands that are not hair, take the colour of the nearest clean
texel of their own island (another island's colour put skin-coloured notches into the waistband); texels no triangle
covers take the nearest clean texel's colour.
"""
import sys
import numpy as np, scipy.sparse as sp
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse.csgraph import connected_components

BROWN_LUMA = 0.38     # hair-brown: darker than this ...
BROWN_SAT = 0.45      # ... and more saturated (max - min) / max, with red over blue (skin in shadow stays below)
HAIR_ISLAND = 0.35    # a neck island this much hair-brown is hair: left as it is
GROW = 2              # texels: the slivers' soft edges go with them

def raster(tri, ids, size):
    """Each triangle painted with its id + 1 (0: no triangle)."""
    m = Image.new("I", size, 0); dr = ImageDraw.Draw(m)
    for t, i in zip(tri, ids): dr.polygon([tuple(p) for p in t], fill=int(i) + 1)
    return np.asarray(m, np.int64)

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
    kind = raster(uv, d["body"].astype(int) + d["low"].astype(int), (W, H)) - 1     # -1 none, 0 head, 1 neck, 2 low
    r, b = tex[..., 0], tex[..., 2]; mx = tex.max(2)
    brown = (tex @ np.array([0.30, 0.59, 0.11]) < BROWN_LUMA) & ((mx - tex.min(2)) / np.maximum(mx, 1e-6) > BROWN_SAT) & (r > b)
    share = ndimage.mean(brown[covered], pid[covered], index=np.arange(piece.max() + 1))
    hair = np.nan_to_num(share) > HAIR_ISLAND
    grown = ndimage.binary_dilation(brown & covered, iterations=GROW) & covered
    bad = grown & ((kind == 2) | ((kind == 1) & ~hair[np.maximum(pid, 0)]))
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
    Image.fromarray(np.round(out * 255).astype(np.uint8)).save(out_png)
    print("islands", piece.max() + 1, "hair", int(hair.sum()), "texels replaced", replaced)

if __name__ == "__main__":
    main(*sys.argv[1:4])
