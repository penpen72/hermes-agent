"""Clean the texture of the user's AI model (see ai_body.py) where it shows on the body.

Runs outside Blender:  uv run --with "numpy>=1.26,<3" --with "scipy>=1.11,<2" --with "pillow>=10,<12" python -I \
                       ai_texture.py IN SRC OUT
IN  (written by ai_body._clean_texture), per GLB triangle: uv (faces, 3, 2) in texture space, tri (faces, 3) vertex
     indices, low = below the shoulders (the trim left no hair there) or on the bra, mouth = in a box round the lips
     or moved by _even_lips, xyz / xyz0 (faces, 3, 3) = the corners' positions (rest pose) now / before it,
     torso = under the chin.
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
BRA_RIM = dict(lin=(-0.02, 0.01), iters=6, edge=(0.35, 0.65))   # the bra's edge: texel linear blue minus green from
# skin's to the bra's (the material's BRA_TEXEL), smoothing passes along the surface, the edge's band in that share
LIP_FRONT = dict(grid=0.0002, red=(0.22, 0.32), edge=0.0005, colour=0.0012, skin=0.002, dark=0.85)   # the lips as
# seen from the front (IN's xyz0): this grid; texel red minus green from skin's to lips'; their outline blurred by
# `edge`, their colour by `colour` (without texels darker than `dark` x their median), skin's (to cover the old
# outline's teeth) by `skin`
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

def blur(a, valid, sigma):
    w = ndimage.gaussian_filter(valid.astype(np.float32), sigma)
    if a.ndim == 3: return np.stack([blur(a[..., k], valid, sigma) for k in range(a.shape[2])], 2)
    return ndimage.gaussian_filter(np.where(valid, a, 0).astype(np.float32), sigma) / np.maximum(w, 1e-6)

def bra_rim(out, uv, xyz, sel, covered, size):
    """The bra's edge as a smooth curve: the GLB painted it ragged (torn paper along the straps, the armholes and the
    neckline; the material cuts the skin-coloured side out where ours takes over, so the cut is as ragged). Per
    vertex (welded by position) its texels' share of bra (linear blue minus green, BRA_RIM["lin"]) is smoothed along
    the surface (BRA_RIM["iters"]), as are the bra's and the skin's colours; over the triangles `sel` that straddle
    it, each texel is the bra's (its own colour where it is bra, else the bra's nearby) where that share, interpolated,
    passes BRA_RIM["edge"], else skin's. Returns the texels changed."""
    P = BRA_RIM; W, H = size; T = len(uv)
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)
    share = lambda c: np.clip((lin(c[..., 2]) - lin(c[..., 1]) - P["lin"][0]) / (P["lin"][1] - P["lin"][0]), 0, 1)
    col = np.stack([ndimage.map_coordinates(ndimage.uniform_filter(out[..., k], 3), [uv[..., 1].ravel(), uv[..., 0].ravel()],
                                            order=1, mode="nearest").reshape(T, 3) for k in range(3)], 2)
    r = share(col)
    _, vid = np.unique(np.round(xyz.reshape(-1, 3) / 2e-6).astype(np.int64), axis=0, return_inverse=True); vid = vid.reshape(T, 3)
    n = int(vid.max()) + 1; v = vid[sel]
    e = np.r_[v[:, [0, 1]], v[:, [1, 2]], v[:, [2, 0]]]
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0; deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    cnt = np.maximum(np.bincount(v.ravel(), minlength=n), 1)
    def smooth(x, it):
        for _ in range(it): x = 0.5 * x + 0.5 * (A @ x) / deg
        return x
    rv = smooth(np.bincount(v.ravel(), r[sel].ravel(), n) / cnt, P["iters"])
    def field(wt):
        den = smooth(np.bincount(v.ravel(), wt.ravel(), n), P["iters"] * 2) + 1e-9
        return np.stack([smooth(np.bincount(v.ravel(), (wt * col[sel][..., k]).ravel(), n), P["iters"] * 2) / den for k in range(3)], 1)
    braC, skinC = field(r[sel]), field(1 - r[sel])
    b = rv[vid]; e0, e1 = P["edge"]
    faces = np.nonzero(sel & (b.min(1) < e1) & (b.max(1) > e0))[0]
    B = interp(uv, b, faces, size); on = np.isfinite(B)
    t = np.clip((B[on] - e0) / (e1 - e0), 0, 1); t = (t * t * (3 - 2 * t))[:, None]
    bc = np.stack([interp(uv, braC[vid][..., k], faces, size)[on] for k in range(3)], 1)
    sc = np.stack([interp(uv, skinC[vid][..., k], faces, size)[on] for k in range(3)], 1)
    own = out[on]; ro = share(own)[:, None]
    out[on] = t * (own * ro + bc * (1 - ro)) + (1 - t) * (own * (1 - ro) + sc * ro)
    pad = ndimage.binary_dilation(on, iterations=3) & ~covered & ~on
    rr, cc = np.nonzero(pad | on); sl = np.s_[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
    iy, ix = nearest(on[sl]); o = out[sl]; o[pad[sl]] = o[iy[pad[sl]], ix[pad[sl]]]
    return int(on.sum())

def lips_front(out, uv, xyz0, xyz, faces, covered, size):
    """The lips' colour remade from how they looked from the front: the GLB's lip colour stopped at its triangles'
    edges (a sawtooth along the lower lip, from the front) and its lips' middle was a jagged dark crease. Over the
    mouth's triangles (rest pose, the rig's space: y is depth) where they were (xyz0), the frontmost texel at each
    point of an x-z grid; there the lips (by redness) blurred to a smooth outline, their colour smoothed, and where
    they no longer reach, skin's (smoothed). Each texel takes that picture at its vertices' new x, z (xyz: _even_lips
    untangled them), so each island agrees with its neighbours; the padding round them takes the nearest texel's.
    Returns the texels changed."""
    P = LIP_FRONT; g = P["grid"]; W, H = size; X = np.r_[xyz0[faces], xyz[faces]].reshape(-1, 3); lo = X.min(0); hi = X.max(0)
    nx, nz = int((hi[0] - lo[0]) / g) + 2, int((hi[2] - lo[2]) / g) + 2
    depth = np.full((nz, nx), np.inf); U = np.zeros((nz, nx, 2))
    for f in faces:
        q = (xyz0[f][:, [0, 2]] - lo[[0, 2]]) / g; (x0, z0), (x1, z1) = np.floor(q.min(0)).astype(int), np.ceil(q.max(0)).astype(int)
        zs, xs = np.mgrid[z0:z1 + 1, x0:x1 + 1]; (ax, az), (bx, bz), (cx, cz) = q
        den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz)
        if abs(den) < 1e-12: continue
        l1 = ((bz - cz) * (xs - cx) + (cx - bx) * (zs - cz)) / den; l2 = ((cz - az) * (xs - cx) + (ax - cx) * (zs - cz)) / den
        l3 = 1 - l1 - l2; m = (l1 > -1e-3) & (l2 > -1e-3) & (l3 > -1e-3)
        y = l1 * xyz0[f][0, 1] + l2 * xyz0[f][1, 1] + l3 * xyz0[f][2, 1]; m &= y < depth[zs, xs]
        depth[zs[m], xs[m]] = y[m]
        for k in range(2): U[zs[m], xs[m], k] = (l1 * uv[f][0, k] + l2 * uv[f][1, k] + l3 * uv[f][2, k])[m]
    ok = np.isfinite(depth)
    F = np.stack([ndimage.map_coordinates(out[..., k], [U[..., 1], U[..., 0]], order=1, mode="nearest") for k in range(3)], 2)
    lip = np.clip((F[..., 0] - F[..., 1] - P["red"][0]) / (P["red"][1] - P["red"][0]), 0, 1); luma = F @ np.array([0.30, 0.59, 0.11])
    edge = blur(lip, ok, P["edge"] / g); M = np.clip((edge - 0.3) / 0.4, 0, 1); M = (M * M * (3 - 2 * M))[..., None]
    full = ok & (lip > 0.8); full &= luma > P["dark"] * np.median(luma[full])
    C = blur(F, full, P["colour"] / g); S = blur(F, ok & (lip < 0.2), P["skin"] / g)
    G = (F * (1 - lip[..., None]) + S * lip[..., None]) * (1 - M) + C * M
    G = np.where(ok[..., None], G, blur(G, ok, 2.0))
    tx, tz = interp(uv, xyz[..., 0], faces, size), interp(uv, xyz[..., 2], faces, size); on = np.isfinite(tx) & np.isfinite(tz)
    gz, gx = (tz[on] - lo[2]) / g, (tx[on] - lo[0]) / g
    out[on] = np.stack([ndimage.map_coordinates(G[..., k], [gz, gx], order=1, mode="nearest") for k in range(3)], 1)
    pad = ndimage.binary_dilation(on, iterations=4) & ~covered & ~on
    r, c = np.nonzero(pad | on); sl = np.s_[r.min():r.max() + 1, c.min():c.max() + 1]
    iy, ix = nearest(on[sl]); o = out[sl]; o[pad[sl]] = o[iy[pad[sl]], ix[pad[sl]]]
    return int(on.sum())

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
    rim = bra_rim(out, uv, d["xyz"], d["torso"], covered, (W, H)) if "torso" in d.files else 0
    evened = lips_front(out, uv, d["xyz0"], d["xyz"], np.nonzero(d["mouth"])[0], covered, (W, H)) if "xyz" in d.files else 0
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
    print("islands", piece.max() + 1, "texels replaced", replaced, "lips softened", int(soft.sum()), "bra rim", rim, "lips remade", evened, "seam", seamed, "violet", int(violet.sum()))

if __name__ == "__main__":
    main(*sys.argv[1:4])
