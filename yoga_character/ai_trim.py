"""A binding along the GLB bra's edges (ai_body.py): a narrow ribbon of fabric, raised in the middle, laid along the
smoothed outline of the bra, skinned like the surface under it; along the hem a wider elastic underband.

The GLB painted the bra's edges ragged (torn paper along the straps and armholes, notches in the hem), and the
material cuts the skin-coloured side out texel by texel (ai_body._bra_cut_alpha), so the cut is as ragged; the
texture's redrawn rim (ai_texture.bra_rim) smooths it over millimetres, its tears are centimetres long. A sports bra
has a binding along every edge, so this one covers the cut. The outline: the visible bra (its texels' share of bra
times the GLB's fade, per welded vertex of the rest mesh) diffused over the surface (TRIM["diffuse"]: slivers of skin
texels inside the bra and specks of bra outside it go), its 0.5 contour, closed by the mesh's own boundary (the hem),
then smoothed along its length (TRIM["sigma"]). The ribbon rests on whichever surface is on top (the GLB's, or our
body's beyond the GLB's edge) and takes the bra's colour from the texture just inside it. Along the hem, where our
back rose through the band's lowest centimetre in a lens of skin at each side, the underband covers the band's
lowest TRIM["hem"] from its edge.
"""
import bpy, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

TRIM = dict(step=0.002, sigma=0.012, diffuse=40, rings=4, layer=0.025, spread=80, min_len=0.10, cols=9, near=0.02, cut_soft=0.0004,
            edge=(0.004, 0.007, 0.0011),     # binding: width outside and inside the outline, height of its crown (m)
            hem=(0.002, 0.020, 0.0009),      # underband, the same
            base=0.0005, wall=0.0025, lift=(-0.001, 0.003), reach=0.004, inside=(0.003, 0.006, 0.009),
            colour_sigma=0.012, roughness=0.62, sheen=0.35)
NAME = "BraTrim"
BRA_TEXEL = (-0.02, 0.01)      # as ai_body.BRA_TEXEL: texel linear blue minus green, skin below, the bra above


def _lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)


def _attr(me, name):
    a = me.attributes[name]; v = np.empty(len(a.data), np.float32); a.data.foreach_get("value", v); return v


def _texture(mat):
    """The bra material's base colour texture, linear RGB, rows bottom-up (Image.pixels' order)."""
    im = next(n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE").image
    W, H = im.size; px = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(px)
    rgb = px.reshape(H, W, 4)[..., :3]
    return rgb if im.is_float else _lin(rgb)


def _sample(tex, uv):
    """Bilinear lookup of `tex` at UVs (n, 2)."""
    H, W = tex.shape[:2]; x = np.clip(uv[:, 0] * W - 0.5, 0, W - 1.001); y = np.clip(uv[:, 1] * H - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int); fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x0 + 1] * fx) * (1 - fy) + (tex[y0 + 1, x0] * (1 - fx) + tex[y0 + 1, x0 + 1] * fx) * fy)


def _share(rgb):
    return np.clip((rgb[:, 2] - rgb[:, 1] - BRA_TEXEL[0]) / (BRA_TEXEL[1] - BRA_TEXEL[0]), 0, 1)


def smooth(P, sigma_n, closed=True):
    """Gaussian smoothing along the rows of P (sigma in rows), wrapping round when closed."""
    r = int(3 * sigma_n) + 1; x = np.arange(-r, r + 1); g = np.exp(-0.5 * (x / max(sigma_n, 1e-6)) ** 2); g /= g.sum()
    if closed: Q = np.take(P, np.arange(-r, len(P) + r) % len(P), axis=0)
    else: Q = np.concatenate([np.repeat(P[:1], r, 0), P, np.repeat(P[-1:], r, 0)])
    if Q.ndim == 1: return np.convolve(Q, g, "valid")
    return np.stack([np.convolve(Q[:, j], g, "valid") for j in range(Q.shape[1])], 1)


class Surface:
    """The GLB's rest mesh (the rig's space), welded by position, with its visible bra per welded vertex."""

    def __init__(self, ai):
        me = ai.data; self.me = me
        co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        _, first, inv = np.unique(np.round(co / 2e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel(); n = int(inv.max()) + 1
        vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
        uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        self.tex = _texture(me.materials[0])
        share = _share(_sample(self.tex, uv)); fade = _attr(me, "aifade")[vi]
        vis = np.bincount(inv[vi], fade * share, n) / np.maximum(np.bincount(inv[vi], minlength=n), 1)
        F = inv[vi].reshape(-1, 3)                            # triangles (the GLB has no others), welded ids
        e = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0); a, b = e[:, 0], e[:, 1]
        zone = np.zeros(n, bool); zone[inv[_attr(me, "isbra") > 0.3]] = True
        for _ in range(TRIM["rings"]):                        # the bra and its edge's ring (ai_body.BRA_RING): lips
            g = zone.copy(); g[a[zone[b]]] = True; g[b[zone[a]]] = True; zone = g          # and hair are not it
        P = co[first]; nrm = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
        N = np.zeros((n, 3)); np.add.at(N, inv, nrm); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        # skin the GLB runs on under its outer surface (its back's skin goes on under the bra, down to a point under
        # the scoop, and under the bra's lips): covered straight out from the torso, it takes the visibility of what
        # covers it, so the outline is where the covering stops; covered out of the skin as well, it is under the
        # cover (not beside a strap) and goes (`buried`)
        zf = np.nonzero(zone[F].any(1))[0]; ztree = BVHTree.FromPolygons([tuple(p) for p in P], F[zf].tolist())
        ax = np.median(P[zone][:, :2], 0); hidden = np.zeros(n, bool); buried = np.zeros(n, bool); raw = vis.copy()
        lo, hi = P[zone].min(0) - 0.01, P[zone].max(0) + 0.01     # also past the zone: the back's under-layer is skin
        for v in np.nonzero((raw < 0.5) & (P >= lo).all(1) & (P <= hi).all(1))[0]:
            r = np.r_[P[v, :2] - ax, 0.0]; r /= max(np.linalg.norm(r), 1e-9)
            _, _, f, _ = ztree.ray_cast(Vector(P[v] + r * 0.0003), Vector(r), TRIM["layer"])
            if f is None: continue
            hidden[v] = True; vis[v] = raw[F[zf[f]]].mean(); d = N[v] if N[v] @ r >= 0 else -N[v]
            g = ztree.ray_cast(Vector(P[v] + d * 0.0003), Vector(d), TRIM["layer"])[2]       # under solid bra both
            buried[v] = (g is not None and vis[v] > 0.9 and raw[F[zf[g]]].mean() > 0.9          # ways, on the back
                         and P[v, 1] > ax[1] and 0.25 < (P[v, 2] - lo[2]) / (hi[2] - lo[2]) < 0.6)
                                    # below the straps, above the band (there it opened a view through the torso)
        self.buried = buried
        zone |= hidden; self.hidden = hidden; vis = np.where(zone, vis, 0.0); self.zone = zone
        deg = np.maximum(np.bincount(np.r_[a, b], minlength=n), 1)
        self.edges = (a, b, deg)
        for _ in range(TRIM["diffuse"]):
            vis = 0.5 * vis + 0.5 * (np.bincount(a, vis[b], n) + np.bincount(b, vis[a], n)) / deg
        self.vis = np.where(np.abs(vis - 0.5) < 1e-6, 0.5 + 1e-6, vis)
        self.co, self.inv, self.vi, self.uv, self.n, self.F, self.P, self.N = co, inv, vi, uv, n, F, P, N
        self.uvf = uv.reshape(-1, 3, 2); self.fv = vi.reshape(-1, 3)              # the triangles' UVs, vertices
        self.faces = np.nonzero(self.vis[F].max(1) > 0.02)[0]       # the bra and what borders it
        self.tree = BVHTree.FromPolygons([tuple(p) for p in self.P], F[self.faces].tolist())

    def nearest(self, X):
        """Nearest point on the bra's surface for each row of X: (point, smooth normal, face, barycentric weights)."""
        Q = np.empty((len(X), 3)); Nn = np.empty((len(X), 3)); Fi = np.empty(len(X), np.int64); Bc = np.empty((len(X), 3))
        for i, x in enumerate(X):
            q, _, k, _ = self.tree.find_nearest(Vector(x)); f = self.faces[k]; a, b, c = self.P[self.F[f]]
            q = np.array(q); v0, v1, v2 = b - a, c - a, q - a
            d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; den = d00 * d11 - d01 * d01 or 1e-18
            w1 = (d11 * d20 - d01 * d21) / den; w2 = (d00 * d21 - d01 * d20) / den; w = np.clip([1 - w1 - w2, w1, w2], 0, 1)
            w /= w.sum(); nn = w @ self.N[self.F[f]]
            Q[i], Nn[i], Fi[i], Bc[i] = q, nn / max(np.linalg.norm(nn), 1e-9), f, w
        return Q, Nn, Fi, Bc

    def vis_at(self, X):
        _, _, Fi, Bc = self.nearest(X)
        return (Bc * self.vis[self.F[Fi]]).sum(1)


def outline(s):
    """The visible bra's outline: polylines along its 0.5 contour and along the mesh's boundary where the bra reaches
    it (the hem), each with which of its points lie on that boundary."""
    F, v = s.F, s.vis - 0.5; n = s.n
    E = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)            # (T, 3, 2)
    key = np.sort(E, 2); k = key[..., 0] * n + key[..., 1]
    uk, cnt = np.unique(k.ravel(), return_counts=True)
    cross = (v[E[..., 0]] * v[E[..., 1]]) < 0
    seg = [tuple(("e", int(k[t, j])) for j in range(3) if cross[t, j]) for t in np.nonzero(cross.sum(1) == 2)[0]]
    for kk in uk[cnt == 1].tolist():
        a, b = divmod(kk, n); va, vb = v[a], v[b]
        if va > 0 and vb > 0: seg.append((("v", a), ("v", b)))
        elif va > 0 or vb > 0: seg.append((("v", a if va > 0 else b), ("e", kk)))
    def pos(p):
        if p[0] == "v": return s.P[p[1]]
        a, b = divmod(p[1], n); t = v[a] / (v[a] - v[b]); return s.P[a] + t * (s.P[b] - s.P[a])
    adj = {}
    for p, q in seg:
        adj.setdefault(p, []).append(q); adj.setdefault(q, []).append(p)
    seen, loops = set(), []
    for p0 in adj:
        if p0 in seen: continue
        chain = [p0]; seen.add(p0); prev, cur = None, p0
        while True:
            nxt = [q for q in adj[cur] if q != prev and q not in seen]
            if not nxt:
                closed = p0 in adj[cur] and len(chain) > 2; break
            prev, cur = cur, nxt[0]; chain.append(cur); seen.add(cur)
        loops.append((np.array([pos(p) for p in chain]), np.array([p[0] == "v" for p in chain]), closed))
    return loops


def _join(loops, gap=0.015):
    """Open chains joined end to end where their ends are within `gap` (where the contour touches itself the walk
    stops), and closed where their own ends are."""
    done = [(P, B) for P, B, c in loops if c]; opn = [(P, B) for P, B, c in loops if not c]
    while True:
        best = None
        for i in range(len(opn)):
            for j in range(len(opn)):
                if i == j: continue
                for ri in (False, True):
                    for rj in (False, True):
                        a = opn[i][0][::-1] if ri else opn[i][0]; b = opn[j][0][::-1] if rj else opn[j][0]
                        d = np.linalg.norm(a[-1] - b[0])
                        if d < gap and (best is None or d < best[0]):
                            ba = opn[i][1][::-1] if ri else opn[i][1]; bb = opn[j][1][::-1] if rj else opn[j][1]
                            best = (d, i, j, np.vstack([a, b]), np.r_[ba, bb])
        if best is None: break
        _, i, j, P, B = best; opn = [o for k, o in enumerate(opn) if k not in (i, j)] + [(P, B)]
    return [(P, B, True) for P, B in done] + [(P, B, bool(np.linalg.norm(P[0] - P[-1]) < gap)) for P, B in opn]


def resample(P, step, closed=True):
    Q = np.vstack([P, P[:1]]) if closed else P
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; L = d[-1]
    m = max(int(round(L / step)), 4); t = np.linspace(0, L, m, endpoint=not closed)
    return np.stack([np.interp(t, d, Q[:, j]) for j in range(3)], 1), L


def curves(ai):
    """The smoothed outlines longer than TRIM["min_len"] (rest, the rig's space): points, closed, length, whether it
    is the hem (mostly the mesh's boundary), and how far the raw outline strays from it (percentiles, mm)."""
    from mathutils.kdtree import KDTree
    s = Surface(ai); out = []
    for P, onb, closed in _join(outline(s)):
        R, L = resample(P, TRIM["step"], closed)
        if L < TRIM["min_len"]: continue
        S = smooth(R, TRIM["sigma"] / TRIM["step"], closed)
        kd = KDTree(len(S))
        for i, p in enumerate(S): kd.insert(Vector(p), i)
        kd.balance(); dev = np.array([kd.find(Vector(p))[2] for p in R]) * 1000
        out.append(dict(pts=S, closed=closed, length=L, dev=np.percentile(dev, [50, 90, 98, 100]).round(2)))
    low = min(range(len(out)), key=lambda i: out[i]["pts"][:, 2].mean()) if out else None
    for i, c in enumerate(out):                               # the hem: the lowest outline, running round the band
        c["hem"] = i == low and np.ptp(c["pts"][:, 2]) < 0.05
    return s, out


def _top(trees, X, N, reach):
    """Height along N of the topmost of the surfaces in `trees` within `reach` of each X (nan where none)."""
    h = np.full(len(X), np.nan)
    for i in range(len(X)):
        for t in trees:
            hit = t.ray_cast(Vector(X[i] + N[i] * reach), Vector(-N[i]), 2 * reach)
            if hit[0] is not None:
                z = (np.array(hit[0]) - X[i]) @ N[i]
                h[i] = z if np.isnan(h[i]) else max(h[i], z)
    return h


def _group_weights(ai):
    vg = {g.index: g.name for g in ai.vertex_groups}; cache = {}
    def w(v):
        if v not in cache: cache[v] = {vg[g.group]: g.weight for g in ai.data.vertices[v].groups}
        return cache[v]
    return w


def _profile(t, hem):
    """Height of the crown across the ribbon, t from its outer edge (0) to its inner (1)."""
    p = np.sin(np.pi * np.clip(t, 0, 1))
    return np.minimum(1.0, 2.5 * p) ** 0.5 if hem else p ** 0.6


def _lift_rows(H, closed, st):
    """One lift per row, clearing every surface under it, smooth along the outline (H: heights, nan where none)."""
    Lr = np.clip(np.nan_to_num(np.nanmax(np.where(np.isnan(H), -1.0, H), 1), nan=0.0), *TRIM["lift"])
    w = int(round(0.008 / st))
    if closed: Lr = np.max(np.stack([np.roll(Lr, j) for j in range(-w, w + 1)]), 0)
    return smooth(Lr, 0.004 / st, closed)


def _walls(X, NN, Hs):
    """The ribbon's cross-section closed down past the surfaces at both edges (the GLB stands 1.5 mm off our skin:
    no gap shows under its edges)."""
    Hs = np.concatenate([Hs[:, :1] - TRIM["wall"], Hs, Hs[:, -1:] - TRIM["wall"]], 1)
    X = np.concatenate([X[:, :1], X, X[:, -1:]], 1); NN = np.concatenate([NN[:, :1], NN, NN[:, -1:]], 1)
    return X + NN * Hs[..., None]


def _edge(s, btree, C, closed):
    """The binding along the outline C: it lies flat across (1 cm: the surface's curve under it is a fraction of a
    millimetre), lifted to clear every surface under it. Returns its centre line on the surface, the direction into
    the bra, its vertices (rows x columns), the winding's sign, and diagnostics."""
    st = TRIM["step"]; out_w, in_w, rise = TRIM["edge"]; K = TRIM["cols"]; m = len(C)
    T = (np.roll(C, -1, 0) - np.roll(C, 1, 0)) if closed else np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    Q, Nn, _, _ = s.nearest(C)
    Q = smooth(Q, 0.003 / st, closed); Nn = smooth(Nn, 0.006 / st, closed)
    Nn -= (Nn * T).sum(1)[:, None] * T; Nn /= np.maximum(np.linalg.norm(Nn, axis=1), 1e-12)[:, None]
    B = np.cross(Nn, T)
    side = s.vis_at(Q + B * 0.004) - s.vis_at(Q - B * 0.004)
    sign = 1.0 if np.mean(side) >= 0 else -1.0; B *= sign                    # B points into the bra
    d = np.linspace(-out_w, in_w, K); t = (d + out_w) / (out_w + in_w)
    X = Q[:, None, :] + B[:, None, :] * d[None, :, None]; NN = np.repeat(Nn[:, None, :], K, 1)
    H = _top((s.tree, btree), X.reshape(-1, 3), NN.reshape(-1, 3), TRIM["reach"]).reshape(m, K)
    Hs = _lift_rows(H, closed, st)[:, None] + TRIM["base"] + rise * _profile(t, False)[None, :]
    return Q, B, _walls(X, NN, Hs), sign, round(float(np.mean(np.sign(side) == sign)), 3), round(float(np.isnan(H).mean()), 3)


def _hits(tree, o, d, far):
    """Distances along d from o of every hit on `tree` up to `far`."""
    out, t = [], 0.0
    while t < far:
        h = tree.ray_cast(Vector(o + d * t), Vector(d), far - t)
        if h[0] is None: break
        t += h[3] + 1e-5; out.append(t)
    return out


def _hem(s, btree, bins=360):
    """The underband: a sleeve round the torso over the band's lowest TRIM["hem"], on the outermost surface (the
    GLB's band, or our back where it rose through it), level with the band's bottom (its lowest visible bra per
    direction from the torso's axis, smoothed). The GLB's band is coarse at the back (2-4 cm triangles), and its
    outline there wandered; this does not follow it."""
    out_w, in_w, rise = TRIM["hem"]; K = TRIM["cols"] + 4
    on = s.vis > 0.5; P = s.P[on]; band = P[P[:, 2] < P[:, 2].min() + 0.06]
    c = band[:, :2].mean(0); ang = np.arctan2(band[:, 1] - c[1], band[:, 0] - c[0])
    k = np.minimum(((ang + np.pi) / (2 * np.pi) * bins).astype(int), bins - 1)
    bot = np.full(bins, np.inf); np.minimum.at(bot, k, band[:, 2]); ok = np.isfinite(bot)
    th = (np.arange(bins) + 0.5) / bins * 2 * np.pi - np.pi
    bot = np.interp(th, th[ok], bot[ok], period=2 * np.pi); bot = smooth(bot, 6, True)
    dirs = np.stack([np.cos(th), np.sin(th), np.zeros(bins)], 1)
    dz = np.linspace(-out_w, in_w, K); t = (dz + out_w) / (out_w + in_w)
    R = np.full((bins, K), np.nan)
    for i in range(bins):
        for j in range(K):
            o = np.array([c[0], c[1], bot[i] + dz[j]])
            rb = _hits(btree, o, dirs[i], 0.3); rg = _hits(s.tree, o, dirs[i], 0.3)
            if not rb and not rg: continue
            r0 = rb[0] if rb else min(rg)
            R[i, j] = max([r0] + [r for r in rb + rg if r < r0 + 0.012])
    miss = float(np.isnan(R).mean())
    for j in range(K):
        col = R[:, j]; okc = ~np.isnan(col)
        R[:, j] = np.interp(th, th[okc], col[okc], period=2 * np.pi) if okc.any() else np.nanmedian(R)
    Rs = smooth(R, 3, True)
    for _ in range(2): Rs[:, 1:-1] = 0.25 * Rs[:, :-2] + 0.5 * Rs[:, 1:-1] + 0.25 * Rs[:, 2:]
    Rs = smooth(np.maximum(Rs, R), 2, True) + TRIM["base"] + rise * _profile(t, True)[None, :]
    O = np.stack([np.repeat(c[None, :], bins, 0)[:, 0], np.repeat(c[None, :], bins, 0)[:, 1], bot], 1)
    X = O[:, None, :] + np.array([0, 0, 1.0])[None, None, :] * dz[None, :, None]
    NN = np.repeat(dirs[:, None, :], K, 1)
    V = _walls(X, NN, Rs)
    Q = V[:, 1 + K // 2] - dirs * (TRIM["base"] + rise)
    B = np.repeat(np.array([[0, 0, 1.0]]), bins, 0)
    return Q, B, V, out_w, in_w


def _cut(ai, s, lines, hemq, colour):
    """The GLB's bra ends under the bindings. Its vertices in the bra's zone get their signed distance into the bra
    from the nearest binding's centre line (point attribute 'trimsd') and how near they are to it ('trimnear': 1 up
    to TRIM["near"], fading out over as much again; 0 outside the zone); the material (_cut_nodes), as far as they
    are near: inside the binding's outer edge, skin-coloured texels take the bra's colour and are opaque (notches
    deeper than the binding); outside it, bra-coloured texels take the skin's colour, and the edge's cut-out ring
    (ai_body._bra_edge_zone, over our own skin) is transparent. The GLB's ragged edge, frayed past the binding or
    notched under it, does not show. Elsewhere outside the bindings the GLB's own skin is what shows (by the
    neckline and the back's scoop it reaches the head and stays: ai_body._lateral_skin), and stays opaque. (Both
    attributes vary smoothly over the GLB's triangles: with a flag instead of 'trimnear', a triangle across its edge
    drew an opaque zigzag in the neckline.)"""
    from mathutils.kdtree import KDTree
    Q = np.concatenate([q for q, _ in lines]); B = np.concatenate([b for _, b in lines])
    kd = KDTree(len(Q))
    for i, q in enumerate(Q): kd.insert(Vector(q), i)
    kd.balance()
    kh = KDTree(len(hemq))
    for i, q in enumerate(hemq): kh.insert(Vector(q), i)
    kh.balance()
    sd = np.zeros(s.n); nr = np.zeros(s.n); body = np.zeros(s.n)
    for v in np.nonzero(s.zone & ~s.hidden)[0]:                   # the covered layers keep ai_body's alpha
        q, i, d = kd.find(Vector(s.P[v]))
        sd[v] = (s.P[v] - Q[i]) @ B[i]; nr[v] = np.clip(2.0 - d / TRIM["near"], 0.0, 1.0)
        if sd[v] > 0: body[v] = (1.0 - nr[v]) * np.clip((s.P[v, 2] - kh.find(Vector(s.P[v]))[0][2]) / 0.005, 0.0, 1.0)
    me = ai.data
    # the covered layers go: posed, the back's under-layer of skin pokes out through the bra over the spine
    hide = s.buried.astype(float)
    for name, val in (("trimsd", sd), ("trimnear", nr), ("trimbody", body), ("trimhide", hide)):
        a = me.attributes.get(name) or me.attributes.new(name, "FLOAT", "POINT"); a.data.foreach_set("value", val[s.inv].astype(np.float32))
    # the colours to paint with: the skin's and the bra's nearby (texels surely one or the other, spread over the
    # surface; a single skin colour drew pale zigzags on the chest, where the texture's own skin is shaded)
    col = _sample(s.tex, s.uv); sh = _share(col); wv = s.inv[s.vi]; a_, b_, deg = s.edges
    for name, sel in (("trimskin", sh < 0.1), ("trimbra", sh > 0.9)):
        w = np.bincount(wv, sel.astype(float), s.n); c = np.stack([np.bincount(wv, col[:, k] * sel, s.n) for k in range(3)], 1)
        for _ in range(TRIM["spread"]):
            w = 0.5 * w + 0.5 * (np.bincount(a_, w[b_], s.n) + np.bincount(b_, w[a_], s.n)) / deg
            c = 0.5 * c + 0.5 * np.stack([np.bincount(a_, c[b_, k], s.n) + np.bincount(b_, c[a_, k], s.n) for k in range(3)], 1) / deg[:, None]
        fall = np.median(col[sel], 0) if sel.any() else colour
        c = np.where(w[:, None] > 1e-4, c / np.maximum(w, 1e-9)[:, None], fall)
        at = me.color_attributes.get(name) or me.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.c_[c[s.inv], np.ones(len(s.inv))].astype(np.float32).ravel())
    _cut_nodes(me.materials[0])
    return {"near": int((nr > 0).sum()), "outside": int(((nr > 0.99) & (sd < -TRIM["edge"][0])).sum()), "hidden": int(s.hidden.sum())}


def _cut_nodes(mat):
    nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    orig = nt.nodes["BraCutAlpha"].outputs[0]                                         # what reads the alpha
    chain = [n for n in nt.nodes if n.name == "BraCutAlpha" or n.name.startswith("TrimAlpha")]
    users = [l.to_socket for n in chain for l in n.outputs[0].links if not l.to_node.name.startswith("Trim")]
    users = users or [bs.inputs["Alpha"]] + ([nt.nodes["BackAlpha"].inputs[0]] if "BackAlpha" in nt.nodes else [])
    for n in [n for n in nt.nodes if n.name.startswith("Trim")]:
        if n.name == "TrimColor" and n.inputs[6].links:          # unhook the colour mix it inserted
            nt.links.new(n.inputs[6].links[0].from_socket, bs.inputs["Base Color"])
        nt.nodes.remove(n)
    def node(kind, name, op=None, **kw):
        n = nt.nodes.new(kind); n.name = name
        if op: n.operation = op
        for k, v in kw.items(): setattr(n, k, v)
        return n
    def math(name, op, a, b):
        n = node("ShaderNodeMath", name, op)
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)): n.inputs[i].default_value = x
            else: nt.links.new(x, n.inputs[i])
        return n.outputs[0]
    out_w, soft = TRIM["edge"][0], TRIM["cut_soft"]
    sd = node("ShaderNodeAttribute", "TrimSD", attribute_name="trimsd").outputs["Fac"]
    near = node("ShaderNodeAttribute", "TrimNear", attribute_name="trimnear").outputs["Fac"]
    mr = node("ShaderNodeMapRange", "TrimInside", clamp=True); nt.links.new(sd, mr.inputs["Value"])
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = -out_w - soft, -out_w + soft
    w_in = math("TrimIn", "MULTIPLY", near, mr.outputs[0]); w_out = math("TrimOut", "SUBTRACT", near, w_in)
    body = node("ShaderNodeAttribute", "TrimBody", attribute_name="trimbody").outputs["Fac"]
    w_in = math("TrimInBody", "ADD", w_in, body)       # and the bra's body, away from the bindings: its skin-coloured blotches
    fade = nt.nodes["AIFade"].outputs["Fac"]; cut = nt.nodes["BraCutAttr"].outputs["Fac"]
    a_out = math("TrimAlphaOut", "MULTIPLY", orig, math("TrimKeepRing", "SUBTRACT", 1.0, cut))
    alpha = math("TrimAlpha", "ADD", math("TrimAlphaA", "ADD", orig, math("TrimAlphaInD", "MULTIPLY", w_in, math("TrimAlphaInR", "SUBTRACT", fade, orig))),
                 math("TrimAlphaOutD", "MULTIPLY", w_out, math("TrimAlphaOutR", "SUBTRACT", a_out, orig)))
    hide = node("ShaderNodeAttribute", "TrimHide", attribute_name="trimhide").outputs["Fac"]
    alpha = math("TrimAlphaHide", "MULTIPLY", alpha, math("TrimShown", "SUBTRACT", 1.0, hide))
    for u in users: nt.links.new(alpha, u)
    skinness = nt.nodes["BraCutSkin"].outputs[0]
    src = bs.inputs["Base Color"].links[0].from_socket
    bra = node("ShaderNodeAttribute", "TrimBra", attribute_name="trimbra").outputs["Color"]
    skin = node("ShaderNodeAttribute", "TrimSkin", attribute_name="trimskin").outputs["Color"]
    c1 = node("ShaderNodeMix", "TrimColor", data_type="RGBA"); nt.links.new(src, c1.inputs[6]); nt.links.new(bra, c1.inputs[7])
    nt.links.new(math("TrimRecolIn", "MULTIPLY", w_in, skinness), c1.inputs[0])
    c2 = node("ShaderNodeMix", "TrimColorOut", data_type="RGBA"); nt.links.new(c1.outputs[2], c2.inputs[6]); nt.links.new(skin, c2.inputs[7])
    nt.links.new(math("TrimRecolOut", "MULTIPLY", w_out, math("TrimShare", "SUBTRACT", 1.0, skinness)), c2.inputs[0])
    nt.links.new(c2.outputs[2], bs.inputs["Base Color"])


def build(ai, rig):
    """The binding (object NAME, skinned to the rig like the GLB) on the GLB `ai` in its rest pose."""
    old = bpy.data.objects.get(NAME)
    if old is not None:
        me_old = old.data; bpy.data.objects.remove(old, do_unlink=True); bpy.data.meshes.remove(me_old)
    s, cv = curves(ai)
    body = bpy.data.objects["Body"]; M = np.array(rig.matrix_world.inverted() @ body.matrix_world)
    bco = np.empty(len(body.data.vertices) * 3); body.data.vertices.foreach_get("co", bco)
    bco = bco.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    btree = BVHTree.FromPolygons([tuple(p) for p in bco], [tuple(p.vertices) for p in body.data.polygons])
    weights = _group_weights(ai); verts, faces, cols, wts, info, lines, hemq = [], [], [], [], [], [], None
    for c in cv:
        C, closed, hem = c["pts"], c["closed"], c["hem"]; st = TRIM["step"]
        if hem:
            Q, B, V, out_w, in_w = _hem(s, btree); closed = True; sign = 1.0; agree = miss = None; hemq = Q
        else:
            Q, B, V, sign, agree, miss = _edge(s, btree, C, closed); out_w, in_w, _ = TRIM["edge"]; lines.append((Q, B))
        m, K = V.shape[:2]
        # the bra's colour just inside the ribbon (texels that are surely bra), smoothed along it
        rgb = np.zeros((m, 3)); cnt = np.zeros(m)
        for dd in TRIM["inside"]:
            _, _, Fi, Bc = s.nearest(Q + B * (in_w + dd))
            uv = (Bc[:, :, None] * s.uvf[Fi]).sum(1); col = _sample(s.tex, uv); ok = _share(col) > 0.8
            rgb[ok] += col[ok]; cnt[ok] += 1
        good = cnt > 0; med = np.median(rgb[good] / cnt[good, None], 0) if good.any() else np.array([0.45, 0.18, 0.23])
        rgb = np.where(good[:, None], rgb / np.maximum(cnt, 1)[:, None], med)
        rgb = smooth(rgb, TRIM["colour_sigma"] / st, closed)
        # skinned like the GLB's surface nearest each vertex
        _, _, Fi, Bc = s.nearest(V.reshape(-1, 3))
        for f, bc in zip(Fi, Bc):
            acc = {}
            for j in range(3):
                for g, w in weights(int(s.fv[f, j])).items(): acc[g] = acc.get(g, 0.0) + bc[j] * w
            wts.append(acc)
        base = len(verts); verts.extend(V.reshape(-1, 3).tolist()); cols.extend(np.repeat(rgb, K, 0).tolist())
        for i in range(m if closed else m - 1):
            a, b = base + i * K, base + ((i + 1) % m) * K
            for k in range(K - 1):
                faces.append((a + k, b + k, b + k + 1, a + k + 1) if sign > 0 else (a + k, a + k + 1, b + k + 1, b + k))
        info.append(dict(length_cm=round(c["length"] * 100, 1), closed=closed, hem=hem, dev_mm=c["dev"].tolist(),
                         inward_agree=agree, ray_miss=miss))
    cut = _cut(ai, s, lines, hemq, np.median(np.array(cols), 0))
    me = bpy.data.meshes.new(NAME); me.from_pydata(verts, [], faces); me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ca = me.color_attributes.new("trimcol", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.c_[np.array(cols), np.ones(len(cols))].astype(np.float32).ravel())
    ob = bpy.data.objects.new(NAME, me); bpy.context.scene.collection.objects.link(ob)
    ob.parent = rig; ob.matrix_parent_inverse.identity(); ob.matrix_world = rig.matrix_world.copy()
    groups = {}
    for v, acc in enumerate(wts):
        tot = sum(acc.values()) or 1.0
        for g, w in acc.items():
            if w / tot > 1e-3: groups.setdefault(g, []).append((v, w / tot))
    for g, lst in groups.items():
        vg = ob.vertex_groups.new(name=g)
        for v, w in lst: vg.add([v], w, "REPLACE")
    src = next(md for md in ai.modifiers if md.type == "ARMATURE")
    md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig
    md.use_deform_preserve_volume = src.use_deform_preserve_volume
    me.materials.append(_material())
    ob.hide_viewport = ai.hide_viewport; ob.hide_render = False
    return {"curves": info, "verts": len(verts), "cut": cut}


def _material():
    mat = bpy.data.materials.get(NAME) or bpy.data.materials.new(NAME); mat.use_nodes = True; nt = mat.node_tree
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.get("TrimCol") or nt.nodes.new("ShaderNodeAttribute"); at.name = "TrimCol"; at.attribute_name = "trimcol"
    nt.links.new(at.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = TRIM["roughness"]; bs.inputs["Sheen Weight"].default_value = TRIM["sheen"]
    return mat
