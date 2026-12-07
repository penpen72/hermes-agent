"""Split the user's AI model (see ai_body.py) into torso / left arm / right arm along its surface.

Runs outside Blender (scipy):  uv run --with "numpy>=1.26,<3" --with "scipy>=1.11,<2" python -I ai_segment.py IN OUT
IN  (written by ai_body._segment): co = vertex positions (aligned, world), edges, shoulder = upperarm01 heads (L, R),
     key (copied to OUT: ai_body reuses OUT while the key matches).
OUT: label  0 torso/head, 1 left arm, 2 right arm                    (per GLB vertex)
     arm    the arm whose torso/arm boundary is nearest (0: none within BAND)
     sdist  signed distance along the surface to that boundary, + inside the arm
     piece  connected piece of the GLB as stored (split along texture seams): hair strands come in their own pieces

The GLB arms hang close to the torso, so a nearest-point weight transfer glues them together. Along the surface,
though, the arm's outer side is far from the torso: an arm is the part near the arm's axis that is reachable from
the arm's outer side within ARM_GEO.
glTF splits vertices along texture seams (the GLB is ~4400 pieces), so vertices at one position are welded first.
"""
import sys
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra, connected_components

WELD = 2e-6          # vertices closer than this are one point
ARM_RADIUS = 0.065   # arm candidates: this close to the arm's axis
ARM_GEO = 0.11       # ... and this close, along the surface, to the arm's outer side
BAND = 0.05          # boundary distances are computed up to this far

def arm_axis(P, sh, sg):
    """Line through the centres of the arm's cross-sections where it is clear of the torso (gap > 8 mm)."""
    pts = []
    for z in np.arange(sh[2] - 0.08, P[:, 2].min() + 0.015, -0.01):
        s = P[(np.abs(P[:, 2] - z) < 0.004) & (sg * P[:, 0] > 0.02)]
        if len(s) < 20: continue
        xs = np.sort(sg * s[:, 0]); g = np.diff(xs); k = int(np.argmax(g))
        if g[k] < 0.008: continue
        arm = s[sg * s[:, 0] > xs[k] + 1e-6]
        if 40 < len(arm) < 600: pts.append(arm.mean(0))
    Q = np.array(pts); c = Q.mean(0); u = np.linalg.svd(Q - c)[2][0]
    return (-u if u[2] > 0 else u), c

def main(src, dst):
    d = np.load(src); co, ed, shoulder = d["co"], d["edges"], d["shoulder"]
    _, canon, inv = np.unique(np.round(co / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); P = co[canon]; m = len(P)
    e = inv[ed]; e = e[e[:, 0] != e[:, 1]]; L = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    A = sp.coo_matrix((L, (e[:, 0], e[:, 1])), shape=(m, m)).tocsr(); A = A.maximum(A.T)
    label = np.zeros(m, np.int8)
    for k, sg, sh in ((1, 1, shoulder[0]), (2, -1, shoulder[1])):
        u, c = arm_axis(P, sh, sg)
        top = c + u * ((sh[2] - 0.02 - c[2]) / u[2])
        rel = P - top; t = rel @ u; radial = rel - np.outer(t, u); perp = np.linalg.norm(radial, axis=1)
        near = (perp < ARM_RADIUS) & (t > 0.04)
        out = np.array([sg, 0.0, 0.0]); out -= u * (out @ u); out /= np.linalg.norm(out)
        seeds = np.nonzero(near & (radial @ out > 0.02) & (t > 0.08))[0]
        geo = dijkstra(A, directed=False, indices=seeds, min_only=True, limit=ARM_GEO + 0.05)
        label[near & (geo < ARM_GEO)] = k
    # signed distance to each arm's boundary (edges joining that arm to the torso)
    arm = np.zeros(m, np.int8); sdist = np.full(m, np.inf, np.float32); best = np.full(m, np.inf)
    for k in (1, 2):
        cut = e[(label[e[:, 0]] != label[e[:, 1]]) & ((label[e[:, 0]] == k) | (label[e[:, 1]] == k))]
        dist = dijkstra(A, directed=False, indices=np.unique(cut), min_only=True, limit=BAND)
        ok = (dist < best) & ((label == 0) | (label == k)); best[ok] = dist[ok]; arm[ok] = k
        sdist[ok] = np.where(label[ok] == k, dist[ok], -dist[ok])
    n = len(co); g = sp.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n))
    piece = connected_components(g, directed=False)[1].astype(np.int32)
    np.savez(dst, label=label[inv], arm=arm[inv], sdist=sdist[inv], piece=piece, key=d["key"])
    print("welded", m, "left arm", int((label == 1).sum()), "right arm", int((label == 2).sum()),
          "band", int(np.isfinite(sdist).sum()))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
