"""Fit the character's face shape to the reference photo with MediaPipe Face Landmarker (478 points).

One iteration:
  render_fit_view()  -> front orthographic render of the bare face geometry (no photo texture, no bangs)
  detect()           -> 478 landmarks on that render (same detector as the reference)
  solve_layer()      -> similarity-align the reference to ours, take the residuals of the shape landmarks,
                        lift them to 3D (ray-cast onto the mesh) and store a Gaussian-RBF displacement layer
mhlib.build() applies all stored layers to the MakeHuman base mesh, so eyes, brows, lashes, teeth and the
skeleton follow the new face.
"""
import bpy, bmesh, json, math, os, subprocess
from mathutils import Vector, Matrix
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(HERE, "face_fit.json")
VPY = os.path.join(HERE, "mpenv/.venv/bin/python")
REG = json.load(open(os.path.join(HERE, "face_regions.json")))
RES = 840; ORTHO = 0.30
STRENGTH = 0.0            # scale of the stored displacement layers when applied (1 = full likeness to the photo).
                          # Off: the photo shows a broad smile, and its full cheeks read as jowls on a relaxed face.

def shape_weights():
    w = np.zeros(478)
    for k, wt in (("FACE_OVAL", 1.0), ("NOSE", 1.0), ("LEFT_EYEBROW", 0.8), ("RIGHT_EYEBROW", 0.8)):
        w[REG[k]] = np.maximum(w[REG[k]], wt)
    w[REG["LIPS"]] = 0.0; w[468:] = 0.0                        # expression and irises are not shape
    return w

def _cam():
    sc = bpy.context.scene
    cam = bpy.data.objects.get("FitCam")
    if cam is None:
        cd = bpy.data.cameras.new("FitCam"); cd.type = "ORTHO"
        cam = bpy.data.objects.new("FitCam", cd); sc.collection.objects.link(cam)
    return cam

def render_fit_view(path):
    import mhlib, mhpose
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    sc = bpy.context.scene; rig = bpy.data.objects["Rig"]
    ez, ey = mhlib.eye_level(bpy.data.objects["Body"])
    ez += rig.location.z
    cam = _cam(); cam.data.ortho_scale = ORTHO
    cam.location = Vector((0, -2.0, ez - 0.035)); cam.rotation_euler = (math.radians(90), 0, 0)
    hide = [o for o in bpy.data.objects if o.name in ("Bangs", "SideWisps") and not o.hide_render]
    for o in hide: o.hide_render = True
    m = bpy.data.materials["Skin"]; mix = m.node_tree.nodes["FaceMix"]
    link = mix.inputs[0].links[0] if mix.inputs[0].links else None
    src = link.from_socket if link else None
    if link: m.node_tree.links.remove(link)
    mix.inputs[0].default_value = 0.0
    old = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples)
    sc.camera = cam; sc.render.resolution_x = sc.render.resolution_y = RES; sc.cycles.samples = 24
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples = old
    if src is not None: m.node_tree.links.new(src, mix.inputs[0])
    for o in hide: o.hide_render = False
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    return cam.location.copy()

def detect(img, out_json):
    r = subprocess.run([VPY, os.path.join(HERE, "mpenv/face_detect.py"), out_json, img], capture_output=True, text=True)
    d = json.load(open(out_json))[os.path.basename(img)]
    if d is None: raise RuntimeError("no face found in " + img)
    return np.array(d["lm"])

def _similarity(src, dst, w):
    """Weighted 2D similarity (scale, rotation, translation) mapping src -> dst."""
    W = w / w.sum(); ms = (src * W[:, None]).sum(0); md = (dst * W[:, None]).sum(0)
    A = src - ms; B = dst - md
    H = (A * W[:, None]).T @ B; U, S_, Vt = np.linalg.svd(H)
    R = (U @ Vt).T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = (U @ Vt).T
    s = S_.sum() / (W * (A ** 2).sum(1)).sum()
    return s, R, md - s * (R @ ms)

def nme(ours, ref, w):
    """Normalised mean error (inter-ocular) of the shape landmarks after similarity alignment, in %."""
    s, R, t = _similarity(ref[:, :2], ours[:, :2], w)
    al = (s * (R @ ref[:, :2].T)).T + t
    iod = np.linalg.norm(ours[33, :2] - ours[263, :2])
    m = w > 0
    return float(100 * np.linalg.norm(al[m] - ours[m, :2], axis=1).mean() / iod)

def solve_layer(cam_loc, ours_n, ref_n, gain=0.8, sigma=0.016, lam=0.03, depth_gain=0.4):
    rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    w = shape_weights()
    # our landmarks in metres on the camera plane (x right = +X, y up = +Z)
    ours = np.c_[(ours_n[:, 0] - 0.5) * ORTHO, (0.5 - ours_n[:, 1]) * ORTHO]
    ref = np.c_[ref_n[:, 0], -ref_n[:, 1]]
    s, R, t = _similarity(ref, ours, w)
    ref_al = (s * (R @ ref.T)).T + t
    d2 = ref_al - ours
    dz = (ref_n[:, 2] * s - ours_n[:, 2] * ORTHO) * depth_gain        # MediaPipe z: smaller = closer to camera
    # lift to 3D on the rest mesh (rig-local), smile off
    import mhpose
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); be = body.evaluated_get(dg); me = be.to_mesh()
    bm = bmesh.new(); bm.from_mesh(me); bm.transform(be.matrix_world); tree = BVHTree.FromBMesh(bm); bm.free(); be.to_mesh_clear()
    inv = rig.matrix_world.inverted()
    cx = ours[:, 0].mean()
    centers, deltas, wts = [], [], []
    for i in np.nonzero(w)[0]:
        x, z = ours[i]
        if i in REG["FACE_OVAL"]: x -= np.sign(x - cx) * 0.0015      # silhouette points: aim just inside
        o = Vector((x, cam_loc.y, z + cam_loc.z))
        h = tree.ray_cast(o, Vector((0, 1, 0)))
        if h[0] is None: continue
        centers.append(inv @ h[0]); deltas.append((d2[i, 0], dz[i], d2[i, 1])); wts.append(w[i])
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    C = np.array([tuple(c) for c in centers]); D = np.array(deltas) * gain * np.array(wts)[:, None]
    K = np.exp(-((C[:, None, :] - C[None, :, :]) ** 2).sum(-1) / (2 * sigma ** 2)) + lam * np.eye(len(C))
    Wt = np.linalg.solve(K, D)
    layers = json.load(open(FIT)) if os.path.exists(FIT) else []
    layers.append({"centers": C.tolist(), "weights": Wt.tolist(), "sigma": sigma})
    json.dump(layers, open(FIT, "w"))
    return len(C), float(np.abs(D).max())

def apply_layers(P, eye_centers=()):
    """Called by mhlib.build(): displace the MakeHuman base vertices (MH units, P[i] = [x, y, z]).
    The eyes and lids are protected (no displacement within 14 mm of an eyeball, full at 30 mm),
    so their natural shape and size are kept."""
    if STRENGTH == 0 or not os.path.exists(FIT): return 0
    import mhlib
    X = np.array([tuple(mhlib.mh2bl(p)) for p in P])
    tot = np.zeros_like(X)
    guard = np.ones(len(X))
    for c in eye_centers:
        d = np.linalg.norm(X - np.array(tuple(c)), axis=1)
        guard = np.minimum(guard, np.clip((d - 0.014) / 0.016, 0, 1))
    for L in json.load(open(FIT)):
        C = np.array(L["centers"]); Wt = np.array(L["weights"]); s2 = 2 * L["sigma"] ** 2
        near = np.nonzero(((X[:, None, :] - C.min(0)) > -6 * L["sigma"]).all(-1)[:, 0] & ((X - C.max(0)) < 6 * L["sigma"]).all(-1))[0]
        Kv = np.exp(-((X[near][:, None, :] - C[None, :, :]) ** 2).sum(-1) / s2)
        dX = (Kv @ Wt) * guard[near][:, None] * STRENGTH; X[near] += dX; tot[near] += dX
    for i in range(len(P)):                                     # Blender (x, y, z) -> MH (x*10, z*10, -y*10)
        P[i][0] += tot[i, 0] * 10; P[i][1] += tot[i, 2] * 10; P[i][2] += -tot[i, 1] * 10
    return int((np.linalg.norm(tot, axis=1) > 1e-4).sum())
