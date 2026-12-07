"""Load the user's AI-generated model (ai_ref/3d_result.glb: one textured mesh, head to waist, no skeleton) and place
it on the character with landmarks (MediaPipe Pose for the shoulders, Face Mesh for the face). ai_body.py builds the
character from it. The GLB stays local (ai_ref/), like the reference images.

History: transferring only its face onto the MakeHuman head failed (its eyes and nostrils are painted on and did not
line up with our eyeballs and nose: double eyes, dark spots on the nose tip); attaching only its head left a neck
that looked wrong. The whole upper body is used now.
"""
import bpy, bmesh, json, math, os, subprocess
from mathutils import Vector, Matrix
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "ai_ref")
GLB = os.path.join(REF, "3d_result.glb")
VPY = os.path.join(HERE, "mpenv/.venv/bin/python")
RES = 840
ALIGN_LM = (33, 133, 362, 263, 6, 1, 2, 61, 291, 152, 0, 17)     # eye corners, nose bridge/tip/base, mouth, chin
NAME = "AIBody"

def import_ai():
    old = bpy.data.objects.get(NAME)
    if old is not None: bpy.data.objects.remove(old, do_unlink=True)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=GLB)
    ob = next(o for o in bpy.data.objects if o not in before and o.type == "MESH")
    for o in [o for o in bpy.data.objects if o not in before and o is not ob]: bpy.data.objects.remove(o, do_unlink=True)
    ob.name = NAME; ob.hide_render = True; ob.parent = None
    return ob

def _ortho_render(path, centre, scale, hide, show=()):
    sc = bpy.context.scene
    cam = bpy.data.objects.get("FitCam")
    if cam is None:
        cd = bpy.data.cameras.new("FitCam"); cd.type = "ORTHO"; cam = bpy.data.objects.new("FitCam", cd); sc.collection.objects.link(cam)
    cam.data.ortho_scale = scale; cam.location = Vector((centre.x, centre.y - 3.0, centre.z)); cam.rotation_euler = (math.radians(90), 0, 0)
    saved = [(o, o.hide_render) for o in bpy.data.objects]
    for o in bpy.data.objects:
        if o.type in ("MESH", "CURVES") and o.name in hide: o.hide_render = True
        if o.name in show: o.hide_render = False
    old = (sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples, sc.render.filepath)
    sc.camera = cam; sc.render.resolution_x = sc.render.resolution_y = RES; sc.cycles.samples = 24
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    sc.camera, sc.render.resolution_x, sc.render.resolution_y, sc.cycles.samples, sc.render.filepath = old
    for o, h in saved: o.hide_render = h
    return cam

def _detect(img):
    out = img + ".json"
    subprocess.run([VPY, os.path.join(HERE, "mpenv/face_detect.py"), out, img], capture_output=True, text=True)
    d = json.load(open(out))[os.path.basename(img)]
    if d is None: raise RuntimeError("no face found in " + img)
    return np.array(d["lm"])

def _lift(lm, cam, objs, ids):
    """Landmarks (normalised image coords of an ortho front view) -> 3D points on the first surface hit."""
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get(); trees = []
    for o in objs:
        e = o.evaluated_get(dg); me = e.to_mesh(); bm = bmesh.new(); bm.from_mesh(me); bm.transform(e.matrix_world)
        trees.append(BVHTree.FromBMesh(bm)); bm.free(); e.to_mesh_clear()
    s = cam.data.ortho_scale; out = {}
    for i in ids:
        x = cam.location.x + (lm[i, 0] - 0.5) * s; z = cam.location.z + (0.5 - lm[i, 1]) * s
        hits = [t.ray_cast(Vector((x, cam.location.y, z)), Vector((0, 1, 0))) for t in trees]
        hits = [h for h in hits if h[0] is not None]
        if hits: out[i] = np.array(tuple(min(hits, key=lambda h: h[3])[0]))
    return out

def _umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); A, B = src - ms, dst - md
    U, S, Vt = np.linalg.svd(B.T @ A / len(src)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / ((A ** 2).sum() / len(src))
    return s, R, md - s * R @ ms

def _detect_pose(img):
    out = img + ".json"
    subprocess.run([VPY, os.path.join(HERE, "mpenv/detect.py"), out, img], capture_output=True, text=True)
    d = json.load(open(out)).get(os.path.basename(img))
    if not d: raise RuntimeError("no body found in " + img)
    return np.array(d["image"])[:, :3]

def align_body(ai):
    """Put the GLB on the character's shoulders: uniform scale from the shoulder width, translation from the shoulder
    midpoint (MediaPipe Pose landmarks 11 and 12, lifted onto each surface from a front view). The head then sits on its
    own neck at its own proportions. Aligning on the face instead put the GLB's throat 3 cm in front of our neck."""
    import mhlib, mhpose
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]
    B = rig.data.bones; sh = rig.matrix_world @ ((B["upperarm01.L"].head_local + B["upperarm01.R"].head_local) / 2)
    cam = _ortho_render(os.path.join(HERE, "ai_lm_ours_body.png"), Vector((0, sh.y, sh.z + 0.05)), 0.80, {NAME}, {"Body"})
    P_o = _lift(_detect_pose(os.path.join(HERE, "ai_lm_ours_body.png")), cam, [body], (11, 12))
    vs = [ai.matrix_world @ v.co for v in list(ai.data.vertices)[::40]]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs))); hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    cam = _ortho_render(os.path.join(HERE, "ai_lm_glb_body.png"), (lo + hi) / 2, 1.05 * (hi.z - lo.z),
                        {o.name for o in bpy.data.objects if o is not ai}, {NAME})
    P_a = _lift(_detect_pose(os.path.join(HERE, "ai_lm_glb_body.png")), cam, [ai], (11, 12))
    if len(P_o) < 2 or len(P_a) < 2: raise RuntimeError("shoulders not found")
    s = np.linalg.norm(P_o[11] - P_o[12]) / np.linalg.norm(P_a[11] - P_a[12])
    t = (P_o[11] + P_o[12]) / 2 - s * (P_a[11] + P_a[12]) / 2
    ai.matrix_world = Matrix.Translation(Vector(t)) @ Matrix.Scale(s, 4) @ ai.matrix_world; bpy.context.view_layer.update()
    mhpose.SMILE_ON = True
    return {"scale": round(float(s), 4), "shoulder_width_mm": round(float(np.linalg.norm(P_o[11] - P_o[12])) * 1000)}

def face_transform(ai):
    """Similarity (s, R, t) taking the GLB's face, as placed now, onto the character's face (world space)."""
    import mhlib, mhpose
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]
    ez, ey = mhlib.eye_level(body); c_ours = Vector((0, ey, ez + rig.location.z - 0.035))
    hide = {"Bangs", "SideWisps", "ScalpHair", "Ponytail", "Flyaways", NAME}
    cam = _ortho_render(os.path.join(HERE, "ai_lm_ours.png"), c_ours, 0.30, hide, {"Body", "Eyes", "Eyelashes", "Lashes", "BrowHairs"})
    lm_o = _detect(os.path.join(HERE, "ai_lm_ours.png"))
    P_o = _lift(lm_o, cam, [body], range(468))
    # the GLB on its own, framed on its head (top 30 % of its height)
    vs = [ai.matrix_world @ v.co for v in list(ai.data.vertices)[::40]]
    zmax = max(v.z for v in vs); zmin = min(v.z for v in vs); H = zmax - zmin
    c_ai = Vector((sum(v.x for v in vs) / len(vs), min(v.y for v in vs), zmax - 0.205 * H))
    cam = _ortho_render(os.path.join(HERE, "ai_lm_glb.png"), c_ai, 0.30 * H, {o.name for o in bpy.data.objects if o is not ai}, {NAME})
    lm_a = _detect(os.path.join(HERE, "ai_lm_glb.png"))
    P_a = _lift(lm_a, cam, [ai], range(468))
    ids = [i for i in ALIGN_LM if i in P_o and i in P_a]
    s, R, t = _umeyama(np.array([P_a[i] for i in ids]), np.array([P_o[i] for i in ids]))
    res = float(np.sqrt(np.mean([np.sum((s * R @ P_a[i] + t - P_o[i]) ** 2) for i in ids])))
    mhpose.SMILE_ON = True
    return s, R, t, {"scale": round(float(s), 4), "landmarks": len(ids), "rms_mm": round(res * 1000, 1)}
