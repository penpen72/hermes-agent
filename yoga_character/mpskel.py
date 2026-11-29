"""MediaPipe Pose (33 landmarks) skeleton for the character.

- build(): attaches 33 landmark empties to the rig bones (they follow any pose)
- landmarks(): current world positions of the 33 points
- to_mp_world(): convert to MediaPipe "pose_world_landmarks" axes (metres, origin = hip centre,
  x = image right, y = down, z = away from camera) for a camera in front of the character (looking +Y)
- joint_angles(): the view-independent angle set used to judge a pose
- export_pose(): one pose -> dict (landmarks 3D, 2D in the front camera, angles)
- retarget(): drive the character from 33 MediaPipe world landmarks (design poses from a photo/video)
"""
import bpy, bmesh, math, json
from mathutils import Vector, Matrix, Quaternion

MP_NAMES = ["nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
            "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow",
            "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index",
            "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
            "left_heel", "right_heel", "left_foot_index", "right_foot_index"]
# MediaPipe draws these connections
MP_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20),
            (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31), (24, 26),
            (26, 28), (28, 30), (30, 32), (28, 32), (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]

def _rig(): return bpy.data.objects["Rig"]

def _bone_head(name):
    r = _rig(); return r.matrix_world @ r.pose.bones[name].head

def _surface_points():
    body = bpy.data.objects["Body"]
    return body, [body.matrix_world @ v.co for v in body.data.vertices]

def _rest_targets():
    """World positions of the 33 landmarks in the current (rest) pose, plus the bone each one rides on."""
    import mhlib
    r = _rig(); body, V = _surface_points()
    eyes = bpy.data.objects["Eyes"]; EV = [eyes.matrix_world @ v.co for v in eyes.data.vertices]
    out = {}
    def side(s): return 1 if s == "left" else -1          # subject's left = +X (character faces -Y)
    # eyes: centres of the two eyeballs, inner/outer corners 12 mm either side on the eye surface
    for s in ("left", "right"):
        sg = side(s); pts = [p for p in EV if p.x * sg > 0]
        c = sum(pts, Vector()) / len(pts); front = min(p.y for p in pts)
        e = Vector((c.x, front, c.z))
        out[s + "_eye"] = (e, "head")
        out[s + "_eye_inner"] = (e + Vector((-sg * 0.012, 0.002, 0)), "head")
        out[s + "_eye_outer"] = (e + Vector((sg * 0.012, 0.004, 0)), "head")
    ez = out["left_eye"][0].z; ey = out["left_eye"][0].y
    near = [p for p in V if abs(p.x) < 0.004 and ez - 0.06 < p.z < ez]
    out["nose"] = (min(near, key=lambda p: p.y), "head")
    for s in ("left", "right"):
        sg = side(s)
        ear = [p for p in V if ez - 0.035 < p.z < ez + 0.01 and ey + 0.04 < p.y < ey + 0.12]
        out[s + "_ear"] = (max(ear, key=lambda p: p.x * sg), "head")
    # mouth corners: on the skin where the (photo) smile corners are
    nz = out["nose"][0].z
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new(); bm.from_mesh(body.data); bm.transform(body.matrix_world); tree = BVHTree.FromBMesh(bm); bm.free()
    mz = nz - (ez - nz) * 0.62
    for s in ("left", "right"):
        h = tree.ray_cast(Vector((side(s) * 0.025, -1.0, mz)), Vector((0, 1, 0)))
        out["mouth_" + s] = (h[0], "head")
    # body joints at the bone heads (MediaPipe puts them at joint centres)
    J = {"shoulder": "upperarm01", "elbow": "lowerarm01", "wrist": "wrist", "hip": "upperleg01", "knee": "lowerleg01",
         "ankle": "foot", "pinky": "finger5-1", "index": "finger2-1", "thumb": "finger1-2"}
    PARENT = {"shoulder": "upperarm01", "elbow": "lowerarm01", "wrist": "wrist", "hip": "upperleg01", "knee": "lowerleg01",
              "ankle": "foot", "pinky": "finger5-1", "index": "finger2-1", "thumb": "finger1-2"}
    for s in ("left", "right"):
        k = ".L" if s == "left" else ".R"
        for j, b in J.items(): out[s + "_" + j] = (_bone_head(b + k), PARENT[j] + k)
        # heel: back-bottom of the foot; foot index: tip of the toes
        a = out[s + "_ankle"][0]
        foot = [p for p in V if (p - a).length < 0.25 and p.z < a.z - 0.02 and abs(p.x - a.x) < 0.06]
        heel = max((p for p in foot if p.z < a.z - 0.035), key=lambda p: p.y - 0.5 * p.z)
        tip = min(foot, key=lambda p: p.y)
        out[s + "_heel"] = (heel, "foot" + k); out[s + "_foot_index"] = (tip, "foot" + k)
    return out

def build():
    """Create MP_xx empties parented to bones. Call in the rest pose."""
    r = _rig()
    for o in list(bpy.data.objects):
        if o.name.startswith("MP_"): bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.view_layer.update()
    T = _rest_targets()
    for i, n in enumerate(MP_NAMES):
        p, bone = T[n]
        e = bpy.data.objects.new("MP_%02d_%s" % (i, n), None); bpy.context.scene.collection.objects.link(e)
        e.empty_display_size = 0.015; e.empty_display_type = "SPHERE"
        e.parent = r; e.parent_type = "BONE"; e.parent_bone = bone
        bpy.context.view_layer.update()
        e.matrix_world = Matrix.Translation(p)
    bpy.context.view_layer.update()
    return len(MP_NAMES)

def landmarks():
    bpy.context.view_layer.update()
    return [bpy.data.objects["MP_%02d_%s" % (i, n)].matrix_world.translation.copy() for i, n in enumerate(MP_NAMES)]

def to_mp_world(L):
    """Blender world -> MediaPipe world landmarks (origin hip centre; x image-right, y down, z away from camera)."""
    c = (L[23] + L[24]) / 2
    return [((p.x - c.x), -(p.z - c.z), (p.y - c.y)) for p in L]

def from_mp_world(M):
    return [Vector((x, z, -y)) for x, y, z in M]

def _ang(a, b, c):
    u = a - b; v = c - b
    if u.length < 1e-6 or v.length < 1e-6: return 0.0
    return math.degrees(u.angle(v))

def joint_angles(L):
    """View-independent angles (degrees). L: 33 points in any right-handed metric frame with 'up' = +Z
    (use from_mp_world() for MediaPipe world landmarks, whose up is -Y)."""
    V = lambda i: L[i]
    A = {}
    for s, (sh, el, wr, hp, kn, an, fi) in {"left": (11, 13, 15, 23, 25, 27, 31), "right": (12, 14, 16, 24, 26, 28, 32)}.items():
        A[s + "_elbow"] = _ang(V(sh), V(el), V(wr))          # 180 = straight arm
        A[s + "_shoulder"] = _ang(V(hp), V(sh), V(el))       # 0 = arm down by the side, 180 = overhead
        A[s + "_hip"] = _ang(V(sh), V(hp), V(kn))            # 180 = standing straight, 90 = thigh forward/sideways
        A[s + "_knee"] = _ang(V(hp), V(kn), V(an))           # 180 = straight leg
        A[s + "_ankle"] = _ang(V(kn), V(an), V(fi))          # ~110-120 standing
    A["legs_spread"] = math.degrees((V(25) - V(23)).angle(V(26) - V(24)))
    A["arms_spread"] = math.degrees((V(13) - V(11)).angle(V(14) - V(12)))
    mh = (V(23) + V(24)) / 2; ms = (V(11) + V(12)) / 2
    torso = ms - mh
    A["torso_incline"] = math.degrees(torso.angle(Vector((0, 0, 1))))      # 0 = upright, 90 = horizontal, 180 = inverted
    ears = (V(7) + V(8)) / 2
    A["neck"] = _ang(mh, ms, ears)                                         # 180 = head in line with the spine
    return {k: round(v, 1) for k, v in A.items()}

def project_2d(L, cam=None, res=None):
    """Normalised image coordinates (x right, y down, 0..1) in the given camera, like MediaPipe pose_landmarks."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; cam = cam or sc.camera
    out = []
    for p in L:
        c = world_to_camera_view(sc, cam, p); out.append((round(c.x, 4), round(1 - c.y, 4), round(c.z, 4)))
    return out

def export_pose(name, cam=None):
    L = landmarks()
    return {"name": name, "format": "mediapipe_pose_33",
            "angles_deg": joint_angles(L),
            "world_landmarks": [[round(v, 4) for v in p] for p in to_mp_world(L)],
            "image_landmarks_front": project_2d(L, cam),
            "angles_2d_front_deg": joint_angles_2d(project_2d(L, cam), bpy.context.scene.render.resolution_x, bpy.context.scene.render.resolution_y)}

# ------------------------------------------------------------------ retarget: MediaPipe world landmarks -> character
def retarget(M, ground=True, depth_scale=1.0, snap_straight=None, head_trust=1.0, feet_flat=False):
    """Pose the character from 33 MediaPipe world landmarks (list of (x, y, z)).
    For landmarks detected from a single photo: depth_scale<1 damps MediaPipe's unreliable depth,
    snap_straight=160 treats joints straighter than that as straight, head_trust<1 lets the head follow the spine."""
    import mhpose
    P = from_mp_world([(x, y, z * depth_scale) for x, y, z in M])
    mhpose.reset()
    r = _rig()
    # 1) pelvis orientation from the hip line and the torso direction
    rest = landmarks()
    # rest relation between the landmark vectors and the hand/foot bone axes (they are not parallel)
    def bone_dir(b):
        pb = r.pose.bones[b]; return (r.matrix_world @ pb.tail - r.matrix_world @ pb.head).normalized()
    rest_ext = {}
    for s_, (wr, ix, pk, he, fi) in {"L": (15, 19, 17, 29, 31), "R": (16, 20, 18, 30, 32)}.items():
        rest_ext["wrist." + s_] = (((rest[ix] + rest[pk]) / 2 - rest[wr]).normalized(), bone_dir("wrist." + s_), (wr, ix, pk))
        rest_ext["foot." + s_] = ((rest[fi] - rest[he]).normalized(), bone_dir("foot." + s_), (he, fi))
    def frame(L):
        hip_line = (L[23] - L[24]).normalized(); up = ((L[11] + L[12]) / 2 - (L[23] + L[24]) / 2)
        up = (up - hip_line * up.dot(hip_line)).normalized(); fwd = up.cross(hip_line).normalized()
        return Matrix((hip_line, fwd, up)).transposed()
    R = frame(P) @ frame(rest).inverted()
    pb = r.pose.bones["root"]; h = pb.head.copy()
    q = R.to_quaternion()
    # only the pelvis turns with the hips; the spine is aimed separately below
    pb.matrix = Matrix.Translation(h) @ q.to_matrix().to_4x4() @ Matrix.Translation(-h) @ pb.matrix
    bpy.context.view_layer.update()
    # 2) spine and neck toward the shoulder centre / head
    mh = (P[23] + P[24]) / 2; ms = (P[11] + P[12]) / 2; ears = (P[7] + P[8]) / 2
    torso = (ms - mh).normalized(); neck = (ears - ms).normalized()
    nose_dir = (P[0] - ears).normalized()
    neck = (neck * head_trust + torso * (1 - head_trust)).normalized()
    nose_dir = (nose_dir * head_trust + (torso.cross(P[23] - P[24]).normalized() * -1) * (1 - head_trust)).normalized()
    head_up = (neck * 0.6 + torso * 0.4).normalized()
    mhpose.set_dirs({"spine05": torso, "spine04": torso, "spine03": torso, "spine02": torso, "spine01": torso,
                     "neck01": neck, "neck02": neck, "neck03": neck, "head": head_up})
    # shoulder line twist (upper body rotation relative to the pelvis)
    sl_now = (landmarks()[11] - landmarks()[12]); sl_now = (sl_now - torso * sl_now.dot(torso)).normalized()
    sl_tgt = (P[11] - P[12]); sl_tgt = (sl_tgt - torso * sl_tgt.dot(torso)).normalized()
    ang = math.degrees(sl_now.angle(sl_tgt)) * (1 if sl_now.cross(sl_tgt).dot(torso) > 0 else -1)
    if abs(ang) > 1: mhpose.twist("spine02", torso, ang)
    # head yaw: nose direction around the neck axis
    Lm = landmarks(); f_now = (Lm[0] - (Lm[7] + Lm[8]) / 2); f_now = (f_now - neck * f_now.dot(neck)).normalized()
    f_tgt = (nose_dir - neck * nose_dir.dot(neck)).normalized()
    ang = math.degrees(f_now.angle(f_tgt)) * (1 if f_now.cross(f_tgt).dot(neck) > 0 else -1)
    if abs(ang) > 1: mhpose.twist("head", neck, ang)
    # 3) limbs by IK, keeping the character's own bone lengths: aim at the photo's directions
    Lm = landmarks()
    for s, (sh, el, wr, hp, kn, an) in {"L": (11, 13, 15, 23, 25, 27), "R": (12, 14, 16, 24, 26, 28)}.items():
        for (a, b, c, limb) in ((sh, el, wr, "arm." + s), (hp, kn, an, "leg." + s)):
            base = Lm[a]
            l1 = (Lm[b] - Lm[a]).length; l2 = (Lm[c] - Lm[b]).length
            d1 = (P[b] - P[a]).normalized(); d2 = (P[c] - P[b]).normalized()
            if snap_straight is not None and 180 - math.degrees(d1.angle(d2)) > snap_straight:
                d1 = d2 = ((P[c] - P[a]).normalized())
            mid = base + d1 * l1; end = mid + d2 * l2
            bend = mid - (base + end) / 2
            pole = mid + bend.normalized() * 0.3 if bend.length > 0.01 else mid + Vector((0, -0.3, 0))
            mhpose.ik(limb, end, pole, want_mid=mid)
    # 4) hands and feet
    for s, (wr, ix, pk, an, he, fi) in {"L": (15, 19, 17, 27, 29, 31), "R": (16, 20, 18, 28, 30, 32)}.items():
        Lm = landmarks()
        lm_rest, bone_rest, _ = rest_ext["wrist." + s]
        hand = ((P[ix] + P[pk]) / 2 - P[wr]).normalized()
        mhpose.aim("wrist." + s, Lm[wr] + (lm_rest.rotation_difference(hand) @ bone_rest) * 0.2)
        lm_rest, bone_rest, _ = rest_ext["foot." + s]
        foot = (P[fi] - P[he]).normalized()
        floor = min(q.z for q in P)
        if feet_flat and P[he].z - floor < 0.08 and P[fi].z - floor < 0.08:       # planted foot: keep the sole flat
            flat = Vector((foot.x, foot.y, 0.0))
            if flat.length > 1e-3: foot = (flat.normalized() * math.cos(math.radians(8)) + Vector((0, 0, -math.sin(math.radians(8))))).normalized()
        mhpose.aim("foot." + s, Lm[an] + (lm_rest.rotation_difference(foot) @ bone_rest) * 0.2)
    if ground: mhpose.ground()
    return joint_angles(landmarks())

def angle_error(a, b, keys=None):
    keys = keys or [k for k in a if k in b]
    errs = {k: abs(a[k] - b[k]) for k in keys}
    return round(sum(errs.values()) / len(errs), 1), max(errs.items(), key=lambda kv: kv[1])


def joint_angles_2d(img_pts, W=1.0, H=1.0):
    """Same angle set measured in the image plane (x right, y down), for 2D-only comparison."""
    P = [Vector((x * W, -y * H, 0.0)) for x, y, *_ in img_pts]
    A = joint_angles([Vector((p.x, 0.0, p.y)) for p in P])       # put image 'up' on +Z so torso_incline works
    return A
