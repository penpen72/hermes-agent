"""Use the head of an AI-generated model (a textured GLB: one fused mesh, half a body, no skeleton) on the character.

Transferring only its face onto the MakeHuman head failed: its eyes and nostrils are painted on, and they do not
line up with our eyeballs and nose, so the bake gave double eyes and dark spots on the nose tip. Instead the whole
head is attached: it is aligned on facial landmarks, cut off at the neck, skinned to the head and neck bones, and
our own head (face, eyes, hair) is hidden. The GLB stays local (ai_ref/), like the reference images.

Steps (cmd_aihead.py runs them):  import_ai -> align -> attach_head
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

def import_ai():
    old = bpy.data.objects.get("AIHead")
    if old is not None: bpy.data.objects.remove(old, do_unlink=True)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=GLB)
    ob = next(o for o in bpy.data.objects if o not in before and o.type == "MESH")
    for o in [o for o in bpy.data.objects if o not in before and o is not ob]: bpy.data.objects.remove(o, do_unlink=True)
    ob.name = "AIHead"; ob.hide_render = True; ob.parent = None
    return ob

def _ortho_render(path, centre, scale, hide):
    sc = bpy.context.scene
    cam = bpy.data.objects.get("FitCam")
    if cam is None:
        cd = bpy.data.cameras.new("FitCam"); cd.type = "ORTHO"; cam = bpy.data.objects.new("FitCam", cd); sc.collection.objects.link(cam)
    cam.data.ortho_scale = scale; cam.location = Vector((centre.x, centre.y - 3.0, centre.z)); cam.rotation_euler = (math.radians(90), 0, 0)
    saved = [(o, o.hide_render) for o in bpy.data.objects]
    for o in bpy.data.objects:
        if o.type in ("MESH", "CURVES") and o.name in hide: o.hide_render = True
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

def align(ai):
    """Similarity transform (scale, rotation, translation) that puts the GLB's face on the character's face."""
    import mhlib, mhpose
    mhpose.SMILE_ON = False; mhpose.reset(); mhpose.ground()
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]
    ez, ey = mhlib.eye_level(body); c_ours = Vector((0, ey, ez + rig.location.z - 0.035))
    hide = {"Bangs", "SideWisps", "ScalpHair", "Ponytail", "Flyaways", "AIHead"}
    cam = _ortho_render(os.path.join(HERE, "ai_lm_ours.png"), c_ours, 0.30, hide)
    lm_o = _detect(os.path.join(HERE, "ai_lm_ours.png"))
    P_o = _lift(lm_o, cam, [body], range(468))
    # the GLB on its own, framed on its head (top 30 % of its height)
    ai.hide_render = False
    vs = [ai.matrix_world @ v.co for v in list(ai.data.vertices)[::40]]
    zmax = max(v.z for v in vs); zmin = min(v.z for v in vs); H = zmax - zmin
    c_ai = Vector((sum(v.x for v in vs) / len(vs), min(v.y for v in vs), zmax - 0.205 * H))
    hide_ai = {o.name for o in bpy.data.objects if o is not ai}
    cam = _ortho_render(os.path.join(HERE, "ai_lm_glb.png"), c_ai, 0.30 * H, hide_ai)
    ai.hide_render = True
    lm_a = _detect(os.path.join(HERE, "ai_lm_glb.png"))
    P_a = _lift(lm_a, cam, [ai], range(468))
    ids = [i for i in ALIGN_LM if i in P_o and i in P_a]
    s, R, t = _umeyama(np.array([P_a[i] for i in ids]), np.array([P_o[i] for i in ids]))
    M = Matrix.Translation(Vector(t)) @ Matrix([list(r) + [0] for r in (s * R)] + [[0, 0, 0, 1]])
    ai.matrix_world = M @ ai.matrix_world; bpy.context.view_layer.update()
    res = {i: tuple(round(float(c), 1) for c in ((s * R @ P_a[i] + t) - P_o[i]) * 1000) for i in ids}   # GLB minus ours, mm (x, y, z)
    mhpose.SMILE_ON = True
    return {"scale": round(float(s), 4), "landmarks": len(ids), "residual_xyz_mm": res}


HEAD_PARTS = ("Eyes", "Eyelashes", "Lashes", "BrowHairs", "Teeth", "Tongue", "MouthInner", "Hair", "ScalpHair", "Bangs",
              "SideWisps", "Flyaways", "Bun", "BunStrands")      # our ponytail and its tie stay: they hang with the pose
PONYTAIL_OFF = 0.032      # GLB hair further than this from the scalp, behind the ears, is its (rigid) ponytail: removed
HAIR_COLOR = dict(melanin=0.80, redness=0.55)   # our ponytail re-coloured to the GLB's darker brown
NECK_OVERLAP = 0.028      # our neck continues this far under the GLB's neck: the GLB's neck fades out over it
NECK_FADE = 0.022         # height over which the GLB's neck fades into ours (a hard cut showed as a ragged line)
BODY_TONE = (1.21, 1.27, 1.35)   # body skin multiplied to meet the GLB's paler, pinker skin (median skin albedo:
                                 # GLB sRGB 240/196/173, our body 216/174/150)
MIN_ISLAND = 400          # loose bits the ponytail cut leaves at the back (fewer vertices than this) are removed

def attach_head(ai, below_chin=0.045):
    """Cut the aligned GLB a little below the chin, put it in the rig's rest space, weight it to the head (and, at the
    cut, to the top of the neck), and hide our own head. Call with the character in its rest pose (align() leaves it so)."""
    import mhlib, mhpose
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    ez, ey = mhlib.eye_level(body); me = body.data
    chin = min(v.co.z for v in me.vertices if abs(v.co.x) < 0.004 and ez - 0.16 < v.co.z < ez - 0.05 and v.co.y < ey + 0.02)
    z_cut = chin - below_chin
    # 1) GLB into rig rest space, cut at the neck
    am = ai.data; am.transform(rig.matrix_world.inverted() @ ai.matrix_world); ai.matrix_world = Matrix.Identity(4)
    bm = bmesh.new(); bm.from_mesh(am)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < z_cut], context="VERTS"); bm.to_mesh(am); bm.free()
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(me); skin = BVHTree.FromBMesh(bmb); bmb.free()
    head_c = (rig.data.bones["head"].head_local + rig.data.bones["head"].tail_local) / 2
    bm = bmesh.new(); bm.from_mesh(am)
    tail = [v for v in bm.verts if v.co.y > head_c.y + 0.01 and (skin.find_nearest(v.co)[3] or 1.0) > PONYTAIL_OFF]
    bmesh.ops.delete(bm, geom=tail, context="VERTS")
    for v in bm.verts:                        # the bottom 2.5 cm of the GLB's neck lies onto our neck: no step at the seam
        t = (v.co.z - z_cut) / 0.025
        if t < 1.0:
            hit = skin.find_nearest(v.co)
            if hit[0] is not None and hit[3] < 0.02:
                w = (1 - max(0.0, t)) ** 2; v.co = v.co.lerp(hit[0] + hit[1] * 0.0004, w)
    seen = set(); drop = []                   # loose bits the ponytail cut left behind
    for v in bm.verts:
        if v in seen: continue
        isl = [v]; seen.add(v); k = 0
        while k < len(isl):
            for e in isl[k].link_edges:
                o = e.other_vert(isl[k])
                if o not in seen: seen.add(o); isl.append(o)
            k += 1
        if len(isl) < MIN_ISLAND:             # only behind and below the head's centre: the bangs and side strands are
            cy = sum(u.co.y for u in isl) / len(isl); cz = sum(u.co.z for u in isl) / len(isl)   # small islands too
            if cy > head_c.y + 0.02 and cz < head_c.z + 0.02: drop += isl
    bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bm.to_mesh(am); bm.free()
    am_tree_bm = bmesh.new(); am_tree_bm.from_mesh(am); ai_tree = BVHTree.FromBMesh(am_tree_bm); am_tree_bm.free()
    if "pony_tie" in rig.keys():              # our ponytail starts on the GLB's hair surface, in the same direction
        d = Vector(rig["pony_dir"]).normalized(); old = Vector(rig["pony_tie"])
        hit = ai_tree.ray_cast(head_c + d * 0.3, -d)
        if hit[0] is not None:
            new = hit[0] + d * 0.006; rig["pony_tie"] = tuple(new)
            tie = bpy.data.objects.get("HairTie")
            if tie is not None:
                for tv in tie.data.vertices: tv.co += new - old
            m = bpy.data.materials.get("PonyHair")
            if m is not None:
                h = next(n for n in m.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
                h.inputs["Melanin"].default_value = HAIR_COLOR["melanin"]; h.inputs["Melanin Redness"].default_value = HAIR_COLOR["redness"]
    ai.parent = rig; ai.matrix_parent_inverse = Matrix.Identity(4); ai.matrix_world = rig.matrix_world.copy()
    # 2) weights: head above the jaw line, blending into the top of the neck at the cut
    B = rig.data.bones; z_head = B["head"].head_local.z
    for g in list(ai.vertex_groups): ai.vertex_groups.remove(g)
    gh = ai.vertex_groups.new(name="head"); gn = ai.vertex_groups.new(name="neck03")
    z = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", z); z = z.reshape(-1, 3)[:, 2]
    t = np.clip((z - z_cut) / max(1e-4, (z_head + 0.01) - z_cut), 0, 1); w = t * t * (3 - 2 * t)
    q = np.round(w * 20) / 20
    for level in np.unique(q):
        ids = np.nonzero(q == level)[0].tolist()
        if level > 0: gh.add(ids, float(level), "REPLACE")
        if level < 1: gn.add(ids, float(1 - level), "REPLACE")
    md = ai.modifiers.get("Armature") or ai.modifiers.new("Armature", "ARMATURE"); md.object = rig
    # neck: fade the GLB out over the bottom band, so our neck shows through instead of a ragged cut
    fade = am.attributes.get("neckfade") or am.attributes.new("neckfade", "FLOAT", "POINT")
    zz = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", zz); zz = zz.reshape(-1, 3)[:, 2]
    f = np.clip((zz - z_cut) / NECK_FADE, 0, 1); fade.data.foreach_set("value", (f * f * (3 - 2 * f)).tolist())
    mat = am.materials[0]; nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    at = nt.nodes.get("NeckFade") or nt.nodes.new("ShaderNodeAttribute"); at.name = "NeckFade"; at.attribute_name = "neckfade"
    nt.links.new(at.outputs["Fac"], bs.inputs["Alpha"]); mat.blend_method = "HASHED"
    bs.inputs["Roughness"].default_value = 0.55
    sk = bpy.data.materials["Skin"]; snt = sk.node_tree; sb = next(n for n in snt.nodes if n.type == "BSDF_PRINCIPLED")
    if snt.nodes.get("AIHeadTone") is None and sb.inputs["Base Color"].links:     # our body's skin toward the GLB's tone
        src = sb.inputs["Base Color"].links[0].from_socket
        tn = snt.nodes.new("ShaderNodeMix"); tn.name = "AIHeadTone"; tn.data_type = "RGBA"; tn.blend_type = "MULTIPLY"
        tn.inputs[0].default_value = 1.0; tn.inputs[7].default_value = (*BODY_TONE, 1)
        snt.links.new(src, tn.inputs[6]); snt.links.new(tn.outputs[2], sb.inputs["Base Color"])
    ai.hide_render = False; ai.hide_viewport = True; ai.name = "AIHead"     # evaluated for rendering only: posing stays fast
    for poly in am.polygons: poly.use_smooth = True
    # 3) hide our head: the body above the overlap (no loose edges for the subdivision, see mhlib) and the head parts
    hidden = [v.index for v in me.vertices if v.co.z > z_cut + NECK_OVERLAP]
    g = body.vertex_groups["covered"]; old = [v.index for v in me.vertices if any(e.group == g.index for e in v.groups)]
    hid = mhlib._mask_without_loose_edges(body, sorted(set(old) | set(hidden)))
    g.add(hid, 1.0, "REPLACE")
    for n in HEAD_PARTS:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    return {"cut_z": round(z_cut, 3), "verts": len(am.vertices), "hidden_body_verts": len(hidden)}
