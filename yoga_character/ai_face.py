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
    hide = {"AIHead"}
    cam = _ortho_render(os.path.join(HERE, "ai_lm_ours_body.png"), Vector((0, sh.y, sh.z + 0.05)), 0.80, hide)
    P_o = _lift(_detect_pose(os.path.join(HERE, "ai_lm_ours_body.png")), cam, [body], (11, 12))
    ai.hide_render = False
    vs = [ai.matrix_world @ v.co for v in list(ai.data.vertices)[::40]]
    lo = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs))); hi = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
    cam = _ortho_render(os.path.join(HERE, "ai_lm_glb_body.png"), (lo + hi) / 2, 1.05 * (hi.z - lo.z), {o.name for o in bpy.data.objects if o is not ai})
    ai.hide_render = True
    P_a = _lift(_detect_pose(os.path.join(HERE, "ai_lm_glb_body.png")), cam, [ai], (11, 12))
    if len(P_o) < 2 or len(P_a) < 2: raise RuntimeError("shoulders not found")
    s = np.linalg.norm(P_o[11] - P_o[12]) / np.linalg.norm(P_a[11] - P_a[12])
    t = (P_o[11] + P_o[12]) / 2 - s * (P_a[11] + P_a[12]) / 2
    ai.matrix_world = Matrix.Translation(Vector(t)) @ Matrix.Scale(s, 4) @ ai.matrix_world; bpy.context.view_layer.update()
    mhpose.SMILE_ON = True
    return {"scale": round(float(s), 4), "shoulder_width_mm": round(float(np.linalg.norm(P_o[11] - P_o[12])) * 1000)}

def align_neck(ai):
    """Face alignment (head size and height as the character's own head), then moved straight back so the GLB's throat
    lines up with our throat. With the face alignment alone its throat sat 3 cm in front of our neck; aligning on the
    shoulders instead made the head 8 % too big and the neck too short."""
    import mhlib, mhpose
    info = align(ai)
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]; me = body.data
    ez, ey = mhlib.eye_level(body)
    chin = min(v.co.z for v in me.vertices if abs(v.co.x) < 0.004 and ez - 0.16 < v.co.z < ez - 0.05 and v.co.y < ey + 0.02)
    to_local = rig.matrix_world.inverted() @ ai.matrix_world
    def throat(points, z):
        ys = [p.y for p in points if abs(p.x) < 0.008 and abs(p.z - z) < 0.004 and p.y < ey + 0.06]
        return min(ys) if ys else None
    pa = [to_local @ v.co for v in ai.data.vertices if abs(v.co.x) < 1.0]
    dy = []
    for dz in (0.025, 0.035, 0.045):
        a, o = throat(pa, chin - dz), throat([v.co for v in me.vertices], chin - dz)
        if a is not None and o is not None: dy.append(o - a)
    shift = sorted(dy)[len(dy) // 2] if dy else 0.0
    ai.matrix_world = rig.matrix_world @ Matrix.Translation((0, shift, 0)) @ rig.matrix_world.inverted() @ ai.matrix_world
    bpy.context.view_layer.update(); mhpose.SMILE_ON = True
    ai["throat_shift"] = shift; ai["chin_z"] = chin
    info["throat_shift_mm"] = round(shift * 1000, 1)
    return info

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
PONYTAIL_OFF = 0.115      # GLB hair further than this from the centre of its head, behind it, is its (rigid) ponytail: removed
HAIR_LUMA = 0.30          # GLB texture darker than this is hair: below the chin it is cut away (strands hanging to the shoulders)
HAIR_COLOR = dict(melanin=0.80, redness=0.55)   # our ponytail re-coloured to the GLB's darker brown
NECK_OVERLAP = 0.026      # our neck continues this far under the GLB's neck: the GLB's neck fades out over it
NECK_FADE = 0.020         # height over which the GLB's neck fades into ours (a hard cut showed as a ragged line)
BODY_TONE = (1.21, 1.27, 1.35)   # body skin multiplied to meet the GLB's paler, pinker skin (median skin albedo:
                                 # GLB sRGB 240/196/173, our body 216/174/150)
MIN_ISLAND = 400          # loose bits the ponytail cut leaves at the back (fewer vertices than this) are removed

def attach_head(ai, above_shoulders=0.022):
    """Cut the aligned GLB at the base of its neck (the cut rises toward the shoulders), put it in the rig's rest space,
    weight it to the head and neck bones, and hide our own head and neck. Call with the character in its rest pose."""
    import mhlib, mhpose
    body = bpy.data.objects["Body"]; rig = bpy.data.objects["Rig"]
    mhpose.SMILE_ON = False; mhpose.reset(); bpy.context.view_layer.update()
    ez, ey = mhlib.eye_level(body); me = body.data
    B0 = rig.data.bones; z_cut = (B0["upperarm01.L"].head_local.z + B0["upperarm01.R"].head_local.z) / 2 + above_shoulders   # at the collarbones
    def cutz(x): return z_cut + 0.9 * max(0.0, abs(x) - 0.032)       # collar line: higher toward the shoulders
    # 1) GLB into rig rest space, cut at the neck
    am = ai.data; am.transform(rig.matrix_world.inverted() @ ai.matrix_world); ai.matrix_world = Matrix.Identity(4)
    bm = bmesh.new(); bm.from_mesh(am)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z < cutz(v.co.x)], context="VERTS"); bm.to_mesh(am); bm.free()
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(me); skin = BVHTree.FromBMesh(bmb); bmb.free()
    head_c = (rig.data.bones["head"].head_local + rig.data.bones["head"].tail_local) / 2 + Vector((0, ai.get("throat_shift", 0.0), 0))
    chin = ai.get("chin_z", head_c.z - 0.08)
    # hair colour per vertex, from the GLB's texture (luminance), to tell hair from skin
    img = am.materials[0].node_tree.nodes  # the glTF importer's image node
    tex = next((n.image for n in img if n.type == "TEX_IMAGE" and n.image), None)
    luma = None
    if tex is not None:
        W, H = tex.size; px = np.empty(W * H * 4, np.float32); tex.pixels.foreach_get(px); px = px.reshape(H, W, 4)
        uv = np.empty(len(am.loops) * 2); am.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
        vi = np.empty(len(am.loops), np.int64); am.loops.foreach_get("vertex_index", vi)
        cols = px[np.clip((uv[:, 1] * H).astype(int), 0, H - 1), np.clip((uv[:, 0] * W).astype(int), 0, W - 1), :3]
        luma = np.ones(len(am.vertices)); lv = cols @ np.array([0.30, 0.59, 0.11]); luma[vi] = lv
    bm = bmesh.new(); bm.from_mesh(am); bm.verts.ensure_lookup_table()
    tail = [v for v in bm.verts if v.co.y > head_c.y - 0.01 and (v.co - head_c).length > PONYTAIL_OFF]
    if luma is not None:                      # hair below the chin: strands that hung down beside the neck
        tail += [v for v in bm.verts if v.co.z < chin - 0.005 and luma[v.index] < HAIR_LUMA     # in front of the ears only: the
                 and v.co.y < head_c.y and abs(v.co.x) > 0.035]                                    # nape is shaded dark skin, not hair
    bmesh.ops.delete(bm, geom=list(set(tail)), context="VERTS")
    for v in bm.verts:                        # the bottom 2.5 cm of the GLB's neck lies onto our neck: no step at the seam
        t = (v.co.z - cutz(v.co.x)) / 0.025
        if t < 1.0:
            hit = skin.find_nearest(v.co)
            if hit[0] is not None and hit[3] < 0.012:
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
    # weights: the head above the jaw, down the neck through neck03 / neck02 / neck01 (linear along the neck bones)
    B = rig.data.bones
    for g in list(ai.vertex_groups): ai.vertex_groups.remove(g)
    chain = [("neck01", B["neck01"].head_local.z), ("neck02", B["neck02"].head_local.z), ("neck03", B["neck03"].head_local.z),
             ("head", B["head"].head_local.z + 0.015)]
    groups = {n: ai.vertex_groups.new(name=n) for n, _ in chain}
    z = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", z); z = z.reshape(-1, 3)[:, 2]
    for k in range(len(chain)):
        n, zk = chain[k]
        if k == 0: w = np.clip((chain[1][1] - z) / (chain[1][1] - zk), 0, 1); w[z < zk] = 1
        elif k == len(chain) - 1: w = np.clip((z - chain[k - 1][1]) / (zk - chain[k - 1][1]), 0, 1)
        else:
            w = np.minimum(np.clip((z - chain[k - 1][1]) / (zk - chain[k - 1][1]), 0, 1), np.clip((chain[k + 1][1] - z) / (chain[k + 1][1] - zk), 0, 1))
        q = np.round(w * 20) / 20
        for level in np.unique(q):
            if level > 0: groups[n].add(np.nonzero(q == level)[0].tolist(), float(level), "REPLACE")
    md = ai.modifiers.get("Armature") or ai.modifiers.new("Armature", "ARMATURE"); md.object = rig
    # neck: fade the GLB out over the bottom band, so our neck shows through instead of a ragged cut
    fade = am.attributes.get("neckfade") or am.attributes.new("neckfade", "FLOAT", "POINT")
    zz = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", zz); zz = zz.reshape(-1, 3)[:, 2]
    xx = np.empty(len(am.vertices) * 3); am.vertices.foreach_get("co", xx); xx = xx.reshape(-1, 3)[:, 0]
    zc = z_cut + 0.9 * np.maximum(0.0, np.abs(xx) - 0.032)
    f = np.clip((zz - zc) / NECK_FADE, 0, 1); fade.data.foreach_set("value", (f * f * (3 - 2 * f)).tolist())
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
    hidden = [v.index for v in me.vertices if v.co.z > cutz(v.co.x) + NECK_OVERLAP]
    g = body.vertex_groups["covered"]; old = [v.index for v in me.vertices if any(e.group == g.index for e in v.groups)]
    hid = mhlib._mask_without_loose_edges(body, sorted(set(old) | set(hidden)))
    g.add(hid, 1.0, "REPLACE")
    for n in HEAD_PARTS:
        o = bpy.data.objects.get(n)
        if o is not None: o.hide_render = True
    mhpose.SMILE_ON = True; mhpose.reset(); mhpose.ground()
    return {"cut_z": round(z_cut, 3), "verts": len(am.vertices), "hidden_body_verts": len(hidden)}
