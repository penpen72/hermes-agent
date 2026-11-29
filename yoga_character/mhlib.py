"""Build a realistic rigged human from MakeHuman (CC0) data shipped with MPFB2."""
import bpy, bmesh, gzip, json, math, os
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dl/mpfb2/src/mpfb/data")
ASSETS = os.path.join(HERE, "dl/mhsys/a")
_cache = {}
LIKENESS = True

def mh2bl(v): return Vector((v[0] * 0.1, -v[2] * 0.1, v[1] * 0.1))

# ------------------------------------------------------------------ base mesh
def load_base():
    if "base" in _cache: return _cache["base"]
    V, VT, F, groups = [], [], [], {}
    g = None
    with open(os.path.join(DATA, "3dobjs/base.obj")) as fh:
        for line in fh:
            if line.startswith("v "): V.append(tuple(map(float, line.split()[1:4])))
            elif line.startswith("vt "): VT.append(tuple(map(float, line.split()[1:3])))
            elif line.startswith("g "): g = line.split()[1]; groups.setdefault(g, [])
            elif line.startswith("f "):
                vs, ts = [], []
                for tok in line.split()[1:]:
                    p = tok.split("/"); vs.append(int(p[0]) - 1); ts.append(int(p[1]) - 1 if len(p) > 1 and p[1] else None)
                groups[g].append((vs, ts))
    _cache["base"] = (V, VT, groups)
    return _cache["base"]

def read_target(rel):
    out = []
    with gzip.open(os.path.join(DATA, "targets", rel), "rt") as fh:
        for line in fh:
            if line[:1].isdigit():
                p = line.split(); out.append((int(p[0]), float(p[1]), float(p[2]), float(p[3])))
    return out

def morph(targets):
    V, _, _ = load_base()
    P = [list(v) for v in V]
    for rel, w in targets:
        if not w: continue
        for i, dx, dy, dz in read_target(rel):
            P[i][0] += dx * w; P[i][1] += dy * w; P[i][2] += dz * w
    return P

DEFAULT_TARGETS = [
    ("macrodetails/universal-female-young-averagemuscle-averageweight.target.gz", 0.85),
    ("macrodetails/universal-female-young-averagemuscle-minweight.target.gz", 0.15),
    ("macrodetails/asian-female-young.target.gz", 1.0),
    ("macrodetails/proportions/female-young-averagemuscle-averageweight-idealproportions.target.gz", 0.8),
    ("breast/female-young-averagemuscle-averageweight-maxcup-averagefirmness.target.gz", 0.22),
    ("breast/breast-point-decr.target.gz", 0.8),
    ("breast/nipple-point-decr.target.gz", 1.0),
    # neck: shorter and a little fuller, like the reference
    ("neck/measure-neck-height-decr.target.gz", 0.45),
    ("neck/measure-neck-circ-incr.target.gz", 0.15),
    # legs: continuous thigh-knee-calf line (no "extra joint" at the knee), less knock-kneed
    ("legs/measure-knee-circ-incr.target.gz", 0.7),
    ("legs/measure-thigh-circ-incr.target.gz", 0.55),
    ("legs/measure-calf-circ-decr.target.gz", 0.15),
    ("legs/l-leg-valgus-decr.target.gz", 0.35),
    ("legs/r-leg-valgus-decr.target.gz", 0.35),
]

# ------------------------------------------------------------------ materials
def img(path):
    n = os.path.basename(path)
    return bpy.data.images.get(n) or bpy.data.images.load(path)

def principled(m):
    return next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")

def tex_material(name, path, alpha=False, rough=0.5, sss=0.0, tint=None):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; b = principled(m)
    t = nt.nodes.new("ShaderNodeTexImage"); t.image = img(path)
    col = t.outputs["Color"]
    if tint:
        mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0; nt.links.new(col, mix.inputs[6]); mix.inputs[7].default_value = (*tint, 1)
        col = mix.outputs[2]
    nt.links.new(col, b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 0.012
    if alpha:
        nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"]); m.blend_method = "HASHED"
    return m

# ------------------------------------------------------------------ mesh creation
def make_mesh(name, P, faces_groups, VT, keep_all_verts=True):
    verts = [mh2bl(p) for p in P]
    faces, uvs = [], []
    for vs, ts in faces_groups:
        faces.append(vs); uvs.append(ts)
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update()
    uv = me.uv_layers.new(name="UVMap")
    li = 0
    for poly, ts in zip(me.polygons, uvs):
        for k, loop in enumerate(poly.loop_indices):
            t = ts[k]
            uv.data[loop].uv = VT[t] if t is not None else (0, 0)
    for p in me.polygons: p.use_smooth = True
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def group_center(P, groups, name):
    idx = {i for vs, _ in groups[name] for i in vs}
    c = Vector((0, 0, 0))
    for i in idx: c += Vector(P[i])
    return mh2bl(c / len(idx))

def build_rig(P, groups, name="Rig"):
    R = json.load(open(os.path.join(DATA, "rigs/standard/rig.default.json")))
    def pos(spec):
        s = spec["strategy"]
        if s == "CUBE": return group_center(P, groups, spec["cube_name"])
        if s == "VERTEX": return mh2bl(P[spec["vertex_index"]])
        if s == "MEAN":
            c = Vector((0, 0, 0))
            for i in spec["vertex_indices"]: c += Vector(P[i])
            return mh2bl(c / len(spec["vertex_indices"]))
        raise ValueError(s)
    ad = bpy.data.armatures.new(name); rig = bpy.data.objects.new(name, ad)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    for o in bpy.context.selected_objects: o.select_set(False)
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for bn, b in R.items():
        eb = ad.edit_bones.new(bn); eb.head = pos(b["head"]); eb.tail = pos(b["tail"]); eb.roll = b["roll"]
    for bn, b in R.items():
        if b.get("parent"):
            eb = ad.edit_bones[bn]; eb.parent = ad.edit_bones[b["parent"]]; eb.use_connect = b.get("use_connect", False)
    bpy.ops.object.mode_set(mode="OBJECT")
    ad.display_type = "STICK"
    return rig

def base_weights():
    if "w" not in _cache:
        W = json.load(open(os.path.join(DATA, "rigs/standard/weights.default.json")))["weights"]
        _cache["w"] = W
    return _cache["w"]

def skin_to_rig(obj, rig, vweights):
    """vweights: {bone: [(vi, w)]} in obj vertex indices."""
    for bn, lst in vweights.items():
        g = obj.vertex_groups.get(bn) or obj.vertex_groups.new(name=bn)
        for vi, w in lst: g.add([vi], w, "REPLACE")
    obj.parent = rig
    md = obj.modifiers.new("Armature", "ARMATURE"); md.object = rig
    md.use_deform_preserve_volume = True
    return md

# ------------------------------------------------------------------ proxies (.mhclo)
def read_mhclo(path):
    info = {"verts": [], "scale": {}, "delete": [], "obj": None, "material": None}
    mode = None
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"): continue
            p = s.split()
            if p[0] in ("x_scale", "y_scale", "z_scale"): info["scale"][p[0][0]] = (int(p[1]), int(p[2]), float(p[3])); continue
            if p[0] == "obj_file": info["obj"] = p[1]; continue
            if p[0] == "material": info["material"] = p[1]; continue
            if p[0] == "verts": mode = "verts"; continue
            if p[0] == "delete_verts": mode = "delete"; continue
            if mode == "verts" and p[0][0].isdigit():
                if len(p) >= 9: info["verts"].append((tuple(map(int, p[:3])), tuple(map(float, p[3:6])), tuple(map(float, p[6:9]))))
                elif len(p) == 1: info["verts"].append(((int(p[0]),), (1.0,), (0.0, 0.0, 0.0)))
                continue
            if mode == "delete":
                toks = s.replace("-", " - ").split(); k = 0
                while k < len(toks):
                    if k + 2 < len(toks) and toks[k + 1] == "-":
                        info["delete"] += list(range(int(toks[k]), int(toks[k + 2]) + 1)); k += 3
                    else:
                        if toks[k].isdigit(): info["delete"].append(int(toks[k]))
                        k += 1
                continue
            if mode == "verts": mode = None
    return info

def read_obj(path):
    V, VT, F = [], [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "): V.append(line)
            elif line.startswith("vt "): VT.append(tuple(map(float, line.split()[1:3])))
            elif line.startswith("f "):
                vs, ts = [], []
                for tok in line.split()[1:]:
                    q = tok.split("/"); vs.append(int(q[0]) - 1); ts.append(int(q[1]) - 1 if len(q) > 1 and q[1] else None)
                F.append((vs, ts))
    return len(V), VT, F

def fit_proxy(name, folder, P, rig, material, face_filter=None):
    d = os.path.join(ASSETS, folder); base = os.path.basename(folder)
    info = read_mhclo(os.path.join(d, base + ".mhclo"))
    sc = {}
    for ax, k in (("x", 0), ("y", 1), ("z", 2)):
        if ax in info["scale"]:
            a, b, ref = info["scale"][ax]; sc[k] = abs(P[a][k] - P[b][k]) / ref
        else: sc[k] = 1.0
    PP = []
    for idx, w, off in info["verts"]:
        x = y = z = 0.0
        for i, wi in zip(idx, w): x += P[i][0] * wi; y += P[i][1] * wi; z += P[i][2] * wi
        PP.append((x + off[0] * sc[0], y + off[1] * sc[1], z + off[2] * sc[2]))
    nv, VT, F = read_obj(os.path.join(d, info["obj"]))
    if face_filter: F = [f for f in F if face_filter([mh2bl(PP[i]) for i in f[0]])]
    o = make_mesh(name, PP, F, VT)
    if material: o.data.materials.append(material)
    # weights: barycentric blend of the base vertex weights
    W = base_weights(); inv = {}
    for bn, lst in W.items():
        for vi, w in lst: inv.setdefault(vi, []).append((bn, w))
    vw = {}
    for pi, (idx, w, _) in enumerate(info["verts"]):
        acc = {}
        for i, wi in zip(idx, w):
            for bn, bw in inv.get(i, []): acc[bn] = acc.get(bn, 0) + bw * wi
        for bn, val in acc.items():
            if val > 1e-4: vw.setdefault(bn, []).append((pi, val))
    skin_to_rig(o, rig, vw)
    return o, info

# ------------------------------------------------------------------ assemble
def clear_scene():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.images, bpy.data.lights, bpy.data.cameras, bpy.data.curves):
        for d in list(coll):
            if d.users == 0 or coll is not bpy.data.images: coll.remove(d)

def build(targets=None):
    clear_scene()
    V, VT, groups = load_base()
    P = morph(targets or DEFAULT_TARGETS)
    if LIKENESS: warp_face(P, groups)
    if LIKENESS:
        import face_fit, importlib; importlib.reload(face_fit)
        eyes = [mh2bl(sum((Vector(P[i]) for vs, _ in groups[g] for i in vs), Vector()) / sum(len(vs) for vs, _ in groups[g]))
                for g in ("joint-l-eye", "joint-r-eye")]
        print("face-fit verts moved", face_fit.apply_layers(P, eyes))
    body = make_mesh("Body", P, groups["body"], VT)
    rig = build_rig(P, groups)
    skin_to_rig(body, rig, base_weights())
    # drop vertices that belong only to helpers/joints (keeps indices valid until here)
    bm = bmesh.new(); bm.from_mesh(body.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(body.data); bm.free()
    skin = tex_material("Skin", os.path.join(ASSETS, "skins/young_asian_female/young_lightskinned_female_diffuse3.png"), rough=0.45, sss=0.15)
    body.data.materials.append(skin)
    if LIKENESS: photo_uv_and_mask(body, rig, P, groups)
    sub = body.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    _cache["P"] = P
    return body, rig, P

# ------------------------------------------------------------------ full character
def _islands_keep(obj, keep):
    """Delete mesh islands for which keep(list_of_world_coords) is False."""
    bm = bmesh.new(); bm.from_mesh(obj.data); bm.verts.ensure_lookup_table()
    seen = set(); drop = []
    for v in bm.verts:
        if v.index in seen: continue
        stack = [v]; isl = []
        seen.add(v.index)
        while stack:
            a = stack.pop(); isl.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b.index not in seen: seen.add(b.index); stack.append(b)
        if not keep([x.co for x in isl]): drop += isl
    bmesh.ops.delete(bm, geom=drop, context="VERTS"); bm.to_mesh(obj.data); bm.free()

def hair_material():
    m = tex_material("Hair", os.path.join(ASSETS, "hair/ponytail01/ponytail01_diffuse.png"), alpha=True, rough=0.5,
                     tint=(0.50, 0.34, 0.24))
    b = principled(m); b.inputs["Specular IOR Level"].default_value = 0.25
    b.inputs["Coat Weight"].default_value = 0.0
    return m

def build_full(targets=None, height=0.35):
    tg = list(targets or DEFAULT_TARGETS)
    tg.append(("macrodetails/height/female-young-averagemuscle-averageweight-maxheight.target.gz", height))
    body, rig, P = build(tg)
    # eyes / lashes / brows
    eye = tex_material("Eyes", os.path.join(ASSETS, "eyes/materials/brown_eye.png"), alpha=True, rough=0.1, tint=(0.52, 0.44, 0.40))
    eb = principled(eye); eb.inputs["Coat Weight"].default_value = 0.8; eb.inputs["Coat Roughness"].default_value = 0.03
    fit_proxy("Eyes", "eyes/high-poly", P, rig, eye)
    lash = tex_material("Lashes", os.path.join(ASSETS, "eyelashes/eyelashes01/eyelashes01.png"), alpha=True, rough=0.6)
    fit_proxy("Eyelashes", "eyelashes/eyelashes01", P, rig, lash)
    lb = principled(lash); lal = lb.inputs["Alpha"].links[0].from_socket          # fuller, darker lashes
    lm_ = lash.node_tree.nodes.new("ShaderNodeMath"); lm_.operation = "MULTIPLY"; lm_.use_clamp = True; lm_.inputs[1].default_value = 1.6
    lash.node_tree.links.new(lal, lm_.inputs[0]); lash.node_tree.links.new(lm_.outputs[0], lb.inputs["Alpha"])
    lb.inputs["Base Color"].default_value = (0.01, 0.007, 0.006, 1)
    for l in list(lb.inputs["Base Color"].links): lash.node_tree.links.remove(l)
    teeth = tex_material("Teeth", os.path.join(ASSETS, "teeth/teeth_base/teeth.png"), rough=0.22, sss=0.2)
    tb = principled(teeth); tsrc = tb.inputs["Base Color"].links[0].from_socket
    tw = teeth.node_tree.nodes.new("ShaderNodeMix"); tw.data_type = "RGBA"; tw.inputs[0].default_value = 0.55
    tw.inputs[7].default_value = (0.86, 0.82, 0.74, 1)
    teeth.node_tree.links.new(tsrc, tw.inputs[6]); teeth.node_tree.links.new(tw.outputs[2], tb.inputs["Base Color"])
    fit_proxy("Teeth", "teeth/teeth_base", P, rig, teeth)
    tongue = tex_material("Tongue", os.path.join(ASSETS, "tongue/tongue01/tongue01_diffuse.png"), rough=0.35, sss=0.3)
    fit_proxy("Tongue", "tongue/tongue01", P, rig, tongue)
    brow = tex_material("Brows", os.path.join(ASSETS, "eyebrows/eyebrow010/eyebrow010.png"), alpha=True, rough=0.7, tint=(0.35, 0.22, 0.15))
    fit_proxy("Eyebrows", "eyebrows/eyebrow010", P, rig, brow)
    bb = principled(brow); bal = bb.inputs["Alpha"].links[0].from_socket
    am = brow.node_tree.nodes.new("ShaderNodeMath"); am.operation = "MULTIPLY"; am.inputs[1].default_value = 0.30
    brow.node_tree.links.new(bal, am.inputs[0]); brow.node_tree.links.new(am.outputs[0], bb.inputs["Alpha"])   # card = soft under-layer
    make_strand_brows(body, rig)
    # hair
    hmat = hair_material()
    hair, _ = fit_proxy("Hair", "hair/ponytail01", P, rig, hmat)
    make_bun_and_bangs(body, rig, hair, hmat)
    make_outfit(body, rig)
    hide_under_clothes(body, ["Leggings", "Bra", "BraBand"])
    add_corrective_smooth(["Body", "Leggings", "Bra", "BraBand", "StrapL", "StrapR"])
    realism_materials()
    for o in (hair,):
        s = o.modifiers.new("Sub", "SUBSURF"); s.levels = 0; s.render_levels = 1
    # feet on the ground
    zmin = min(v.co.z for v in body.data.vertices)
    rig.location.z = -zmin
    rig["base_z"] = -zmin
    return body, rig, P


# ------------------------------------------------------------------ outfit shells cut from the body
def _fabric(name, rgb, rough=0.6, sheen=0.3):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = principled(m)
    b.inputs["Base Color"].default_value = (*[(c / 255) ** 2.2 for c in rgb], 1)
    b.inputs["Roughness"].default_value = rough; b.inputs["Sheen Weight"].default_value = sheen
    return m

def _islands_bm_keep_largest(bm):
    seen = set(); isl_all = []
    for v in bm.verts:
        if v in seen: continue
        stack = [v]; isl = []; seen.add(v)
        while stack:
            a = stack.pop(); isl.append(a)
            for e in a.link_edges:
                b = e.other_vert(a)
                if b not in seen: seen.add(b); stack.append(b)
        isl_all.append(isl)
    if len(isl_all) > 1:
        big = max(len(i) for i in isl_all)
        drop = [v for i in isl_all if len(i) < big * 0.05 for v in i]
        bmesh.ops.delete(bm, geom=drop, context="VERTS")

def shell(body, name, mat, zlo, zhi, top_fn=None, xmax=0.26, push=0.003, thick=0.0025, exclude=(), smooth=0, free_spots=(), rim_keep=0.0):
    o = body.copy(); o.data = body.data.copy(); o.name = name
    bpy.context.scene.collection.objects.link(o)
    for md in list(o.modifiers):
        if md.type != "ARMATURE": o.modifiers.remove(md)
    o.data.materials.clear(); o.data.materials.append(mat)
    bm = bmesh.new(); bm.from_mesh(o.data)
    for z in (zlo, zhi):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1))
    dl = bm.verts.layers.deform.active
    ex_idx = {o.vertex_groups[g].index for g in exclude if g in o.vertex_groups}
    def armish(f):
        if not ex_idx or dl is None: return False
        tot = 0.0
        for v in f.verts:
            d = v[dl]; tot += sum(w for gi, w in d.items() if gi in ex_idx)
        return tot / len(f.verts) > 0.45
    def keep(f):
        c = f.calc_center_median()
        if top_fn and any(v.co.z > top_fn(v.co) + 0.002 for v in f.verts): return False
        return zlo < c.z < zhi and abs(c.x) < xmax and not armish(f)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep(f)], context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    _islands_bm_keep_largest(bm)
    if top_fn:
        from mathutils.bvhtree import BVHTree
        bmb = bmesh.new(); bmb.from_mesh(body.data); surf = BVHTree.FromBMesh(bmb); bmb.free()
        rim = [v for v in bm.verts if v.is_boundary and zlo + 0.01 < v.co.z < zhi - rim_keep]
        for _ in range(6):
            upd = {}
            for v in rim:
                nb_ = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
                if len(nb_) == 2:
                    upd[v] = v.co * 0.5 + (nb_[0].co + nb_[1].co) * 0.25
            for v, c in upd.items():
                hit = surf.find_nearest(c); v.co = hit[0] if hit[0] is not None else c
    bm.normal_update()
    for v in bm.verts: v.co += v.normal * push
    if smooth:
        # fabric stretched over the body: Laplacian smoothing that may only move outward
        n0 = {v: v.normal.copy() for v in bm.verts}
        for _ in range(smooth):
            new_co = {}
            for v in bm.verts:
                if v.is_boundary or not v.link_edges: continue
                avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
                d = avg - v.co
                out = d.dot(n0[v])
                if out > 0: new_co[v] = v.co + d * 0.6
                else: new_co[v] = v.co + (d - n0[v] * out) * 0.3      # slide tangentially only
            for v, c in new_co.items(): v.co = c
    for spot, rad in free_spots:            # unconstrained smoothing over flattened spots (nipples)
        loc = [v for v in bm.verts if (v.co - spot).length < rad and not v.is_boundary]
        from mathutils.bvhtree import BVHTree
        bmb = bmesh.new(); bmb.from_mesh(body.data); bsurf = BVHTree.FromBMesh(bmb); bmb.free()
        for _ in range(80):
            upd = {v: sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) for v in loc}
            for v, c in upd.items():
                w = 0.6 * max(0.0, 1 - (v.co - spot).length / rad) ** 0.7
                c = v.co * (1 - w) + c * w
                hit, nrm, _i, dist = bsurf.find_nearest(c)
                if hit is not None:
                    off = (c - hit).dot(nrm)
                    if off < 0.004: c = c + nrm * (0.004 - off)       # never closer than 4 mm to the skin
                v.co = c
    from mathutils.bvhtree import BVHTree
    bmt = bmesh.new(); bmt.from_mesh(body.data); tsurf = BVHTree.FromBMesh(bmt); bmt.free()
    for v in bm.verts:
        if v.is_boundary:
            hit = tsurf.find_nearest(v.co)
            if hit[0] is not None: v.co = hit[0] + hit[1] * max(push * 0.6, 0.0015)
    bm.to_mesh(o.data); bm.free()
    sol = o.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = thick; sol.offset = 1
    sub = o.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    return o

def landmarks(body, rig):
    B = rig.data.bones
    L = dict(bt=B["breast.L"].tail_local.z, nb=B["neck01"].head_local.z, nv=B["spine04"].tail_local.z,
             ft=B["foot.L"].head_local.z, ua=B["upperarm01.L"].head_local.z)
    sl = [v.co.y for v in body.data.vertices if abs(v.co.z - (L["bt"] - 0.1)) < 0.006 and abs(v.co.x) < 0.1]
    L["yc"] = (min(sl) + max(sl)) / 2
    return L

def make_outfit(body, rig):
    L = landmarks(body, rig); bt, nb, nv, ft, ua, yc = (L[k] for k in ("bt", "nb", "nv", "ft", "ua", "yc"))
    bra_m = _fabric("Bra", (176, 108, 120), 0.7, 0.35)
    leg_m = _fabric("Leggings", (62, 60, 68), 0.55, 0.3)
    ARM = ("upperarm01.L", "upperarm01.R", "upperarm02.L", "upperarm02.R")
    neck_y = rig.data.bones["neck01"].head_local.y
    SX = 0.078                                   # strap centre line, distance from the midline
    def bra_top(c):
        ax = abs(c.x); front = c.y < (yc if c.z < bt + 0.06 else neck_y)
        if front:
            if ax < SX: return (bt + 0.028) + ((nb - 0.075) - (bt + 0.028)) * (ax / SX) ** 1.8   # U scoop up to the strap
            return max(nb - 0.075 - (ax - SX) * 2.0, ua - 0.080)                                # armhole
        stem = bt + 0.075 + max(0.0, 0.05 - ax) * 1.5                                           # racerback stem rises at the centre
        if ax < SX: return stem
        return max(bt + 0.075 - (ax - SX) * 1.0, ua - 0.080)
    # smooth the nipples out of the body surface (always under the bra)
    bmn = bmesh.new(); bmn.from_mesh(body.data)
    for side in ("L", "R"):
        tip = rig.data.bones["breast." + side].tail_local
        loc = [v for v in bmn.verts if (v.co - tip).length < 0.04]
        for _ in range(80):
            upd = {v: sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) for v in loc}
            for v, c in upd.items():
                w = 0.8 * max(0.0, 1 - (v.co - tip).length / 0.04) ** 0.5
                v.co = v.co * (1 - w) + c * w
    bmn.to_mesh(body.data); bmn.free()
    tips = [(rig.data.bones["breast." + k].tail_local.copy(), 0.075) for k in "LR"]
    shell(body, "Bra", bra_m, bt - 0.105, nb - 0.05, bra_top, xmax=0.19, push=0.004, exclude=ARM, smooth=90, free_spots=tips)
    for sgn in (1, -1): strap(body, rig, bra_m, sgn, SX, bt, nb, yc, neck_y)
    shell(body, "BraBand", bra_m, bt - 0.108, bt - 0.078, None, xmax=0.19, push=0.0085, thick=0.003, exclude=ARM, smooth=3)
    crotch = (rig.data.bones["upperleg01.L"].head_local + rig.data.bones["upperleg01.R"].head_local) / 2 + Vector((0, 0, -0.07))
    shell(body, "Leggings", leg_m, ft + 0.033, nv + 0.03, None, xmax=0.26, push=0.003,
          free_spots=[(crotch, 0.085)], smooth=25)
    lg = bpy.data.objects["Leggings"]
    band = lg.data.attributes.new("waistband", "FLOAT", "POINT")
    for v in lg.data.vertices:                      # 1 above the waistband seam, 0 below (rest pose, follows deformation)
        band.data[v.index].value = min(max((v.co.z - (nv - 0.045)) / 0.004 + 0.5, 0.0), 1.0)

def shot(path, target, dist, ang=0.0, elev=0.0, res=(700, 700), lens=85, samples=64):
    """Render from an orbit angle (0 = front) around a world-space target point."""
    sc = bpy.context.scene; cam = sc.camera
    a, e = math.radians(ang), math.radians(elev)
    view = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    cam.location = Vector(target) + view * dist
    cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens; cam.data.sensor_fit = "AUTO"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.cycles.samples = samples; sc.render.filepath = path
    bpy.ops.render.render(write_still=True)

def head_point(rig):
    b = rig.data.bones["head"]
    return rig.matrix_world @ ((b.head_local + b.tail_local) / 2)


# ------------------------------------------------------------------ hairstyle: bun + see-through bangs
def make_bun_and_bangs(body, rig, hair, hmat):
    hb = rig.data.bones["head"]; hz0, hz1 = hb.head_local.z, hb.tail_local.z; hy = hb.head_local.y
    # 1) cut the ponytail tail: hair far from the scalp, behind and below the crown
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(body.data); scalp = BVHTree.FromBMesh(bmb); bmb.free()
    bm = bmesh.new(); bm.from_mesh(hair.data)
    drop = []
    for v in bm.verts:
        if v.co.y > hy + 0.02 and v.co.z < hz0 + 0.13:
            near = scalp.find_nearest(v.co)
            if near[0] is not None and near[3] > 0.022: drop.append(v)
    bmesh.ops.delete(bm, geom=drop, context="VERTS"); bm.to_mesh(hair.data); bm.free()
    _islands_keep(hair, lambda pts: len(pts) > 40 and max(c.z for c in pts) > hz0 + 0.05
                  and not (min(c.y for c in pts) > hy + 0.03 and max(c.z for c in pts) < hz0 + 0.14))
    # 2) bun: a slightly squashed sphere at the back-top, strands from the texture's radial patch
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=24, radius=1, location=(0, 0, 0))
    bun = bpy.context.object; bun.name = "Bun"
    top = max((v.co for v in hair.data.vertices), key=lambda c: c.z)
    centre = Vector((0, hy + 0.085, hz0 + 0.105))
    for v in bun.data.vertices:
        v.co = centre + Vector((v.co.x * 0.042, v.co.y * 0.036, v.co.z * 0.038))
    uvl = bun.data.uv_layers.active.data
    for poly in bun.data.polygons:
        for li in poly.loop_indices:
            u, vv = uvl[li].uv
            uvl[li].uv = (0.12 + 0.22 * u, 0.40 + 0.35 * vv)         # brown strand area of the cap
    bun.data.materials.append(hmat)
    for p in bun.data.polygons: p.use_smooth = True
    g = bun.vertex_groups.new(name="head"); g.add(list(range(len(bun.data.vertices))), 1.0, "REPLACE")
    bun.parent = rig; md = bun.modifiers.new("Armature", "ARMATURE"); md.object = rig
    # 3) bangs: real strand hair grown from the front hairline
    make_curve_bangs(body, rig)
    make_bun_strands(rig, bpy.data.objects["Bun"])
    make_side_wisps(body, rig)
    groom_scalp(body, rig, hair, bpy.data.objects["Bun"])


def hair_bsdf_material(name="HairStrands"):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL": nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    try: h.parametrization = "MELANIN"
    except Exception: pass
    h.inputs["Melanin"].default_value = 0.76; h.inputs["Melanin Redness"].default_value = 0.42
    h.inputs["Roughness"].default_value = 0.32; h.inputs["Radial Roughness"].default_value = 0.4
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    nt.links.new(h.outputs[0], out.inputs["Surface"])
    return m

def eye_level(body):
    eyes = bpy.data.objects["Eyes"]
    zs = [v.co.z for v in eyes.data.vertices]; ys = [v.co.y for v in eyes.data.vertices]
    return sum(zs) / len(zs), min(ys)

def make_particle_bangs(body, rig, hb):
    ez, ey = eye_level(body)
    line_z = ez + 0.052                     # front hairline
    hy = ey + 0.06
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    nx, nz = 30, 6; verts = []
    for j in range(nz + 1):
        z = line_z - 0.008 + 0.030 * j / nz
        for i in range(nx + 1):
            x = (i / nx - 0.5) * 0.124
            o_ = Vector((x, -0.5, z)); hit = bvh.ray_cast(o_, Vector((0, 1, 0)))
            co = hit[0] + hit[1] * 0.003 if hit[0] else Vector((x, hy - 0.09, z))
            verts.append(co)
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(nz) for i in range(nx)]
    me = bpy.data.meshes.new("BangsScalp"); me.from_pydata(verts, [], faces); me.update()
    em = bpy.data.objects.new("BangsScalp", me); bpy.context.scene.collection.objects.link(em)
    g = em.vertex_groups.new(name="head"); g.add(list(range(len(verts))), 1.0, "REPLACE")
    amd = em.modifiers.new("Armature", "ARMATURE"); amd.object = rig
    clear = bpy.data.materials.new("ScalpInvisible"); clear.use_nodes = True; cn = clear.node_tree
    for n in list(cn.nodes):
        if n.type != "OUTPUT_MATERIAL": cn.nodes.remove(n)
    tr = cn.nodes.new("ShaderNodeBsdfTransparent")
    cn.links.new(tr.outputs[0], next(n for n in cn.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    em.data.materials.clear(); em.data.materials.append(clear); em.data.materials.append(hair_bsdf_material())
    ps_mod = em.modifiers.new("Bangs", "PARTICLE_SYSTEM")
    ps = ps_mod.particle_system.settings
    ps.type = "HAIR"; ps.count = 3200; ps.hair_length = 0.072; ps.emit_from = "FACE"; ps.use_emit_random = True
    ps.normal_factor = 0.001; ps.object_align_factor = (0.0, -0.0036, -0.0142)
    ps.use_advanced_hair = True; ps.hair_step = 6
    ps.child_type = "INTERPOLATED"; ps.child_percent = 8; ps.rendered_child_count = 14
    ps.clump_factor = 0.35; ps.clump_shape = -0.2; ps.roughness_1 = 0.002; ps.roughness_endpoint = 0.004
    ps.length_random = 0.35
    ps.root_radius = 1.0; ps.tip_radius = 0.2; ps.radius_scale = 0.00012; ps.use_close_tip = True
    ps.material = 2
    em.show_instancer_for_render = False
    em.parent = rig
    return em


def make_curve_bangs(body, rig, n=2300, seed=3):
    """Air bangs as real strands: each one follows the forehead down to the brows."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body)
    root_lo, root_hi = ez + 0.058, ez + 0.088          # roots tucked under the cap; strands emerge at its edge
    half_w = 0.060
    def surf(x, z):
        h = bvh.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0)))
        return h[0].y if h[0] else None
    steps = 8
    pos, rad = [], []
    made = 0
    while made < n:
        x0 = rnd.uniform(-half_w, half_w)
        if abs(x0) < 0.0035 and rnd.random() < 0.6: continue          # soft centre parting
        z0 = rnd.uniform(root_lo, root_hi) - 0.010 * (abs(x0) / half_w) ** 2
        if surf(x0, z0) is None: continue
        side = 1 if x0 >= 0 else -1
        L = rnd.uniform(0.044, 0.058) * (1 - 0.18 * (abs(x0) / half_w) ** 2) + (z0 - root_lo) * 0.95
        sway = side * (0.004 + 0.010 * abs(x0) / half_w) + rnd.uniform(-0.003, 0.003)
        stand = rnd.uniform(0.0025, 0.005)
        pts = []
        ok = True
        for k in range(steps):
            t = k / (steps - 1)
            x = x0 + sway * t ** 1.3
            z = z0 - L * t
            y = surf(x, z)
            if y is None: ok = False; break
            y -= 0.0018 + stand * math.sin(min(t * 1.6, 1.0) * math.pi / 2) + 0.002 * t ** 3   # tips lift slightly
            pts.append((x, y, z))
        if not ok: continue
        for k, p_ in enumerate(pts):
            pos.extend(p_); rad.append(0.00005 * (1 - 0.75 * k / (steps - 1)))
        made += 1
    hc = bpy.data.hair_curves.new("Bangs")
    hc.add_curves([steps] * n)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT")
    ra.data.foreach_set("value", rad)
    hc.materials.append(hair_bsdf_material("BangsHair"))
    ob = bpy.data.objects.new("Bangs", hc); bpy.context.scene.collection.objects.link(ob)
    # follow the head bone rigidly
    pb = rig.pose.bones["head"]
    ob.parent = rig; ob.parent_type = "BONE"; ob.parent_bone = "head"
    bone_world = rig.matrix_world @ pb.matrix @ Matrix.Translation((0, pb.length, 0))
    ob.matrix_parent_inverse = bone_world.inverted() @ rig.matrix_world
    return ob


def _bone_follow(ob, rig, bone):
    pb = rig.pose.bones[bone]
    ob.parent = rig; ob.parent_type = "BONE"; ob.parent_bone = bone
    bone_world = rig.matrix_world @ pb.matrix @ Matrix.Translation((0, pb.length, 0))
    ob.matrix_parent_inverse = bone_world.inverted() @ rig.matrix_world

def make_bun_strands(rig, bun, n=3200, seed=5):
    """A twisted rope of hair coiled from the outside in: reads as a real chignon, not a ball."""
    import random
    rnd = random.Random(seed)
    vs = [v.co for v in bun.data.vertices]
    c = sum(vs, Vector()) / len(vs)
    br = max((v - c).length for v in vs)
    head = rig.data.bones["head"]
    axis = (c - (head.head_local + head.tail_local) / 2); axis.normalize()      # points away from the skull
    t1 = axis.cross(Vector((0, 0, 1))); t1.normalize(); t2 = axis.cross(t1)
    rope = br * 0.42; turns = 2.2; steps = 70
    pos, rad = [], []
    for _ in range(n):
        phi0 = rnd.uniform(0, 2 * math.pi); rr = rope * math.sqrt(rnd.random()); start = rnd.uniform(0, 0.25)
        for k in range(steps):
            t = start + (1 - start) * k / (steps - 1)
            th = t * turns * 2 * math.pi
            R = br * 0.85 * (1 - 0.92 * t)
            depth = math.sqrt(max(br * br - R * R, 0)) * 0.92 + rope * 0.25 - br * 0.12
            centre = c + (t1 * math.cos(th) + t2 * math.sin(th)) * R + axis * depth
            radial = (t1 * math.cos(th) + t2 * math.sin(th))
            phi = phi0 + th * 1.6                                   # twist of the rope
            off = (radial * math.cos(phi) + axis * math.sin(phi)) * rr
            pos.extend(centre + off); rad.append(0.000045)
    hc = bpy.data.hair_curves.new("BunStrands"); hc.add_curves([steps] * n)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(hair_bsdf_material("BunHair"))
    ob = bpy.data.objects.new("BunStrands", hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, "head")
    # the sphere becomes a dark core
    m = bun.data.materials[0]
    return ob

# ------------------------------------------------------------------ likeness: match the reference face
REF = os.path.join(HERE, "ref_delit.png")
PHOTO = dict(W=1048, H=1562, cx=525, eye=204, E=58.0, nose=240, mouth=256, chin=298)

def _bl2mh(v): return [v.x * 10, v.z * 10, -v.y * 10]

def face_landmarks(P, groups):
    R = json.load(open(os.path.join(DATA, "rigs/standard/rig.default.json")))
    el = group_center(P, groups, "joint-l-eye"); er = group_center(P, groups, "joint-r-eye")
    def bpos(name, end):
        spec = R[name][end]
        if spec["strategy"] == "CUBE": return group_center(P, groups, spec["cube_name"])
        if spec["strategy"] == "VERTEX": return mh2bl(P[spec["vertex_index"]])
        c = Vector()
        for i in spec["vertex_indices"]: c += Vector(P[i])
        return mh2bl(c / len(spec["vertex_indices"]))
    mouth = (bpos("oris05", "tail").z + bpos("oris01", "tail").z) / 2
    V = [mh2bl(p) for p in P]
    ez = (el.z + er.z) / 2; E = (el - er).length; eyf = min(el.y, er.y)
    mid = [v for v in V if abs(v.x) < 0.004 and ez - 0.16 < v.z < ez - 0.02 and v.y < eyf]
    nose = min((v for v in mid if v.z > ez - 0.06), key=lambda v: v.y).z
    chin = min((v for v in mid if v.y < eyf + 0.01), key=lambda v: v.z).z
    return dict(ez=ez, E=E, nose=nose, mouth=mouth, chin=chin, eyf=eyf)

def warp_face(P, groups):
    """Shorten/lengthen the lower face so nose, mouth and chin sit where the photo has them."""
    lm = face_landmarks(P, groups); ez, E = lm["ez"], lm["E"]
    k = E / PHOTO["E"]
    src = [0.0, lm["nose"] - ez, lm["mouth"] - ez, lm["chin"] - ez]
    dst = [0.0] + [-(PHOTO[n] - PHOTO["eye"]) * k for n in ("nose", "mouth", "chin")]
    def f(dz):
        if dz >= 0: return dz
        for (a0, b0), (a1, b1) in zip(zip(src, dst), list(zip(src, dst))[1:]):
            if a1 <= dz <= a0: return b0 + (b1 - b0) * (dz - a0) / (a1 - a0)
        return dz + (dst[-1] - src[-1])
    fade_lo = lm["chin"] - 0.09
    for i, p in enumerate(P):
        v = mh2bl(p); dz = v.z - ez
        if dz >= 0 or v.z < fade_lo or abs(v.x) > 0.11: continue
        w = 1.0 if v.z >= lm["chin"] else max(0.0, 1 - (lm["chin"] - v.z) / 0.09)
        nz = ez + f(dz) if v.z >= lm["chin"] else v.z + (dst[-1] - src[-1]) * w
        v.z = nz if v.z >= lm["chin"] else nz
        P[i] = _bl2mh(v)
    return lm, dict(src=src, dst=dst)

def photo_uv_and_mask(body, rig, P, groups):
    lm = face_landmarks(P, groups)
    k = PHOTO["E"] / lm["E"]
    me = body.data
    uvl = me.uv_layers.new(name="photo")
    mask = me.attributes.new("photomask", "FLOAT", "POINT")
    mouth = me.attributes.new("mouthzone", "FLOAT", "POINT")
    vals = []
    for v in me.vertices:
        px = PHOTO["cx"] + v.co.x * k
        py = PHOTO["eye"] - (v.co.z - lm["ez"]) * k
        # ellipse around the face, feathered; above the brows the real bangs take over
        e = ((px - PHOTO["cx"]) / 50.0) ** 2 + ((py - 246) / 62.0) ** 2
        m = max(0.0, min(1.0, (1.0 - e) / 0.45))
        m *= max(0.0, min(1.0, (py - 182) / 10.0))
        facing = max(0.0, min(1.0, (-v.normal.y - 0.35) / 0.35))
        em_ = ((px - PHOTO["cx"]) / 46.0) ** 2 + ((py - PHOTO["mouth"]) / 12.0) ** 2
        if em_ < 1.0: facing = 1.0                # lips and the slit between them take the photo too
        m *= facing
        m *= 1.0 if v.co.y < lm["eyf"] + 0.05 else 0.0
        vals.append((px, py, m))
        mask.data[v.index].value = m
        em2 = ((px - PHOTO["cx"]) / 38.0) ** 2 + ((py - PHOTO["mouth"]) / 13.0) ** 2
        mouth.data[v.index].value = 0.0
        keep = min(1.0, max(0.0, (em2 - 0.7) / 0.6))                          # lips: 3D + skin texture
        for ex in (496, 554):                                                  # eyes and lids: 3D eyes
            ee = ((px - ex) / 17.0) ** 2 + ((py - PHOTO["eye"]) / 10.0) ** 2
            keep = min(keep, max(0.0, min(1.0, (ee - 0.8) / 0.7)))
        mask.data[v.index].value = m * keep
    for poly in me.polygons:
        for li, vi in zip(poly.loop_indices, poly.vertices):
            px, py, _ = vals[vi]
            uvl.data[li].uv = (px / PHOTO["W"], 1 - py / PHOTO["H"])
    me.uv_layers.active = me.uv_layers["UVMap"]
    # material: MH skin (tinted toward the photo's tone) mixed with the photo by the mask
    m = me.materials[0]; nt = m.node_tree; b = principled(m)
    tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
    uvs = nt.nodes.new("ShaderNodeUVMap"); uvs.uv_map = "UVMap"; nt.links.new(uvs.outputs[0], tex.inputs[0])
    tint = nt.nodes.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs[0].default_value = 1
    tint.inputs[7].default_value = (1.04, 1.03, 1.10, 1)
    nt.links.new(tex.outputs["Color"], tint.inputs[6])
    ph = nt.nodes.new("ShaderNodeTexImage"); ph.image = img(REF); ph.extension = "EXTEND"
    uvp = nt.nodes.new("ShaderNodeUVMap"); uvp.uv_map = "photo"; nt.links.new(uvp.outputs[0], ph.inputs[0])
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "photomask"
    dt = nt.nodes.new("ShaderNodeTexImage"); dt.image = img(os.path.join(HERE, "ref_detail.png")); dt.extension = "EXTEND"
    nt.links.new(uvp.outputs[0], dt.inputs[0])
    dstr = nt.nodes.new("ShaderNodeMix"); dstr.data_type = "RGBA"; dstr.inputs[0].default_value = 0.6
    dstr.inputs[6].default_value = (0.5, 0.5, 0.5, 1); nt.links.new(dt.outputs["Color"], dstr.inputs[7])
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"; mul.inputs[0].default_value = 1.0
    nt.links.new(tint.outputs[2], mul.inputs[6]); nt.links.new(dstr.outputs[2], mul.inputs[7])
    x2 = nt.nodes.new("ShaderNodeVectorMath"); x2.operation = "SCALE"; x2.inputs[3].default_value = 2.0
    nt.links.new(mul.outputs[2], x2.inputs[0])
    mz = nt.nodes.new("ShaderNodeAttribute"); mz.attribute_name = "mouthzone"
    fm = nt.nodes.new("ShaderNodeMix"); fm.data_type = "RGBA"; fm.name = "FaceColor"
    nt.links.new(mz.outputs["Fac"], fm.inputs[0]); nt.links.new(x2.outputs[0], fm.inputs[6]); nt.links.new(ph.outputs["Color"], fm.inputs[7])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.name = "FaceMix"
    nt.links.new(at.outputs["Fac"], mix.inputs[0]); nt.links.new(tint.outputs[2], mix.inputs[6]); nt.links.new(fm.outputs[2], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return lm

def mouth_plug(body, rig, lm, photo_img):
    """A curved patch behind the lips, photo-mapped, so the lip slit shows teeth instead of the skull interior."""
    from mathutils.bvhtree import BVHTree
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    k = PHOTO["E"] / lm["E"]
    zc = lm["ez"] - (PHOTO["mouth"] - PHOTO["eye"]) / k
    nx, nz = 24, 6; verts, uvs = [], []
    for j in range(nz + 1):
        z = zc - 0.007 + 0.014 * j / nz
        for i in range(nx + 1):
            x = (i / nx - 0.5) * 0.056
            h = bvh.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0)))
            y = (h[0].y if h[0] else lm["eyf"]) + 0.0035
            verts.append(Vector((x, y, z)))
            uvs.append(((PHOTO["cx"] + x * k) / PHOTO["W"], 1 - (PHOTO["eye"] - (z - lm["ez"]) * k) / PHOTO["H"]))
    faces = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(nz) for i in range(nx)]
    me = bpy.data.meshes.new("MouthPlug"); me.from_pydata(verts, [], faces); me.update()
    uv = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li, vi in zip(poly.loop_indices, poly.vertices): uv.data[li].uv = uvs[vi]
    m = bpy.data.materials.new("MouthPlug"); m.use_nodes = True; bb = principled(m)
    t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = photo_img
    m.node_tree.links.new(t.outputs["Color"], bb.inputs["Base Color"]); bb.inputs["Roughness"].default_value = 0.4
    me.materials.append(m)
    ob = bpy.data.objects.new("MouthPlug", me); bpy.context.scene.collection.objects.link(ob)
    g = ob.vertex_groups.new(name="head"); g.add(list(range(len(verts))), 1.0, "REPLACE")
    ob.parent = rig; md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig


def make_side_wisps(body, rig, n=140, seed=11):
    """Thin face-framing strands from the temples down to the jaw, as in the reference."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body)
    steps = 10; pos = []; rad = []; made = 0
    while made < n:
        side = 1 if made % 2 == 0 else -1
        x0 = side * rnd.uniform(0.060, 0.068); z0 = ez + rnd.uniform(0.015, 0.035); y0 = ey + rnd.uniform(0.045, 0.060)
        L = rnd.uniform(0.07, 0.11); curl = rnd.uniform(0.004, 0.012)
        pts = []
        for k in range(steps):
            t = k / (steps - 1)
            z = z0 - L * t
            x_guess = x0 + side * curl * math.sin(t * math.pi * 0.8)
            # keep the strand just outside the cheek
            h = bvh.ray_cast(Vector((x_guess + side * 0.3, y0 - 0.01 * t, z)), Vector((-side, 0, 0)))
            x = (h[0].x + side * 0.004) if h[0] else x_guess
            x = side * max(abs(x), abs(x_guess) * 0.9)
            pts.append((x, y0 - 0.012 * t, z))
        for k, p_ in enumerate(pts): pos.extend(p_); rad.append(0.00004 * (1 - 0.7 * k / (steps - 1)))
        made += 1
    hc = bpy.data.hair_curves.new("SideWisps"); hc.add_curves([steps] * n)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(hair_bsdf_material("WispHair"))
    ob = bpy.data.objects.new("SideWisps", hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, "head")
    return ob


# ------------------------------------------------------------------ realism: skin and fabric shading
def _bump_chain(nt, bsdf, layers):
    """layers: list of (scale, strength, distance, detail, coords_socket). Chains Bump nodes into the normal."""
    prev = None
    for scale, strength, dist, detail, coords in layers:
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail; nz.inputs["Roughness"].default_value = 0.6
        if coords is not None: nt.links.new(coords, nz.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = strength; bp.inputs["Distance"].default_value = dist
        nt.links.new(nz.outputs["Fac"], bp.inputs["Height"])
        if prev is not None: nt.links.new(prev.outputs["Normal"], bp.inputs["Normal"])
        prev = bp
    nt.links.new(prev.outputs["Normal"], bsdf.inputs["Normal"])
    return prev

def realism_materials():
    # skin: pores + unevenness, varied roughness, stronger subsurface
    m = bpy.data.materials["Skin"]; nt = m.node_tree; b = principled(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _bump_chain(nt, b, [(55.0, 0.05, 0.002, 4.0, tc.outputs["UV"]), (900.0, 0.12, 0.0004, 2.0, tc.outputs["UV"])])
    rn = nt.nodes.new("ShaderNodeTexNoise"); rn.inputs["Scale"].default_value = 40.0; nt.links.new(tc.outputs["UV"], rn.inputs["Vector"])
    rr = nt.nodes.new("ShaderNodeMapRange"); rr.inputs[3].default_value = 0.38; rr.inputs[4].default_value = 0.58
    nt.links.new(rn.outputs["Fac"], rr.inputs[0]); nt.links.new(rr.outputs[0], b.inputs["Roughness"])
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion"); ao.inputs["Distance"].default_value = 0.015; ao.samples = 8
    aor = nt.nodes.new("ShaderNodeMapRange"); aor.inputs[3].default_value = 0.72; aor.inputs[4].default_value = 1.0
    nt.links.new(ao.outputs["AO"], aor.inputs[0])
    src = b.inputs["Base Color"].links[0].from_socket
    aom = nt.nodes.new("ShaderNodeMix"); aom.data_type = "RGBA"; aom.blend_type = "MULTIPLY"; aom.inputs[0].default_value = 1.0
    nt.links.new(src, aom.inputs[6]); nt.links.new(aor.outputs[0], aom.inputs[7]); nt.links.new(aom.outputs[2], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 0.35
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.4, 0.25)
    b.inputs["Subsurface Scale"].default_value = 0.006
    b.inputs["Specular IOR Level"].default_value = 0.38
    # tone down the de-lit photo's extra warmth
    mixn = nt.nodes.get("FaceMix")
    if mixn is not None:
        hs = nt.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 0.9; hs.inputs["Value"].default_value = 0.92
        src = mixn.inputs[7].links[0].from_socket if mixn.inputs[7].links else None
        if src is not None:
            gain = nt.nodes.new("ShaderNodeMix"); gain.data_type = "RGBA"; gain.blend_type = "MULTIPLY"; gain.name = "PhotoGain"
            gain.inputs[0].default_value = 1.0; gain.inputs[7].default_value = (1, 1, 1, 1)
            nt.links.new(src, hs.inputs["Color"]); nt.links.new(hs.outputs["Color"], gain.inputs[6]); nt.links.new(gain.outputs[2], mixn.inputs[7])
    # leggings / waistband: vertical knit ribs + fuzz, soft sheen
    for name, ribs in (("Leggings", 2200.0), ):
        m = bpy.data.materials[name]; nt = m.node_tree; b = principled(m)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wv = nt.nodes.new("ShaderNodeTexWave"); wv.wave_type = "BANDS"; wv.bands_direction = "X"
        wv.inputs["Scale"].default_value = ribs; wv.inputs["Distortion"].default_value = 0.6
        nt.links.new(tc.outputs["UV"], wv.inputs["Vector"])
        bp = nt.nodes.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = 0.08; bp.inputs["Distance"].default_value = 0.0003
        nt.links.new(wv.outputs["Fac"], bp.inputs["Height"])
        nz = nt.nodes.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 1500.0; nt.links.new(tc.outputs["UV"], nz.inputs["Vector"])
        bp2 = nt.nodes.new("ShaderNodeBump"); bp2.inputs["Strength"].default_value = 0.06; bp2.inputs["Distance"].default_value = 0.0002
        nt.links.new(nz.outputs["Fac"], bp2.inputs["Height"]); nt.links.new(bp.outputs["Normal"], bp2.inputs["Normal"])
        at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "waistband"
        seam = nt.nodes.new("ShaderNodeMapRange"); seam.inputs[1].default_value = 0.2; seam.inputs[2].default_value = 0.8
        nt.links.new(at.outputs["Fac"], seam.inputs[0])
        groove = nt.nodes.new("ShaderNodeMath"); groove.operation = "PINGPONG"; groove.inputs[1].default_value = 0.5
        nt.links.new(seam.outputs[0], groove.inputs[0])
        bp3 = nt.nodes.new("ShaderNodeBump"); bp3.inputs["Strength"].default_value = 0.6; bp3.inputs["Distance"].default_value = 0.002
        bp3.invert = True
        nt.links.new(groove.outputs[0], bp3.inputs["Height"]); nt.links.new(bp2.outputs["Normal"], bp3.inputs["Normal"])
        nt.links.new(bp3.outputs["Normal"], b.inputs["Normal"])
        rg = nt.nodes.new("ShaderNodeMapRange"); rg.inputs[3].default_value = 0.72; rg.inputs[4].default_value = 0.6
        nt.links.new(at.outputs["Fac"], rg.inputs[0]); nt.links.new(rg.outputs[0], b.inputs["Roughness"])
        b.inputs["Sheen Weight"].default_value = 0.6
        b.inputs["Sheen Roughness"].default_value = 0.4; b.inputs["Sheen Tint"].default_value = (0.55, 0.55, 0.6, 1)
        b.inputs["Specular IOR Level"].default_value = 0.3
    m = bpy.data.materials["Bra"]; nt = m.node_tree; b = principled(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    _bump_chain(nt, b, [(1800.0, 0.07, 0.0002, 2.0, tc.outputs["UV"])])
    b.inputs["Roughness"].default_value = 0.78; b.inputs["Sheen Weight"].default_value = 0.7
    b.inputs["Sheen Roughness"].default_value = 0.35; b.inputs["Specular IOR Level"].default_value = 0.3


# ------------------------------------------------------------------ realism: groomed strand hair over the scalp
def groom_scalp(body, rig, cap, bun, n=24000, seed=21):
    """Slicked-back hair: strands rooted on the hair cap, combed along the head toward the bun, then wound into it."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    # the MakeHuman cap becomes a dark matte under-layer that hides the scalp
    hm = cap.data.materials[0]; hb_ = principled(hm)
    for l in list(hb_.inputs["Base Color"].links): hm.node_tree.links.remove(l)
    hb_.inputs["Base Color"].default_value = (0.045, 0.024, 0.014, 1); hb_.inputs["Roughness"].default_value = 0.85
    hb_.inputs["Specular IOR Level"].default_value = 0.1
    bmc = bmesh.new(); bmc.from_mesh(cap.data); bmc.faces.ensure_lookup_table()
    bmesh.ops.triangulate(bmc, faces=bmc.faces[:])
    tris = [(f.verts[0].co.copy(), f.verts[1].co.copy(), f.verts[2].co.copy()) for f in bmc.faces]
    surf = BVHTree.FromBMesh(bmc); bmc.free()
    areas = [((b - a).cross(c - a)).length / 2 for a, b, c in tris]
    tot = sum(areas); cum = []; acc = 0
    for a in areas: acc += a; cum.append(acc / tot)
    import bisect
    bv = [v.co for v in bun.data.vertices]
    bc = sum(bv, Vector()) / len(bv)
    br = max((v - bc).length for v in bv)
    ez, ey = eye_level(body)
    pos, rad, sizes = [], [], []
    made = 0; tries = 0
    while made < n and tries < n * 4:
        tries += 1
        t = tris[bisect.bisect_left(cum, rnd.random())]
        u, v_ = rnd.random(), rnd.random()
        if u + v_ > 1: u, v_ = 1 - u, 1 - v_
        p0 = t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v_
        if p0.y < ey + 0.035 and p0.z < ez + 0.06: continue      # leave the face/forehead to the bangs
        hit = surf.find_nearest(p0)
        if hit[0] is None: continue
        p = hit[0]; nrm = hit[1]
        lift = rnd.uniform(0.0008, 0.0035)
        pts = [p + nrm * lift]
        jitter = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * 0.15
        for k in range(40):
            to_bun = bc - p
            if to_bun.length < br * 1.05: break
            hit = surf.find_nearest(p)
            nrm = hit[1] if hit[0] is not None else Vector((0, 0, 1))
            d = to_bun - nrm * to_bun.dot(nrm)
            if d.length < 1e-6: break
            d = (d.normalized() + jitter * 0.3).normalized()
            p = p + d * 0.012
            hit = surf.find_nearest(p)
            if hit[0] is not None: p = hit[0]
            lift_k = lift + 0.0008 * k                         # strands stack up as they converge
            pts.append(p + (hit[1] if hit[0] is not None else nrm) * lift_k)
        if len(pts) < 3: continue
        # wind the tail around the bun
        a0 = rnd.uniform(0, 2 * math.pi); tilt = rnd.uniform(-0.6, 0.6)
        for k in range(1, 3):
            a = a0 + k * 0.45
            dvec = Vector((math.cos(a), math.sin(tilt) * 0.6, math.sin(a))).normalized()
            pts.append(bc + dvec * br * rnd.uniform(0.95, 1.05))
        sizes.append(len(pts))
        for k, q in enumerate(pts):
            pos.extend(q); rad.append(0.00004 * (1 - 0.5 * k / len(pts)))
        made += 1
    hc = bpy.data.hair_curves.new("ScalpHair"); hc.add_curves(sizes)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(hair_bsdf_material("ScalpHairMat"))
    ob = bpy.data.objects.new("ScalpHair", hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, "head")
    return ob


def strap(body, rig, mat, sgn, sx, bt, nb, yc, neck_y, width=0.030, push=0.0045, samples=110):
    """A clean racerback strap: a ribbon that follows the skin from the cup over the shoulder to the back centre."""
    from mathutils.bvhtree import BVHTree
    from mathutils import kdtree, geometry
    bmb = bmesh.new(); bmb.from_mesh(body.data); surf = BVHTree.FromBMesh(bmb); bmb.free()
    def onskin(x, z, front):
        o = Vector((x, -0.6 if front else 0.6, z)); d = Vector((0, 1 if front else -1, 0))
        h = surf.ray_cast(o, d); return h[0]
    top_z = nb + 0.005
    guide = [onskin(sgn * (sx - 0.004), nb - 0.135, True), onskin(sgn * (sx + 0.002), nb - 0.06, True),
             None,
             onskin(sgn * (sx - 0.010), nb - 0.025, False), onskin(sgn * 0.036, bt + 0.13, False), onskin(sgn * 0.012, bt + 0.10, False)]
    # over the shoulder: drop a ray from above between front and back
    h = surf.ray_cast(Vector((sgn * (sx + 0.004), (guide[1].y + guide[3].y) / 2, nb + 0.4)), Vector((0, 0, -1)))
    guide[2] = h[0]
    pts = []
    for i in range(samples):
        t = i / (samples - 1) * (len(guide) - 1); k = min(int(t), len(guide) - 2); f = t - k
        p0 = guide[max(k - 1, 0)]; p1 = guide[k]; p2 = guide[k + 1]; p3 = guide[min(k + 2, len(guide) - 1)]
        q = 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
        hit = surf.find_nearest(q); pts.append((hit[0], hit[1]))
    verts = []
    for i, (c, n) in enumerate(pts):
        tng = (pts[min(i + 1, samples - 1)][0] - pts[max(i - 1, 0)][0]).normalized()
        side = n.cross(tng).normalized()
        for sw in (-0.5, 0.5):
            q = c + side * width * sw
            hh = surf.find_nearest(q); verts.append(hh[0] + hh[1] * push)
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(samples - 1)]
    me = bpy.data.meshes.new("Strap"); me.from_pydata(verts, [], faces); me.update()
    for poly in me.polygons: poly.use_smooth = True
    me.materials.append(mat)
    ob = bpy.data.objects.new("Strap" + ("L" if sgn > 0 else "R"), me); bpy.context.scene.collection.objects.link(ob)
    # skin weights interpolated from the body surface (smooth, so the strap does not crumple)
    for g in body.vertex_groups: ob.vertex_groups.new(name=g.name)
    dt = ob.modifiers.new("WeightsFromBody", "DATA_TRANSFER"); dt.object = body
    dt.use_vert_data = True; dt.data_types_verts = {"VGROUP_WEIGHTS"}; dt.vert_mapping = "POLYINTERP_NEAREST"
    dt.layers_vgroup_select_src = "ALL"; dt.layers_vgroup_select_dst = "NAME"
    for o in bpy.context.selected_objects: o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    arm_mods = [m for m in body.modifiers if m.type == "ARMATURE"]
    for m in arm_mods: m.show_viewport = False          # transfer from the rest shape
    bpy.context.view_layer.update()
    bpy.ops.object.modifier_apply(modifier=dt.name)
    for m in arm_mods: m.show_viewport = True
    ob.parent = rig; md = ob.modifiers.new("Armature", "ARMATURE"); md.object = rig
    md.use_deform_preserve_volume = True
    ob.modifiers.move(ob.modifiers.find("Armature"), 0)
    sol = ob.modifiers.new("Solid", "SOLIDIFY"); sol.thickness = 0.0025; sol.offset = 1
    sub = ob.modifiers.new("Sub", "SUBSURF"); sub.levels = 1; sub.render_levels = 2
    return ob

# ------------------------------------------------------------------ realism: image-based studio lighting
def studio_lighting(strength=1.0, rotate_deg=110.0, keep_lights=0.35):
    """HDRI lights the character; the camera still sees a clean light-grey backdrop like the reference."""
    path = os.path.join(HERE, "dl/hdri/monochrome_studio_03_2k.hdr")
    hdr = bpy.data.images.get(os.path.basename(path)) or bpy.data.images.load(path)
    sc = bpy.context.scene; w = sc.world; nt = w.node_tree; nt.nodes.clear()
    tc = nt.nodes.new("ShaderNodeTexCoord"); mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value[2] = math.radians(rotate_deg)
    env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = hdr
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"]); nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    light = nt.nodes.new("ShaderNodeBackground"); light.inputs["Strength"].default_value = strength
    nt.links.new(env.outputs["Color"], light.inputs["Color"])
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Color"].default_value = (0.93, 0.93, 0.92, 1); bg.inputs["Strength"].default_value = 1.45
    lp = nt.nodes.new("ShaderNodeLightPath"); mix = nt.nodes.new("ShaderNodeMixShader"); out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(light.outputs[0], mix.inputs[1]); nt.links.new(bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for o in bpy.data.objects:
        if o.type == "LIGHT": o.data.energy *= keep_lights
    sc.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    try: sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError: pass
    return True


def calibrate_face(out_png, iters=2):
    """Match the photo-mapped face to the surrounding skin as rendered (same light, same camera)."""
    import numpy as np
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene; rig = bpy.data.objects["Rig"]; body = bpy.data.objects["Body"]
    m = bpy.data.materials["Skin"]; gain = m.node_tree.nodes["PhotoGain"]
    ez, ey = eye_level(body)
    lm = face_landmarks(_cache["P"], load_base()[2])
    def front_point(x, z):
        from mathutils.bvhtree import BVHTree
        bm = bmesh.new(); bm.from_mesh(body.data); t = BVHTree.FromBMesh(bm); bm.free()
        h = t.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0))); return body.matrix_world @ h[0] if h[0] is not None else None
    cheek = [q for q in (front_point(sx * 0.036, ez - 0.035) for sx in (1, -1)) if q is not None]
    jaw = [q for q in [front_point(sx * 0.038, lm["chin"] + 0.018) for sx in (1, -1)] + [front_point(sx * 0.025, lm["chin"] - 0.035) for sx in (1, -1)] if q is not None]
    print("samples", len(cheek), len(jaw))
    hp = head_point(rig)
    for it in range(iters):
        shot(out_png, hp + Vector((0, 0, -0.04)), 0.7, 0, 0, res=(400, 480), samples=24)
        img_ = np.asarray(bpy.data.images.load(out_png, check_existing=False).pixels[:]).reshape(480, 400, 4)[..., :3]
        def sample(pts):
            vals = []
            for p_ in pts:
                c = world_to_camera_view(sc, sc.camera, p_); x = int(c.x * 400); y = int(c.y * 480)
                vals.append(img_[max(y - 4, 0):y + 4, max(x - 4, 0):x + 4].reshape(-1, 3).mean(0))
            return np.mean(vals, 0)
        a, b = sample(cheek), sample(jaw)
        g = list(gain.inputs[7].default_value)
        ratio = np.clip(b / np.maximum(a, 1e-4) * 1.04, 0.6, 1.4)      # cheeks a touch lighter than the jaw/neck
        g = [float(g[i] * ratio[i]) for i in range(3)] + [1.0]
        gain.inputs[7].default_value = g
        print("calib", it, "cheek", np.round(a, 3), "jaw", np.round(b, 3), "gain", np.round(g[:3], 3))
    return gain.inputs[7].default_value[:]


def hide_under_clothes(body, shell_names, near=0.012, edge_margin=0.03):
    """Game-style: body faces fully covered by clothing are masked, so skin can never poke through."""
    from mathutils.bvhtree import BVHTree
    from mathutils import kdtree
    trees, edges = [], []
    for n in shell_names:
        o = bpy.data.objects[n]; bm = bmesh.new(); bm.from_mesh(o.data)
        trees.append(BVHTree.FromBMesh(bm))
        edges.append([v.co.copy() for v in bm.verts if v.is_boundary])
        bm.free()
    edges = [c for pts in edges for c in pts]
    kd = kdtree.KDTree(len(edges))
    for i, c in enumerate(edges): kd.insert(c, i)
    kd.balance()
    hidden = []
    for v in body.data.vertices:
        d = min((t.find_nearest(v.co)[3] or 1.0) for t in trees)
        if d < near and kd.find(v.co)[2] > edge_margin: hidden.append(v.index)
    g = body.vertex_groups.get("covered") or body.vertex_groups.new(name="covered")
    g.add(hidden, 1.0, "REPLACE")
    mk = body.modifiers.new("HideCovered", "MASK"); mk.vertex_group = "covered"; mk.invert_vertex_group = True
    body.modifiers.move(body.modifiers.find("HideCovered"), 1)          # after the armature, before subdivision
    print("hidden body verts", len(hidden), "of", len(body.data.vertices))


def add_corrective_smooth(names, iterations=8, factor=0.5):
    """Smooth away skinning folds after the armature, relative to the rest shape (keeps the sculpted form)."""
    for n in names:
        o = bpy.data.objects.get(n)
        if o is None: continue
        cs = o.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
        cs.rest_source = "ORCO"; cs.smooth_type = "LENGTH_WEIGHTED"; cs.iterations = iterations; cs.factor = factor
        cs.use_only_smooth = False; cs.use_pin_boundary = True
        ai = next(i for i, m in enumerate(o.modifiers) if m.type == "ARMATURE")
        o.modifiers.move(o.modifiers.find(cs.name), ai + 1)


def make_strand_brows(body, rig, per_brow=800, seed=13):
    """Real eyebrow hairs: distributed by the brow texture's density, lying on the skin;
    head hairs point up and out, tail hairs sweep outward and slightly down."""
    import random, numpy as np
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    card = bpy.data.objects["Eyebrows"]; im = bpy.data.images["eyebrow010.png"]
    W, H = im.size; A = np.array(im.pixels[:]).reshape(H, W, 4)[..., 3]
    me = card.data; uvl = me.uv_layers.active.data
    bm = bmesh.new(); bm.from_mesh(body.data); surf = BVHTree.FromBMesh(bm); bm.free()
    tris = []
    for poly in me.polygons:
        vs = [me.vertices[i].co.copy() for i in poly.vertices]; uv = [uvl[li].uv.copy() for li in poly.loop_indices]
        for k in range(1, len(vs) - 1):
            a = ((vs[k] - vs[0]).cross(vs[k + 1] - vs[0])).length / 2
            tris.append((a, (vs[0], vs[k], vs[k + 1]), (uv[0], uv[k], uv[k + 1])))
    pos, rad, sizes = [], [], []
    for side in (1, -1):
        T = [t for t in tris if (t[1][0].x + t[1][1].x + t[1][2].x) * side > 0]
        xs = [abs(v.x) for t in T for v in t[1]]; x0, x1 = min(xs), max(xs)
        tot = sum(t[0] for t in T); made = tries = 0
        while made < per_brow and tries < per_brow * 30:
            tries += 1
            r_ = rnd.random() * tot; acc = 0
            for t in T:
                acc += t[0]
                if acc >= r_: break
            a_, b_ = rnd.random(), rnd.random()
            if a_ + b_ > 1: a_, b_ = 1 - a_, 1 - b_
            p0 = t[1][0] + (t[1][1] - t[1][0]) * a_ + (t[1][2] - t[1][0]) * b_
            uv = t[2][0] + (t[2][1] - t[2][0]) * a_ + (t[2][2] - t[2][0]) * b_
            al = A[min(int(uv.y * H), H - 1), min(int(uv.x * W), W - 1)]
            if rnd.random() > al ** 0.8: continue
            hit = surf.find_nearest(p0)
            if hit[0] is None: continue
            p, n = hit[0], hit[1]
            s_ = (abs(p.x) - x0) / max(x1 - x0, 1e-4)              # 0 = brow head, 1 = tail
            lat = Vector((side, 0, 0)); lat = (lat - n * lat.dot(n)).normalized()
            upv = n.cross(lat) * side
            if upv.z < 0: upv = -upv
            ang = math.radians(70 * (1 - s_) ** 1.5 - 12 * s_ + rnd.uniform(-10, 10))
            d = (lat * math.cos(ang) + upv * math.sin(ang)).normalized()
            L = rnd.uniform(0.005, 0.0085) * (0.75 + 0.35 * math.sin(math.pi * min(s_ * 1.2, 1)))
            pts = []; q = p.copy()
            for k in range(5):
                hh = surf.find_nearest(q); nq = hh[1] if hh[0] is not None else n
                base = hh[0] if hh[0] is not None else q
                pts.append(base + nq * (0.00025 + 0.00045 * k / 4))
                d = (d - nq * d.dot(nq)).normalized()
                q = base + d * (L / 4)
            sizes.append(len(pts))
            for k, q in enumerate(pts): pos.extend(q); rad.append(0.000028 * (1 - 0.6 * k / 4))
            made += 1
    hc = bpy.data.hair_curves.new("BrowHairs"); hc.add_curves(sizes)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    m = hair_bsdf_material("BrowHairMat"); h = next(n for n in m.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    h.inputs["Melanin"].default_value = 0.70; h.inputs["Melanin Redness"].default_value = 0.5
    hc.materials.append(m)
    ob = bpy.data.objects.new("BrowHairs", hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, "head")
    return ob


# ====================================================================== hairstyle v2 (soft, voluminous, like the reference)
HAIR_MELANIN, HAIR_REDNESS = 0.60, 0.55

def hair_bsdf_material(name="HairStrands", melanin=None, redness=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL": nt.nodes.remove(n)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    try: h.parametrization = "MELANIN"
    except Exception: pass
    h.inputs["Melanin"].default_value = HAIR_MELANIN if melanin is None else melanin
    h.inputs["Melanin Redness"].default_value = HAIR_REDNESS if redness is None else redness
    h.inputs["Roughness"].default_value = 0.33; h.inputs["Radial Roughness"].default_value = 0.4
    h.inputs["Random Color"].default_value = 0.12; h.inputs["Random Roughness"].default_value = 0.2
    h.inputs["Coat"].default_value = 0.1
    nt.links.new(h.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    return m

def _curves(name, sizes, pos, rad, mat, rig, bone="head"):
    hc = bpy.data.hair_curves.new(name); hc.add_curves(sizes)
    hc.position_data.foreach_set("vector", pos)
    ra = hc.attributes.get("radius") or hc.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", rad)
    hc.materials.append(mat)
    ob = bpy.data.objects.new(name, hc); bpy.context.scene.collection.objects.link(ob)
    _bone_follow(ob, rig, bone)
    return ob

def _cap_tree(cap):
    from mathutils.bvhtree import BVHTree
    bmc = bmesh.new(); bmc.from_mesh(cap.data); bmesh.ops.triangulate(bmc, faces=bmc.faces[:])
    tris = [(f.verts[0].co.copy(), f.verts[1].co.copy(), f.verts[2].co.copy()) for f in bmc.faces]
    tree = BVHTree.FromBMesh(bmc); bmc.free()
    areas = [((b - a).cross(c - a)).length / 2 for a, b, c in tris]
    cum, acc = [], 0.0
    for a in areas: acc += a; cum.append(acc / sum(areas))
    return tris, cum, tree

def _sample(tris, cum, rnd):
    import bisect
    t = tris[min(bisect.bisect_left(cum, rnd.random()), len(tris) - 1)]
    u, v = rnd.random(), rnd.random()
    if u + v > 1: u, v = 1 - u, 1 - v
    return t[0] + (t[1] - t[0]) * u + (t[2] - t[0]) * v

def groom_scalp(body, rig, cap, bun, n=30000, seed=21):
    """Soft updo: strands combed from the hairline toward the bun, lifted off the scalp for volume,
    gathered into clumps with a gentle wave."""
    import random
    rnd = random.Random(seed)
    hm = cap.data.materials[0]; hb_ = principled(hm)
    for l in list(hb_.inputs["Base Color"].links): hm.node_tree.links.remove(l)
    hb_.inputs["Base Color"].default_value = (0.075, 0.042, 0.026, 1); hb_.inputs["Roughness"].default_value = 0.85
    hb_.inputs["Specular IOR Level"].default_value = 0.1
    tris, cum, surf = _cap_tree(cap)
    bv = [v.co for v in bun.data.vertices]; bc = sum(bv, Vector()) / len(bv); br = max((v - bc).length for v in bv)
    ez, ey = eye_level(body)
    clumps = [(Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))) * 0.18, rnd.uniform(0, 6.28)) for _ in range(500)]
    pos, rad, sizes = [], [], []; made = tries = 0
    while made < n and tries < n * 4:
        tries += 1
        p0 = _sample(tris, cum, rnd)
        if p0.y < ey + 0.035 and p0.z < ez + 0.06 and abs(p0.x) < 0.050: continue   # forehead belongs to the bangs
        hit = surf.find_nearest(p0)
        if hit[0] is None: continue
        p, nrm = hit[0], hit[1]
        jit, phase = clumps[rnd.randrange(len(clumps))]
        crown = 1.0 + 1.2 * max(0.0, min(1.0, (p.z - (ez + 0.08)) / 0.06))  # more volume on top
        lift = rnd.uniform(0.0015, 0.0045) * crown
        pts = [p + nrm * lift]; k = 0
        while k < 45:
            to_bun = bc - p
            if to_bun.length < br * 1.05: break
            h = surf.find_nearest(p); nrm = h[1] if h[0] is not None else Vector((0, 0, 1))
            d = to_bun - nrm * to_bun.dot(nrm)
            if d.length < 1e-6: break
            d = (d.normalized() + jit * 0.3).normalized()
            side = d.cross(nrm).normalized()
            p = p + d * 0.011
            h = surf.find_nearest(p)
            if h[0] is not None: p, nrm = h[0], h[1]
            wave = side * 0.0011 * math.sin(k * 0.75 + phase)
            pts.append(p + nrm * (lift + 0.0011 * k) * crown + wave)
            k += 1
        if len(pts) < 3: continue
        a0 = rnd.uniform(0, 2 * math.pi); tilt = rnd.uniform(-0.6, 0.6)
        for j in (1, 2):
            a = a0 + j * 0.45
            pts.append(bc + Vector((math.cos(a), math.sin(tilt) * 0.6, math.sin(a))).normalized() * br * rnd.uniform(0.95, 1.05))
        sizes.append(len(pts))
        for j, q in enumerate(pts): pos.extend(q); rad.append(0.000038 * (1 - 0.5 * j / len(pts)))
        made += 1
    ob = _curves("ScalpHair", sizes, pos, rad, hair_bsdf_material("ScalpHairMat"), rig)
    make_flyaways(body, rig, cap, bun)
    return ob

def make_flyaways(body, rig, cap, bun, n=500, seed=31):
    """Stray hairs over the crown, hairline and bun: what makes hair read as real, not sculpted."""
    import random
    rnd = random.Random(seed)
    tris, cum, surf = _cap_tree(cap)
    ez, ey = eye_level(body)
    pos, rad, sizes = [], [], []
    for _ in range(n):
        p0 = _sample(tris, cum, rnd); h = surf.find_nearest(p0)
        if h[0] is None or (p0.y < ey + 0.035 and p0.z < ez + 0.06): continue
        p, nrm = h[0], h[1]
        t = Vector((rnd.uniform(-1, 1), rnd.uniform(-1, 1), rnd.uniform(-1, 1))); t = (t - nrm * t.dot(nrm)).normalized()
        L = rnd.uniform(0.02, 0.06); rise = rnd.uniform(0.15, 0.6); pts = []
        for k in range(8):
            s_ = k / 7
            pts.append(p + nrm * (0.003 + L * rise * math.sin(s_ * 1.6)) + t * L * s_)
        sizes.append(8)
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000022 * (1 - 0.6 * k / 7))
    return _curves("Flyaways", sizes, pos, rad, hair_bsdf_material("FlyawayMat"), rig)

def make_curve_bangs(body, rig, n=2000, seed=3):
    """See-through ("air") bangs: thin strands gathered into separate pieces, a soft centre parting,
    the outer pieces sweeping to the sides; ends at the brows so the forehead and brows show through."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body)
    def surf(x, z):
        h = bvh.ray_cast(Vector((x, -0.5, z)), Vector((0, 1, 0)))
        return h[0].y if h[0] else None
    half = 0.064; root_lo, root_hi = ez + 0.058, ez + 0.090
    guides = []
    for side in (1, -1):
        for i in range(11):
            gx = side * (0.006 + (half - 0.006) * (i + rnd.uniform(-0.25, 0.25)) / 10.5)
            f = abs(gx) / half
            tip = ez + 0.019 - 0.028 * f ** 2 + rnd.uniform(-0.004, 0.004)        # longer toward the temples
            sweep = side * (0.003 + 0.030 * f ** 1.6)                              # curtain: outer pieces fan out
            guides.append((gx, tip, sweep, rnd.uniform(0.6, 1.0)))
    pos, rad, sizes = [], [], []; steps = 10; made = tries = 0
    while made < n and tries < n * 6:
        tries += 1
        gx, tip, sweep, dens = guides[rnd.randrange(len(guides))]
        if rnd.random() > dens: continue
        x0 = gx + rnd.gauss(0, 0.004); z0 = rnd.uniform(root_lo, root_hi)
        if surf(x0, z0) is None: continue
        L = z0 - tip + rnd.uniform(-0.003, 0.003)
        pts = []; ok = True
        for k in range(steps):
            t = k / (steps - 1)
            clump = 0.75 * t ** 1.5                                                  # strands converge into the piece
            x = x0 * (1 - clump) + gx * clump + sweep * t ** 1.4
            z = z0 - L * t + 0.004 * t ** 3 * (abs(x) / half)                      # tips flick up slightly at the sides
            y = surf(x, z)
            if y is None: ok = False; break
            y -= 0.0018 + 0.0035 * math.sin(min(t * 1.6, 1.0) * math.pi / 2) + 0.0015 * t ** 3
            pts.append((x, y, z))
        if not ok: continue
        sizes.append(steps)
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000042 * (1 - 0.7 * k / (steps - 1)))
        made += 1
    return _curves("Bangs", sizes, pos, rad, hair_bsdf_material("BangsHair"), rig)

def make_side_wisps(body, rig, n=900, seed=11):
    """Face-framing pieces from the temples down to the jaw, in front of the ears, with a soft S-wave."""
    import random
    from mathutils.bvhtree import BVHTree
    rnd = random.Random(seed)
    bmb = bmesh.new(); bmb.from_mesh(body.data); bvh = BVHTree.FromBMesh(bmb); bmb.free()
    ez, ey = eye_level(body)
    pieces = []
    for side in (1, -1):
        for i in range(4):
            pieces.append((side, ez + 0.030 + 0.012 * i + rnd.uniform(-0.004, 0.004), ey + 0.040 + 0.006 * i,
                           rnd.uniform(0.095, 0.135), rnd.uniform(0, 6.28), rnd.uniform(0.6, 1.0)))
    pos, rad, sizes = [], [], []; steps = 16; made = 0
    while made < n:
        side, z0, y0, L, ph, dens = pieces[rnd.randrange(len(pieces))]
        if rnd.random() > dens: continue
        zr = z0 + rnd.gauss(0, 0.003); yr = y0 + rnd.gauss(0, 0.003); Ls = L * rnd.uniform(0.85, 1.05)
        pts = []
        for k in range(steps):
            t = k / (steps - 1); z = zr - Ls * t; y = yr - 0.012 * t
            h = bvh.ray_cast(Vector((side * 0.3, y, z)), Vector((-side, 0, 0)))
            skin = abs(h[0].x) if h[0] else 0.06
            x = side * (skin + 0.004 + 0.004 * t + 0.0025 * math.sin(t * 5.0 + ph))     # S-wave just off the cheek
            pts.append((x, y + 0.002 * math.sin(t * 4.0 + ph), z))
        sizes.append(steps)
        for k, q in enumerate(pts): pos.extend(q); rad.append(0.000036 * (1 - 0.6 * k / (steps - 1)))
        made += 1
    return _curves("SideWisps", sizes, pos, rad, hair_bsdf_material("WispHair"), rig)
