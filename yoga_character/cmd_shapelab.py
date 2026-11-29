"""Face lab: rebuild the character for each variant in shapelab.json and render front + 3/4 face views.
Variant: {"name", "set": {"module.ATTR": value}, "add": [[target, weight]], "drop": [substring], "hide": [object]}"""
import importlib, json, bpy, mathutils, yogalib, mhlib, mhpose, mhface, face_fit
V = mathutils.Vector
cfg = json.load(open("@@WS@@/shapelab.json"))
MODS = {"mhlib": mhlib, "mhpose": mhpose, "mhface": mhface, "face_fit": face_fit}
for var in cfg["variants"]:
    for m in (mhface, face_fit, mhlib, mhpose): importlib.reload(m)
    for k, val in var.get("set", {}).items():
        mod, attr = k.split("."); setattr(MODS[mod], attr, tuple(val) if isinstance(val, list) else val)
    tg = [t for t in mhlib.DEFAULT_TARGETS if not any(d in t[0] for d in var.get("drop", []))]
    tg += [(t, w) for t, w in var.get("add", [])]
    body, rig, P = mhlib.build_full(targets=tg, height=0.2)
    yogalib.setup_scene(bpy.context.scene); mhlib.studio_lighting()
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, 0)); g = bpy.context.object; g.name = "Ground"; g.is_shadow_catcher = True
    mhpose.calibrate_lip_seal(); mhpose.reset(); mhpose.ground()
    if var.get("exec"): exec(var["exec"])            # per-variant scene tweak (lighting, view transform, materials)
    for n in cfg.get("hide", []) + var.get("hide", []):
        if n in bpy.data.objects: bpy.data.objects[n].hide_render = True
    ez, ey = mhlib.eye_level(body); ezw = ez + rig.location.z
    c = V((0, ey, ezw - 0.035)); D = 2.2; W, H = cfg.get("res", [400, 450])
    views = cfg.get("views") or [{"tag": "f", "ang": 0}, {"tag": "q", "ang": 35}]
    for vw in views:      # span s covers 0.42*s metres along the longer image side; dz is relative to the eye line
        tgt = V((vw.get("dx", 0.0), ey, ezw + vw.get("dz", -0.035)))
        mhlib.shot("@@WS@@/lab_%s_%s.png" % (var["name"], vw["tag"]), tgt, D, vw.get("ang", 0), vw.get("elev", 0),
                   res=tuple(vw.get("res", (W, H))), lens=85 * D / vw.get("span", cfg.get("span", 0.52)), samples=cfg.get("samples", 24))
    print("done", var["name"])
