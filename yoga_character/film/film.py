"""Render the yoga studio film's shots (run in Blender on studio.blend).

  blender -b studio.blend --python film.py -- capture                 # build + capture the key poses -> poses.json
  blender -b studio.blend --python film.py -- render A,B [--preview N] # render shots (resumes: skips existing frames)

Timeline in seconds (24 fps), cut to the music's 7.5 s sections. Each shot has a camera move and a pose track;
dissolves overlap two shots by one second.
"""
import bpy, sys, os, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))                  # yoga_character/film
OUT = os.path.join(HERE, "out"); ASSETS = os.path.join(HERE, "assets"); YC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(YC, "py312")); sys.path.insert(0, YC)
V = OUT; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
from mathutils import Vector, Euler
import mhlib, mhpose, anim

FPS = 24
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
KEYS = ["tadasana", "tree_mid", "tree_arms_mid", "tree", "warrior2", "triangle_wide", "downdog", "anjali"]
DOWNDOG_TURN = 90.0            # downward dog runs along the mat (x): hands toward +x, the front of the mat
MAT_X = -0.12
FILM_SAMPLES = 6               # 8 looked the same at this size and cost a third more
# the film's ponytail: fewer, thicker strands (a strand is under a pixel at 1280 wide; the hair renders ~30% faster)
mhlib.PONYTAIL = dict(mhlib.PONYTAIL, strands=24000, radius=mhlib.PONYTAIL["radius"] * 1.6)

def sm(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)
def glide(x): x = min(max(x, 0.0), 1.0); return 0.5 * x + 0.5 * sm(x)        # half linear, half eased: never stops dead
def lerp(a, b, u): return [p + (q - p) * u for p, q in zip(a, b)]

# ------------------------------------------------------------------ shots: (t0, t1), camera(t) and pose(t)
SHOTS = {
    "A": dict(t=(3.6, 9.5), lens=24, fstop=5.6, focus="spine03",
              eye=((3.9, -6.0, 1.45), (3.0, -4.7, 1.22)), target=((-0.9, 0.9, 1.0), (-0.5, 0.5, 0.95))),
    "B": dict(t=(9.5, 15.0), lens=50, fstop=2.8, focus="head",
              eye=((0.95, -3.55, 1.38), (0.55, -2.95, 1.36)), target=((0.0, 0.0, 1.31), (0.0, 0.0, 1.35))),
    "C": dict(t=(15.0, 23.5), lens=24, fstop=4.0, focus="spine01",
              orbit=dict(c=(0.0, 0.0), r=(3.7, 3.35), az=(42.0, 22.0), h=(0.75, 0.82), tz=(1.05, 1.12))),
    "D": dict(t=(22.5, 30.0), lens=40, fstop=4.0, focus="spine03",
              eye=((-0.75, -4.7, 1.12), (0.45, -4.7, 1.16)), target=((-0.40, 0.0, 0.92), (0.0, 0.0, 0.95))),
    "E": dict(t=(30.0, 38.5), lens=30, fstop=4.0, focus="spine01",
              eye=((-1.9, -3.7, 0.62), (-1.45, -3.25, 0.70)), target=((-0.15, 0.0, 0.80), (-0.15, 0.0, 0.82))),
    "F": dict(t=(37.5, 46.5), lens=32, fstop=3.5, focus="spine05",
              eye=((-0.95, -3.25, 0.45), (0.25, -3.15, 0.50)), target=((-0.40, 0.0, 0.60), (-0.05, 0.0, 0.62))),
    "G": dict(t=(45.5, 53.5), lens=28, fstop=4.0, focus="head",
              eye=((0.55, -2.35, 1.38), (2.7, -5.7, 2.45)), target=((0.0, 0.0, 1.30), (-0.35, 0.35, 1.0))),
}
TREE_IN = (15.0, 17.6); TRI_IN = (30.0, 32.4)

def pose_track(shot, t, S):
    """(state, moving): the frame's pose. moving = a transition (feet re-grounded and the ponytail re-laid)."""
    if shot in ("A", "B"): return anim.breathe(S["tadasana"], t), False
    if shot == "C":
        if t < TREE_IN[0]: return anim.breathe(S["tadasana"], t), False
        if t < TREE_IN[1]:
            u = (t - TREE_IN[0]) / (TREE_IN[1] - TREE_IN[0])
            st = anim.path([(0.0, S["tadasana"]), (0.40, S["tree_mid"]), (0.72, S["tree_arms_mid"]), (1.0, S["tree"])], u)
            return anim.breathe(st, t, 1.0 - 0.4 * u), True
        return anim.breathe(S["tree"], t, 0.6), False
    if shot == "D": return anim.breathe(S["warrior2"], t, 0.8), False
    if shot == "E":
        if t < TRI_IN[0]: return anim.breathe(S["warrior2"], t, 0.8), False
        if t < TRI_IN[1]:
            u = (t - TRI_IN[0]) / (TRI_IN[1] - TRI_IN[0])
            return anim.breathe(anim.path([(0.0, S["warrior2"]), (1.0, S["triangle_wide"])], u), t, 0.8 - 0.2 * u), True
        return anim.breathe(S["triangle_wide"], t, 0.6), False
    if shot == "F": return anim.breathe(S["downdog"], t, 0.35), False
    if shot == "G": return anim.breathe(S["anjali"], t, 1.0), False

def drift(t, k=1.0):
    return Vector((0.006 * math.sin(0.61 * t + 1.3) + 0.003 * math.sin(1.37 * t + 0.2),
                   0.004 * math.sin(0.47 * t + 2.1),
                   0.005 * math.sin(0.83 * t + 0.7) + 0.002 * math.sin(1.91 * t))) * k

def camera_at(shot, t):
    d = SHOTS[shot]; u = glide((t - d["t"][0]) / (d["t"][1] - d["t"][0]))
    if "orbit" in d:
        o = d["orbit"]; r = o["r"][0] + (o["r"][1] - o["r"][0]) * u; az = math.radians(o["az"][0] + (o["az"][1] - o["az"][0]) * u)
        h = o["h"][0] + (o["h"][1] - o["h"][0]) * u; tz = o["tz"][0] + (o["tz"][1] - o["tz"][0]) * u
        eye = Vector((o["c"][0] + r * math.sin(az), o["c"][1] - r * math.cos(az), h)); tgt = Vector((o["c"][0], o["c"][1], tz))
    else:
        eye = Vector(lerp(*d["eye"], u)); tgt = Vector(lerp(*d["target"], u))
    return eye + drift(t), tgt + drift(t + 3.0, 0.5)

# ------------------------------------------------------------------ setup
def scene_cam():
    sc = bpy.context.scene; cam = bpy.data.objects.get("FilmCam")
    if cam is None:
        cam = bpy.data.objects.new("FilmCam", bpy.data.cameras.new("FilmCam")); sc.collection.objects.link(cam)
    sc.camera = cam; cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36.0; cam.data.clip_start = 0.05
    return cam

def load_states():
    S = json.load(open(os.path.join(V, "poses.json")))
    dd = S["downdog"]; dd["rig_rot"] = [0.0, 0.0, math.radians(DOWNDOG_TURN)]
    dd["rig_loc"] = [dd["rig_loc"][0] + S.get("_downdog_dx", 0.0), dd["rig_loc"][1], dd["rig_loc"][2]]
    return S

def set_frame_state(shot, t, S, styled):
    st, moving = pose_track(shot, t, S)
    anim.apply(st)
    key = (shot, "move") if moving else (shot, "hold")
    if moving:
        anim.settle(True); anim.hair(True)
    else:
        anim.hair(styled.get("key") != key)          # full re-lay once per hold, then only the bound nape hair
    styled["key"] = key

def bone_world(name):
    r = bpy.data.objects["Rig"]; return r.matrix_world @ r.pose.bones[name].head

def render_shots(shots, preview=0):
    sc = bpy.context.scene; cam = scene_cam(); S = load_states(); anim.strip(); styled = {}
    if preview:
        sc.render.resolution_percentage = 50; sc.eevee.taa_render_samples = 2
    else:
        sc.eevee.taa_render_samples = FILM_SAMPLES
    for shot in shots:
        d = SHOTS[shot]; f0, f1 = int(round(d["t"][0] * FPS)), int(round(d["t"][1] * FPS))
        out_dir = os.path.join(V, "frames_preview" if preview else "frames", shot); os.makedirs(out_dir, exist_ok=True)
        step = preview or 1
        for f in range(f0, f1, step):
            path = os.path.join(out_dir, "%04d.png" % f)
            if os.path.exists(path): continue
            t = f / FPS; t0 = time.time()
            set_frame_state(shot, t, S, styled)
            eye, tgt = camera_at(shot, t)
            cam.location = eye; cam.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()
            cam.data.lens = d["lens"]; cam.data.dof.use_dof = True; cam.data.dof.aperture_fstop = d["fstop"]
            cam.data.dof.focus_distance = (bone_world(d["focus"]) - eye).length
            t1 = time.time()
            sc.render.filepath = path; bpy.ops.render.render(write_still=True)
            print("FRAME %s %04d pose %.1fs render %.1fs" % (shot, f, t1 - t0, time.time() - t1), flush=True)

if ARGS and ARGS[0] == "capture":
    states = anim.capture_all(KEYS, os.path.join(V, "poses.json"))
    # where the downward dog's hands and feet land once turned along the mat: centre it on the mat
    anim.strip(); S = json.load(open(os.path.join(V, "poses.json")))
    dd = S["downdog"]; dd["rig_rot"] = [0, 0, math.radians(DOWNDOG_TURN)]; anim.apply(dd)
    xs = [bone_world(n).x for n in ("wrist.L", "wrist.R", "finger3-3.L", "finger3-3.R", "foot.L", "foot.R", "toe1-1.L", "toe5-1.L") if n in bpy.data.objects["Rig"].pose.bones]
    S["_downdog_dx"] = MAT_X - (max(xs) + min(xs)) / 2
    print("DOWNDOG x span %.2f..%.2f shift %.3f" % (min(xs), max(xs), S["_downdog_dx"]))
    json.dump(S, open(os.path.join(V, "poses.json"), "w"))
elif ARGS and ARGS[0] == "render":
    shots = ARGS[1].split(","); preview = int(ARGS[ARGS.index("--preview") + 1]) if "--preview" in ARGS else 0
    render_shots(shots, preview)
