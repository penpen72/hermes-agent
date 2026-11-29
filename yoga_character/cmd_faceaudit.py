SAMPLES = 48
FAST = True          # hide the heavy scalp/bun strands (the dark cap mesh shows instead): renders several times faster
import importlib, bpy, mathutils, mhpose, mhlib
V = mathutils.Vector
heavy = [bpy.data.objects[n] for n in ("ScalpHair", "BunStrands", "Flyaways") if n in bpy.data.objects]
for o in heavy: o.hide_render = FAST
sc = bpy.context.scene; sc.render.use_persistent_data = True
mhpose.POSES["tadasana"]()
r = bpy.data.objects["Rig"]
ez, ey = mhlib.eye_level(bpy.data.objects["Body"]); ezw = ez + r.location.z
c = V((0, ey, ezw - 0.035)); D = 2.2; K = D / 0.55           # long lens from 2.2 m: no close-up distortion
mhlib.shot("@@WS@@/fa_front.png", c, D, 0, 0, res=(720, 800), lens=85 * K, samples=SAMPLES)
mhlib.shot("@@WS@@/fa_34.png", c, D, 35, 0, res=(720, 800), lens=85 * K, samples=SAMPLES)
mhlib.shot("@@WS@@/fa_eyes.png", V((0, ey, ezw)), D, 0, 0, res=(900, 380), lens=85 * D / 0.30, samples=SAMPLES)
mhlib.shot("@@WS@@/fa_mouth.png", V((0, ey, ezw - 0.07)), D, 15, 0, res=(700, 480), lens=85 * D / 0.30, samples=SAMPLES)
sc.render.use_persistent_data = False
for o in heavy: o.hide_render = False
mhpose.reset(); mhpose.ground()
print("ok")
