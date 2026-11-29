TAG = "q"
FAST = False         # True hides the heavy scalp/bun strands for quick looks
import importlib, bpy, mathutils, mhpose, mhlib
V = mathutils.Vector
heavy = [bpy.data.objects[n] for n in ("ScalpHair", "BunStrands", "Flyaways") if n in bpy.data.objects]
for o in heavy: o.hide_render = FAST
mhpose.POSES["tadasana"]()
r = bpy.data.objects["Rig"]
ez, ey = mhlib.eye_level(bpy.data.objects["Body"]); ezw = ez + r.location.z
c = V((0, ey, ezw - 0.035)); D = 2.2
sc = bpy.context.scene; sc.render.use_persistent_data = True
for name, ang in (("", 0), ("_34", 35)):
    mhlib.shot("@@WS@@/fa_%s%s.png" % (TAG, name), c, D, ang, 0, res=(600, 680), lens=85 * D / 0.62, samples=40)
sc.render.use_persistent_data = False
# skin tone as rendered (front view): compare with the reference photo (cheek ~ (205,172,152), chin ~ (204,170,150))
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils.bvhtree import BVHTree
import bmesh
mhlib.shot("@@WS@@/fa_tone.png", c, D, 0, 0, res=(300, 340), lens=85 * D / 0.62, samples=24)
img = bpy.data.images.load("@@WS@@/fa_tone.png", check_existing=False); img.colorspace_settings.name = "Non-Color"
px = np.array(img.pixels[:]).reshape(340, 300, 4)[..., :3] * 255
body = bpy.data.objects["Body"]; dg = bpy.context.evaluated_depsgraph_get(); be = body.evaluated_get(dg); me = be.to_mesh()
bm = bmesh.new(); bm.from_mesh(me); bm.transform(be.matrix_world); tree = BVHTree.FromBMesh(bm); bm.free(); be.to_mesh_clear()
def tone(x, dz):
    h = tree.ray_cast(V((x, -1.0, ezw + dz)), V((0, 1, 0)))
    q = world_to_camera_view(sc, sc.camera, h[0]); X, Y = int(q.x * 300), int(q.y * 340)
    return px[Y - 3:Y + 4, X - 3:X + 4].reshape(-1, 3).mean(0).round(0)
print("tone cheekL", tone(0.038, -0.04), "cheekR", tone(-0.038, -0.04), "forehead", tone(0.0, 0.035), "chin", tone(0.0, -0.105), "neck", tone(0.0, -0.17))
for o in heavy: o.hide_render = False
mhpose.reset(); mhpose.ground()
print("ok")
