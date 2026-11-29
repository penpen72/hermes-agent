"""Regenerate everything derived from the reference photo (the photo itself is not stored in git).

Put the reference image at ./ref.jpg (the original is 1048x1562, full body, face around x 420-640, y 60-340), then:
    uv run --with pillow --with numpy --with scipy python prepare_reference.py
Writes: ref_delit.png (face de-lit), ref_detail.png (high-pass face detail used on the skin),
        ref_face_crop.png + face_ref.json (MediaPipe 478 face landmarks), det_ref.json (MediaPipe 33 body landmarks).
The crop boxes below are for the original reference; adjust them for another photo.
"""
import os, subprocess
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
WS = os.path.dirname(os.path.abspath(__file__)); P = lambda f: os.path.join(WS, f)
FACE_BOX = (430, 150, 620, 330)          # x0, y0, x1, y1 region that gets de-lit
CROP_BOX = (385, 60, 665, 340)           # square around the head for the face landmarker

im = np.asarray(Image.open(P("ref.jpg")).convert("RGB"), float) / 255
lin = im ** 2.2
L = lin @ np.array([0.2126, 0.7152, 0.0722])
low = gaussian_filter(L, 14) + 1e-4
x0, y0, x1, y1 = FACE_BOX
ref_L = np.median(L[y0 + 75:y0 + 95, x0 + 40:x0 + 150])     # cheek level
delit = np.clip(lin * (ref_L / low)[..., None], 0, 1) ** (1 / 2.2)
out = im.copy(); out[y0:y1, x0:x1] = delit[y0:y1, x0:x1]
Image.fromarray((out * 255).astype(np.uint8)).save(P("ref_delit.png"))

lin = out ** 2.2
blur = np.stack([gaussian_filter(lin[..., c], 10) for c in range(3)], -1)
detail = np.clip(lin / np.maximum(blur, 1e-3), 0, 2) / 2              # 0.5 = no change
Image.fromarray((detail ** (1 / 2.2) * 255).astype(np.uint8)).save(P("ref_detail.png"))

Image.open(P("ref.jpg")).convert("RGB").crop(CROP_BOX).resize((840, 840), Image.LANCZOS).save(P("ref_face_crop.png"))
py = P("mpenv/.venv/bin/python")
subprocess.run([py, P("mpenv/face_detect.py"), P("face_ref.json"), P("ref_face_crop.png")], check=True)
subprocess.run([py, P("mpenv/detect.py"), P("det_ref.json"), P("ref.jpg")], check=True)
print("reference data regenerated")
