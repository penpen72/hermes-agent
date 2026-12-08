"""Download the film's third-party assets into film/assets (git-ignored).

Poly Haven (CC0): oak laminate floor, an outdoor HDRI seen through the windows, two potted plants and a vase.
Fontsource (SIL OFL): Noto Sans TC and Noto Serif TC, used for the captions. Inter (OFL) comes from the system
fonts (fc-match "Inter").
"""
import json, os, subprocess, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
PH = os.path.join(HERE, "assets", "polyhaven"); FONTS = os.path.join(HERE, "assets", "fonts")
TEXTURES = {"laminate_floor_02": ("Diffuse", "nor_gl", "Rough")}
HDRI = "green_sanctuary"
MODELS = ("potted_plant_02", "potted_plant_04", "ceramic_vase_03")
FONT_PKGS = ("noto-sans-tc", "noto-serif-tc")
FONT_VERSION = "5.3.2"

def get(url, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if not os.path.exists(out):
        subprocess.run(["curl", "-sSfL", "--max-time", "600", "-o", out, url], check=True)
    return out

def files(aid): return json.load(open(get("https://api.polyhaven.com/files/" + aid, os.path.join(PH, aid + ".json"))))

def main():
    for aid, maps in TEXTURES.items():
        f = files(aid)
        for key in maps:
            u = f[key]["2k"]["jpg"]["url"]; get(u, os.path.join(PH, aid, os.path.basename(u)))
    u = files(HDRI)["hdri"]["2k"]["hdr"]["url"]; get(u, os.path.join(PH, "hdri", os.path.basename(u)))
    for aid in MODELS:
        g = files(aid)["gltf"]["1k"]["gltf"]; get(g["url"], os.path.join(PH, aid, os.path.basename(g["url"])))
        for rel, inc in g.get("include", {}).items(): get(inc["url"], os.path.join(PH, aid, rel))
    for pkg in FONT_PKGS:
        tgz = get("https://registry.npmjs.org/@fontsource/%s/-/%s-%s.tgz" % (pkg, pkg, FONT_VERSION),
                  os.path.join(FONTS, pkg + ".tgz"))
        dst = os.path.join(FONTS, pkg)
        if not os.path.isdir(os.path.join(dst, "package")):
            with tarfile.open(tgz) as t:
                t.extractall(dst, members=[m for m in t.getmembers() if m.name.endswith((".css", ".woff")) or m.isdir()],
                             filter="data")
    print("assets in", os.path.join(HERE, "assets"))

if __name__ == "__main__":
    main()
