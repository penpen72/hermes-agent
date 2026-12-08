# Yoga studio film (60 s)

A one-minute film of the character flowing through mountain → tree → warrior II → triangle → downward dog →
prayer hands. It is set in a minimalist studio with low morning sun, uses moving cinematic cameras, an original
synthesised score and minimal captions in Traditional Chinese. Output: 1920×1080, 24 fps, 2.39:1 letterbox, H.264 + AAC.

## Pipeline

Run these from `yoga_character/film`. Blender 4.0 with this repository's `py312` numpy (see `setup_env.sh`), ffmpeg,
and Python 3 with numpy and Pillow are needed. Outputs go to `out/` (git-ignored).

```sh
python3 fetch_assets.py                                   # Poly Haven CC0 assets + Noto TC fonts -> assets/
python3 music.py out/music.wav                            # the score
xvfb-run -a blender -b ../character_yoga.blend --python studio.py          # -> out/studio.blend
xvfb-run -a blender -b out/studio.blend --python film.py -- capture         # key poses -> out/poses.json
xvfb-run -a blender -b out/studio.blend --python film.py -- render A,B,C,D &
xvfb-run -a blender -b out/studio.blend --python film.py -- render E,F,G   # -> out/frames/<shot>/<frame>.png
python3 compose.py out/yoga_studio_film.mp4               # edit, grade, captions, music
```

`film.py -- render <shots> --preview 6` renders every 6th frame at half size with 2 samples, for checking motion
and framing in a few minutes. Renders resume: frames that already exist are skipped.

## Files

| File | Role |
|---|---|
| `music.py` | 60 s ambient score at 64 BPM, in eight 7.5 s sections (one chord each). It layers singing-bowl strikes, a warm detuned pad that swells like a breath, a soft felt-piano motif, a sub drone and a high shimmer in the middle, all through a synthetic stereo hall reverb. |
| `studio.py` | The room: oak floor, plaster walls, three tall windows with a 15° morning sun, an oak slat wall, a bench and plants, and a sage mat. The world shows the HDRI through the windows and gives soft ambient light elsewhere. EEVEE is set to 6 samples with hard shadows. |
| `anim.py` | Captures a pose built by `mhpose` (IK and constraints) as plain per-bone local transforms, then slerps between captured poses, adds breathing, and re-lays the ponytail and nape hair. It also holds the film's extra key poses: halfway into tree, arms passing the face, prayer hands, and a triangle that keeps warrior II's stance so the feet do not slide. |
| `film.py` | The seven shots: their timing, camera moves (dolly, orbit, truck, crane, slight float, focus on a bone) and pose tracks, plus the render loop. |
| `typo.py`, `overlay.py` | Captions in Noto Sans/Serif TC and Inter. Each character takes its glyph from the fontsource subset that covers it. Also the letterbox, grade, vignette and grain. |
| `compose.py` | Cuts, one-second dissolves and fades from black, then captions, and pipes the frames to ffmpeg with the music. |

## Edit (seconds)

| Time | Shot | Pose | Camera |
|---|---|---|---|
| 0–3.6 | — | title on black: 晨光瑜伽 / MORNING FLOW | — |
| 3.6–9.5 | A | mountain, breathing | wide 24 mm, slow push in |
| 9.5–15 | B | 01 山式 | 50 mm medium, push in |
| 15–23.5 | C | into 02 樹式 (knee up, hands at heart, arms rise) | low orbit against the windows |
| 22.5–30 | D | 03 戰士二式 | frontal truck, 40 mm |
| 30–38.5 | E | into 04 三角式 (feet stay planted) | low front-left, 30 mm |
| 37.5–46.5 | F | 05 下犬式 | floor-level side track |
| 45.5–53.5 | G | prayer hands | crane up and back, fade out |
| 53–59 | — | 呼吸，回到當下 / BREATHE · BE PRESENT | — |

Pose changes land on the score's chord changes, at 15, 22.5, 30, 37.5 and 45 s.
