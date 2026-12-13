# Game Asset Builder — code-first 3D character skill

Build rigged, animated, game-ready 3D characters **from reference images, by
code only** — no Blender required, no GPU required, runs on weak machines.
An AI agent (or a human) drives it: analyze multi-view references, author a
joint/palette spec, generate anatomy-layered geometry, skin it to a bone
hierarchy, prove motion, validate, export GLB.

> هدف المشروع: تخلي الذكاء الاصطناعي يصنع أصول ألعاب احترافية بالكود بس —
> من غير Blender ومن غير كارت شاشة قوي — عشان الأجهزة الضعيفة تقدر تبني
> شخصيات كاملة: تشريح، لبس، دروع، شعر بيتحرك، وعظام بتحرك الجسم.

## Quick start

```bash
pip install -e .[glb,skin]        # or: pip install numpy Pillow opencv-python-headless trimesh pygltflib

# 1. analyze a reference image (mask, palette per band, silhouette rows)
python scripts/analyze_image.py input/front.png --out specs/hero_analysis.json

# 2. author specs/<character>.json from the analysis (joints in meters,
#    Y-up, +Z facing; see specs/hero_replica.json as the worked example)

# 3. build geometry -> OBJ + GLB + parts_manifest.json + assumptions.json
python scripts/build_character.py specs/hero_replica.json

# 4. render QA previews + silhouette compare vs the reference
python scripts/render_preview.py specs/hero_replica.json \
    --source input/front_fullbody.png \
    --analysis specs/hero_analysis.json --visible-bottom-m 0.0

# 5. code-only skinning (21-bone humanoid, GLB skin via pygltflib)
python scripts/skin_export.py specs/hero_neutral.json

# 6. validation gates (mesh / rig / export) -> build_report.json
python scripts/validate_build.py output/<Character>/<Character>.glb --spec specs/<character>.json
```

Interactive viewer (three.js, local): serve `examples/viewer/` with any
static server (e.g. `python -m http.server 8765`) and open `viewer.html` —
orbit/zoom, front/side/back views, wireframe, wind slider (hair + headband
cloth secondary motion), procedural walk cycle on pivot rigs, skinned model
option, and pose tests via `window.__forge`. Example GLBs are prebuilt in
`examples/viewer/`; pure-Python builds regenerate everything under `output/`.

## How it works

1. **Intake** — multi-view references (front/side/back/3-4/face), generated
   with Google Flow (Nano Banana image editing: upload the source as an
   ingredient, chain front→side→back for identity consistency) when missing.
   Two supported modes: agent-operated Flow account, or prompt hand-off.
2. **Analysis** — GrabCut/alpha mask, k-means palette per vertical band,
   silhouette rows; the agent reads landmarks from the views.
3. **Geometry core** (`scripts/asset_lib.py`) — elliptical lofts with
   localized muscle bulges (`angle_bulges`) and off-axis section centers,
   Catmull-Clark subdivided hard-surface boxes, extrusions, wrinkle
   displacement. Anatomy: pecs/abs/lats, biceps/triceps, quads/hamstrings,
   calf heads, rule-of-thirds face stack, hair clumps + strand field.
4. **Detail scatter** — rivets, stitch rows, eyelets, tread, MOLLE webbing,
   segmented plates, segmented cloth tails — 1000± parts at *standard*
   quality, gated by quality profiles in `config/quality_profiles.json`.
5. **Rig** — pivot-segmented parts (GLB node per joint) for viewers/Unity
   generic rigs, plus true GLB **skinning** (`skin_export.py`): distance-
   blended weights for body parts, rigid weights for armor/gear.
6. **Animation** — procedural walk cycle + secondary motion (hair sway,
   bandana wave, pouch bounce) in the viewer; clip metadata contract in
   `animation/clips.json`. Baked glTF animation channels are next.
7. **Validation** — `validate_build.py` gates: watertight fraction, bounds
   vs spec, pivot/skin presence, manifest consistency. Every build emits
   `parts_manifest.json` (category/parent-bone/deformation/confidence per
   part) and `assumptions.json` (inferred vs observed — never silent).

## Layout

```
SKILL.md                  the agent skill (workflow, rules, limitations)
scripts/                  analyze_image, asset_lib, build_character,
                          render_preview, skin_export, validate_build
specs/                    worked character specs (replica/neutral/commando/zombie)
schemas/                  character + part JSON schemas
config/                   quality_profiles.json, humanoid_rig.json
animation/                clip metadata contract
references/               research (prior art, real-asset inspections), QA log
output/                   generated builds (gitignored)
```

## Status (honest)

| Capability | State |
|---|---|
| Multi-view intake + Flow generation (Nano Banana editing) | ✅ working |
| Anatomical loft body + gear + weapon (1000± parts) | ✅ working |
| Pivot rig + viewer walk/secondary motion | ✅ working |
| GLB skinning (21 bones, distance weights, pygltflib) | ✅ working (bind-pose verified) |
| Validation gates + manifest/assumptions reports | ✅ working |
| Procedural PBR texture maps | 🔶 planned (geometry-only detail today) |
| Baked glTF animation clips | 🔶 planned (procedural viewer playback today) |
| Quadruped/creature rig templates | 🔶 planned (humanoid today) |
| Blender headless backend | 🔶 optional reference only — never required |

## Prior art studied

SMPL-style parametric bodies (2026-human-body-generator), basemeshweb
(lathe base-mesh generator, live export inspected), MakeHuman/MB-Lab
concepts, Poly Haven CC0 asset inspection (5-mesh + texture-set pattern),
Thomas Potter / Grant Abbitt / Vertex Arcade sculpting-retopo workflows,
and the Character Forge specification kit that this skill's contracts
(hierarchy, evidence labels, quality gates) were merged from.

## License

MIT — see `LICENSE`. Generated example assets in `output/` are gitignored;
regenerate them from `specs/` anytime.
