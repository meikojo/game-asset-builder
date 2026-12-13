---
name: Game Asset Builder (Image/Procedural → Game-Ready 3D)
description: Build Blender-quality stylized game assets (characters, weapons, props) from a reference image or a written spec, by code. Use when the user gives an image and wants a usable game model, asks for procedural/Blender-style modeling in code, image-to-3D, or a new hero/enemy/boss character for ZombieStorm. Covers image analysis, parametric loft/subdiv/bevel construction, OBJ/GLB export, render-QA iteration, and Unity integration.
---

# Game Asset Builder — image/spec → game-ready 3D by code

Proven pipeline (built & tested 2026-12-13 on `hero_portrait.png` → stylized
commando, 70 parts, ~12.6k tris, 68/70 parts watertight in GLB; see
`references/qa-log.md`). The agent reads the reference image visually
(multimodal), derives measurements with `scripts/analyze_image.py`, authors a
joint/palette spec, builds geometry with `scripts/asset_lib.py` +
`scripts/build_character.py`, renders previews, and iterates until the
silhouette/composition matches. This mirrors a Blender artist's
blockout → sculpt → detail → export order, in deterministic code.

## Choose the route first (decision table)

| Route | When | Needs | Output quality | Rig/animation |
|---|---|---|---|---|
| **A. Procedural code (default)** | Stylized low-poly game, weak/no GPU, many variants, must work offline | Python + numpy/cv2/PIL (present) | Clean stylized parts, palette-accurate, controllable | Pivot-hierarchy parts (this project's `HeroBuilder.Limbs` pattern) |
| **B. Blender headless (`bpy`)** | Reference/optional only — **project direction (2026-12-13): the skill must do Blender-class work WITHOUT Blender**, for weak devices that can't run it. Use Blender docs/techniques as knowledge source; do not require the app | Blender installed (not on this machine) | Best sculpt fidelity | Skinned Humanoid FBX |
| **C. Cloud AI image-to-3D** | Static showcase asset, maximum photo fidelity from one image | Internet + the service (Hunyuan3D Studio web, Tripo, Meshy, Rodin); browser login may be required | High detail/texture, **dirty topology, no rig** — needs cleanup (decimate/retopo/UV) before shipping | None until retopo+rig |
| **D. Local AI image-to-3D** | Only with a real NVIDIA GPU | Hunyuan3D-2: ~6 GB VRAM shape, ~16 GB shape+paint. TRELLIS: ≥16 GB NVIDIA, Linux-first. **Intel HD 520 (this machine) cannot run C/D-class local models** — do not attempt; use A (or C in browser) | — | — |

Never promise "photo-real Blender sculpt from one cropped AI portrait by
code". Single-image depth is ambiguous and AI portraits are
perspective-distorted. Route A delivers a **stylized game character that
matches composition, palette and silhouette** — that is the honest target.

## Workflow (Route A)

1. **Analyze the image**
   ```bash
   python scripts/analyze_image.py <image.png> --out specs/<name>_analysis.json
   ```
   GrabCut/alpha mask → bbox, per-band palette (k-means), silhouette rows.
   View the source image AND `<name>_mask.png`. Note: cropped at
   thighs/head? perspective distortion? occluded hands/weapon?
2. **Author the spec** (`specs/*.json`, copy `hero_commando.json`): joints in
   meters (Y up, +Z facing viewer, his-right = −X), build (muscle/bulk),
   palette picked from analysis bands + visual reading, rifle/props anchors.
   Rules: head ≈ 1/7.5 of height realistic, 1/6–1/6.5 heroic-stylized;
   shoulders ≈ 2.6–3 head-widths (muscular); pelvis at ~52% height; if the
   image crops the legs, complete them from standard anatomy and **say so**.
3. **Build**
   ```bash
   python scripts/build_character.py specs/<name>.json
   ```
   → `output/<Name>/<Name>.obj/.mtl` always; `.glb` if `trimesh` installed
   (`python -m pip install trimesh --break-system-packages` on this uv env).
4. **Render + compare**
   ```bash
   python scripts/render_preview.py specs/<name>.json --source <image.png> \
       --analysis specs/<name>_analysis.json --visible-bottom-m <est. Y at image bottom>
   ```
   Outputs front/3-4/side renders, `<Name>_compare.png`
   (source | render | overlay: green match / red extra / blue missing) and
   `<Name>_metrics.json` (front silhouette IoU over the visible band only).
   `visible-bottom-m`: world Y where the source crop ends (e.g. 0.42 ≈ knees
   for a mid-thigh crop) — IoU is meaningless without it.
5. **Iterate** (the training loop — expect 3–6 rounds): fix in this order —
   silhouette blockers (wrong-size parts, cap-pole cones, inverted normals) →
   proportions (head size, shoulder width, arm thickness) → pose (elbow/wrist
   to weapon grips) → gear placement (plates must sit *outside* the vest
   shell surface) → palette. Re-render after each change; keep rounds in
   `references/qa-log.md` style notes in the spec folder.
6. **Validate the export**: reload the GLB/OBJ (trimesh), report part count,
   triangles, watertight fraction, bounds. Budgets: hero 10–20k tris,
   enemy 5–10k, weapon 1–3k, prop 0.3–3k.
7. **Integrate into Unity** (this project): copy `.obj/.mtl` to
   `Assets/Resources/Generated/<Name>/` (native Unity import today).
   `.glb` import needs the `com.unity.cloud.gltfast` package — **not** in
   `Packages/manifest.json` as of 2026-12-13; add it before relying on GLB.
   For *animated* characters prefer Route B (skinned FBX + Humanoid) or
   rebuild the part hierarchy as pivots like `HeroBuilder.BuildProcedural`
   (`LeftArm`/`RightArm`/… pivots animated by controller code). Normalize
   height/grounding with the bounds pattern in `HeroBuilder.NormalizeModel`.

## Construction rules (what makes it read as "Blender-made", not primitives)

- **Lofted bodies, never bare primitives**: elliptical cross-sections swept
  along joint paths with parallel-transport frames; radius profiles with
  muscle bulges (biceps/thigh high, forearm mid, calf upper-third).
  UV seam = wrapped index (watertight), caps = real triangle fans.
  `cap_extend` small (0.08–0.25) on torso/vest ends — a long cap pole reads
  as a spike/cone through the collar. This was the #1 defect in QA rounds.
- **Hard surface = subdivided box**: gridded cube (verts welded) +
  Catmull-Clark 1 level = Blender cube+bevel workflow (`bevel_box`).
  Unwelded per-face grids and per-quad normal flips cause crumpled plates.
- **Shells sit outside the body**: vest/plates/bandana radii must exceed the
  body surface at that station (plates at chest front z ≈ torso rz + plate
  half-depth). Buried detail = invisible detail.
- **Intersecting tubes need profile-following radii**: a straight strap tube
  around a bulged tapered arm sheds sawtooth spikes where surfaces cross.
  Either loft the strap along the arm's own radius profile (+6%) or omit it.
- **Normals outward or it renders black**: verify with a front-vertex normal
  dot (+Z) probe before judging colors/materials.
- **Palette from the image, zones by anatomy, not by pixel projection**:
  assign colors per body zone (skin/hair/gear/gun), lightened slightly —
  2D shading in the source is baked lighting, not albedo.
- **Emissive cores** are separate parts/materials (plasma cells, visors) so
  bloom in URP picks them up; keep preview-renderer emissive modest or it
  clips to white in QA renders only.

## Phase 2 — replica fidelity, rigging, creatures (added 2026-12-13)

Route A v1 proved end-to-end generation. Phase 2 targets **"طبق الأصل"**
(replica of the reference) + rigged animation. Honest constraint: one image
cannot determine the unseen side — replica fidelity requires multi-view
references. The skill now asks for them explicitly instead of guessing.

### Intake protocol — what to request from the user (checked list)

Ask for, in priority order (whatever exists; generate the rest via Flow):
1. Full-body **front** in neutral/A-pose, uncropped, plain background.
2. Full-body **side** (profile) — this is what fixes depth (chest depth,
   rifle length, hunch) that a front view cannot.
3. Full-body **back** — vest/hair/bandana tails details live here.
4. **3/4 view** + **face close-up** (expression, brows, ears, hairline).
5. **Hands/weapon close-ups** if the prop matters (grip, panel lines).
6. For creatures/monsters: same views + a species note (limb count,
   tail/wings) and scale reference (height in meters or vs human).

Tell the user exactly which of these are missing. If they have none, use
the Flow workflow below. If images are cropped/perspective-warped (typical
AI portraits), say which measurements will be estimated from anatomy.

### Flow generation workflow (when references are missing)

Google Flow (user's logged-in Brave; worked for this project 2026-12-10 —
see AGENT_CONTEXT §3) is the default missing-image generator. **Two
supported methods — always offer the user the choice, never force one:**
- **Method 1 (agent-operated, preferred):** user is logged into Flow in
  Brave; agent generates/downloads directly (saves user time and
  prompt-error round-trips).
- **Method 2 (prompt hand-off):** agent gives the user ready-to-paste
  prompts (one consistency block + one line per missing view); user
  generates in their own Flow session and drops the images in.
Login is always the user's own action via browser handoff — never ask
for credentials. Check `tools.browse.status` shows Brave connected first.

Verified Flow/Nano Banana facts (DeepMind model page + live UI,
2026-12-13): Nano Banana 3 = precise generation **and editing** with
native 2K; Nano Banana 2.1 adds mask editing + subject consistency.
In Flow, editing = upload the source as an **ingredient**
(Add ingredients → Upload media → copy the file into the approved Temp
folder first; the upload tool only accepts paths inside its file roots)
then prompt the transformation ("Transform the uploaded character into
a full-body side profile view, keep the exact same man…"). Ingredient
selection: click the asset option, then "Add to prompt". Settings:
Image mode, 9:16, model family Nano Banana 3, x2 gives two variants.
Chain views for consistency: side/back ingredients should be the
**generated front full-body** asset, not the original crop.
Download hi-res by fetching the page image with
`=s512-rw`→`=s2048-rw` + anchor download (lands in `D:\`), convert
webp→png under `Assets/Resources/Art/<Char>/refs/`, then
`analyze_image.py` each view; author joints by cross-checking front
(widths) against side (depths/z).

### Replica measurement method

- Front view → x/y landmarks (joint u,v), widths per row.
- Side view → z depth per landmark (chest/belly/back, knee offset, weapon
  angle in the sagittal plane).
- Average left/right rows for symmetry; keep deliberate asymmetries
  (rifle side, bandana tails) from the 3/4 view.
- Palette per body zone from the closest view (face/hands from close-up).

### Detail pass (implemented in builder v2)

- Segmented limbs (upper/fore/hand; thigh/shin/boot) with **rig pivots**
  per joint (GLB node origin = joint; OBJ stays world-baked).
- Fingers: 4 curled tapered lofts + thumb per hand (`detail.fingers`).
- Face: mouth line, trapezius slopes, brows/eyes/nose/ears.
- Gear: abdomen plate, MOLLE straps, knee pads, elbow pads.
- Weapon: curved segmented magazine, panel lines, rail slots, trigger
  guard arc, receiver screws, muzzle prongs + glow core, charging handle
  (`detail.weapon_detail`; `weapon.enabled=false` for unarmed/rig tests).
- Viewer (`output/HeroCommando_Per/viewer.html`) builds the pivot
  hierarchy and plays a walk cycle — proof the rig swings correctly.

### Rigging — current state and next steps

- **Now:** pivot-segmented parts. GLB nodes rotate at joints; viewer
  attaches children (forearm→upper, hand→forearm, shin→thigh, boot→shin)
  and plays a walk cycle (verified in viewer, Phase 2). In Unity, the
  same pivot scheme maps to `HeroBuilder.Limbs`-style dummy pivots
  animated by code.
- **Next (code-only, NO Blender — project direction):** true GLB
  skinning written by the pipeline itself (JOINTS_0/WEIGHTS_0 +
  inverseBindMatrices + joint hierarchy, e.g. via pygltflib or a manual
  GLB writer): rigid per-segment weights first, then smooth blends at
  elbow/knee/shoulder stations. Target: importable Generic/Humanoid
  avatar in Unity via glTFast with retargeted Idle/Run clips.
- Blender (Route B) remains a knowledge reference only; the deliverable
  pipeline must not depend on it (weak-device constraint).

### Creatures / monsters

The joint-spec approach generalizes: author a **skeleton template**
(humanoid done; quadruped, beast-with-tail, winged next) as named joints +
segment radii, reuse `seg_limb`/loft/bevel machinery. Builder still assumes
a humanoid head/torso layout — a quadruped needs its own part builder
(body loft along spine, 4 leg chains, head/muzzle, tail/wings as lofts).
State this openly when a creature request arrives; build the template
from the creature's multi-view refs, starting with silhouette + spine.

### Browser & video research (capability notes)

- In-app browser: Bing Videos search works and returns real tutorial
  titles/channels (used 2026-12-13; see research.md). Direct YouTube
  pages crash the in-app browser on this machine (`page_crashed`) —
  research via Bing snippets/thumbnails, and open videos only in Brave.
- Brave (`tools.browse`): connected with the user's logins (Flow, itch) —
  use it for Flow generation and account-gated pages; heavy pages can
  stall, close/retry once.
- Tutorials found worth working through (research.md §curriculum):
  Grant Abbitt low-poly workflow, Vertex Arcade stylized retopology,
  Proj Prod Blender complete retopology, lacruzo/Blender Ustad stylized
  characters, hard-surface bevel/weighted-normal primers, Hunyuan-vs-Tripo
  game-ready comparison.

### Anatomy detail (Phase 2.2 — beyond blockout divisions)

Studied prior code-only body generators (2026-human-body-generator,
basemeshweb — see research.md) and encoded their techniques:
- `loft()` now supports **localized circumferential muscle bulges**
  (`angle_bulges`: gaussian around a section angle) and **section-center
  offsets** (`center_offsets`) — pectorals/abs/lats on the torso,
  biceps-front/triceps-back, quad/vastus/hamstring, calf-behind-axis.
  A uniform tube + radius bulge alone reads as inflatable; localized
  bulges off-axis read as muscle groups.
- **Face stack by rule-of-thirds landmarks** (chin/mouth/nose-base/
  eye-line/brow/hairline): nose bridge+tip+base, cheekbones, brow
  ridge, jaw, chin, upper/lower lips — subtle same-skin masses, shading
  defines them. Multi-layer eyes + ARKit-style channels are next steps.
- **Anatomical face mode** (`detail.face="anatomical"`, proven on the
  from-scratch `scout_new.json` character): layered eyes (lid shells,
  sclera sphere, limbal disc, domed iris, pupil, catchlight, lash line,
  caruncle), sculpted nose (bridge/tip/alars/nostrils/columella/sill),
  complete mouth (dark cavity, individual upper/lower tooth boxes,
  tongue, cupid-bow upper lip + fuller lower lip tubes, gated by
  `detail.mouth_open`), detailed ears (helix tube + lobe + inner
  cartilage), nasolabial folds, brow masses with hair spikes, and
  head-loft angle bulges (cheekbones/brow/jaw angles). Verified by
  viewer face close-up shoot.
- **Hair clumps**: tapered swept tufts over the crown (chunky stylized
  strands, MLBB-like silhouettes) over a profile-following shell.
- **Cloth wrinkles**: deterministic sine displacement along normals on
  pants/vest shells (CAPE-style garment irregularity, ~1–2 mm).
- Layered accessory offsets (skin < hair < bandana) and profile-
  following straps/rings (thigh strap, shoulder ring) — never place two
  shells within ~2% radius of each other.

### Character Forge spec merge (Phase 2.4, user-provided kit)

The user supplied a full engineering spec (`CHARACTER_FORGE_SKILL_SPEC_EN.md`
+ visual boards: pipeline, skill map, breakdown, exploded modular map, and
10 additional reference images — hero turnaround sheets, PBR atlas panels,
topology deformation zones, facial-expression boards, modular soldier
exploded sets, mask/armor concepts). Merged into this skill (ideas and
contracts only — kit images are **not** redistributed in this repo):
- **Hierarchy/naming** (spec §1): RIG/BODY/CLOTHING/ARMOR/GEAR/HAIR/FACE/
  WEAPONS/SOCKETS layers — emitted per-build as `parts_manifest.json`
  (category, parent_bone, deformation, replaceable, confidence).
- **Evidence labels** (§3.4): observed / cross_verified / inferred /
  unknown / user_confirmed — generated `assumptions.json` per build;
  never silently invent hidden geometry.
- **Quality profiles** (§11.3): `config/quality_profiles.json`
  (draft/standard/high) wired into strand counts + micro-scatter gating
  via spec `quality`.
- **Validation gates** (§15): `scripts/validate_build.py` →
  `build_report.json` (mesh counts/watertight, pivot+skin presence,
  bounds vs spec, manifest consistency).
- **Rig contract** (§6): `config/humanoid_rig.json` (21 bones) +
  `scripts/skin_export.py` (code-only GLB skinning, distance-blend
  weights for body, rigid for armor/gear — verified by bending bones
  in the viewer). Animation clips contract: `animation/clips.json`.
- **Reference boards as intake templates**: the KAIRO turnaround sheet
  (front/3-4/back + exploded parts + weapon callouts) is the gold
  standard our Flow-generated hero refs now follow.
- **Publishable layout**: `README.md`, `LICENSE` (MIT), `pyproject.toml`,
  `schemas/`, `.gitignore` — this folder is now the GitHub repo root
  candidate; `output/` is gitignored and regenerable from `specs/`.

### Sculpt-fit pass (Phase 2.5 — sculpt on the reference, dense subdivisions)

`scripts/sculpt_fit.py` densifies body/clothing parts (midpoint subdivision
×16 per 2 iterations, ×64 at 3) and deforms each height band so the
cross-section matches the measured front/side silhouette widths from
`analyze_image.py` outputs (per-part fractions account for arms-in-silhouette
at torso bands and hair at head bands; factors are smoothed over bands).
Micro fiber displacement finishes the surface. Verified: hero_forge at
iters=2 → 149,908 tris; iters=3 → 513,172 tris / 861 meshes / 9.2 MB.
Use iters=2 for previews, iters=3+ for sculpt showcases; game shipping
still wants the standard-density build + textures (see PH comparison).

## Blender route notes (Route B, when Blender is available)

Use `bpy` headless equivalent ops: bevel modifier (segments 2–3, weight by
angle), subdivision surface (levels 1–2 viewport / 2 render), weighted
normal modifier, decimate for LODs, smooth-by-angle. Gotchas: operators
need correct context/active object; apply modifiers via depsgraph copy, not
polling `bpy.ops.object.modifier_apply` in background mode on some versions;
verify operator/property names against the installed Blender's API docs
(Blender 5.x docs: docs.blender.org) — do not trust memorized API.
Export FBX (Blender forward −Y, up +Z → Unity handles conversion; keep
"apply transform" on, bake space transform off only if the rig demands it).

## Cloud AI route notes (Route C)

Hunyuan3D-2 / TRELLIS / Tripo / Meshy / Rodin produce a textured mesh in
minutes from one image, but results are **static, triangulated, non-rigged**
with baked shading that fights URP relighting. Budget a cleanup pass:
decimate to budget, retopo or accept stylized look, re-UV/atlas, then Route B
for rigging if the character must animate. Request multi-view
(front/side/back) references from the user when fidelity matters — single
view hallucinates the back.

## Known limitations (Route A v1, honest list)

- Arms are smooth bent lofts: no elbow crease, deltoid/body blend is
  intersection-based (fine stylized, visible in close-up).
- Face = sculpted inserts (eyes/brows/nose/ears), not a sculpted facial
  topology; reads at game camera distance, not portrait distance.
- Hair is a flattened dome + crown spikes; bandana/goggles shells are open
  lofts (2 of 70 parts intentionally non-watertight: collar shell).
- Preview renderer is a painter's-algorithm software rasterizer: shading
  facets and intersection "spikes" in previews are renderer artifacts —
  verify final look in Blender/Unity viewport before shipping judgement.
- Silhouette IoU vs AI portraits caps ~0.45–0.55 with a global fit because
  the source itself is perspective-distorted and cropped; use the overlay
  visually, not the number alone.

## Files

- `scripts/analyze_image.py` — mask/palette/silhouette analysis.
- `scripts/asset_lib.py` — loft, sphere, bevel_box (CC subdiv), extrude,
  tube, mesh IO (OBJ/MTL writer; GLB via trimesh in builder).
- `scripts/build_character.py` — spec-driven character + rifle builder.
- `scripts/render_preview.py` — software multi-view render + compare/IoU.
- `specs/hero_commando.json` — proven test spec (from `hero_portrait.png`).
- `specs/zombie_variant.json` — generality test (reuse proof).
- `specs/hero_neutral.json` — Phase-2 rig test (segmented pivots, walk demo).
- `references/research.md` — tool research, VRAM requirements, sources,
  real tutorial intel gathered via Bing (2026-12-13), and curriculum
  (with honest verification status).
- `references/qa-log.md` — iteration history and defect → fix lessons.
