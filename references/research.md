# Research notes — procedural / Blender-style game assets by code

Compiled 2026-12-13 while building this skill. Verification status is stated
per item; anything not fetched is marked as such. No URLs were invented:
only pages actually fetched this session are listed as sources.

## What the user's machine/project actually allows (verified locally)

- Project: Unity 6000.6.12f1, URP, everything built by code at runtime;
  existing procedural sculptors (`HeroMeshSculptor`, `EnemyMeshSculptor`) use
  Y-axis lathes + primitives; characters prefer Quaternius FBX when present.
- GPU: Intel HD 520 integrated (per AGENT_CONTEXT) — **no CUDA**. No Blender
  installed (`C:\Program Files\Blender Foundation` absent, `blender` not on
  PATH). Python 3.12 (uv) with numpy/PIL/OpenCV present; `trimesh` installed
  during skill development (`pip install --break-system-packages trimesh`).
- `Packages/manifest.json` has **no glTF importer** (`com.unity.cloud.gltfast`
  absent) → OBJ is the zero-dependency Unity path today; GLB works in
  Blender/other engines and in Unity once glTFast is added.

## Image-to-3D landscape (fetched primary sources)

### Tencent Hunyuan3D-2 (open source, fetched README)
- Two-stage: shape diffusion (DiT) + texture synthesis (Paint), Blender
  addon included, API server, Windows community ports exist.
- VRAM: **~6 GB shape only, ~16 GB shape+texture**. Models: DiT v2-0
  (1.1B), v2-mini (0.6B, low-VRAM mode), v2-mv multiview (1.1B), v2-1 (3B)
  + Paint-v2-1 PBR. → Route D only on a real NVIDIA GPU; Route C via their
  free web studio (3d.hunyuan.tencent.com) needs only a browser.
- Output is a trimesh (GLB/OBJ): textured but triangulated, unrigged.

### Microsoft TRELLIS (open source, fetched README)
- Image/text → mesh/Gaussian/radiance-field, GLB export with simplify
  (0.95) + 1024 texture baked in their example pipeline.
- Requirements as stated upstream: **NVIDIA ≥16 GB, Linux-tested**, CUDA
  toolkit for submodules. → Not runnable on this machine; reference for
  what "good" image-to-3D output looks like and for cleanup budgets.

### Hosted services (not fetched/logged into this session — treat as leads)
Tripo, Meshy, Rodin (Hyper3D) follow the same pattern: upload image →
textured static mesh in minutes, free tiers watermarked/limited,
paid tiers export clean GLB/FBX. Common caveats across all image-to-3D:
single view ⇒ hallucinated backside; thin parts (rifle straps, hair)
merge or vanish; baked lighting in textures; zero rig/topology suitable
for animation without retopo. Verify current pricing/terms on their sites
before recommending a paid plan.

## Blender-by-code essentials (verified from official docs fetched)

- Modeling modifiers: **Bevel** (segments/weight methods), **Subdivision
  Surface**, **Decimate** (collapse/planar), **Remesh**, **Weighted Normal**
  / Smooth by Angle — the modifier stack our `bevel_box` (CC subdiv) and
  loft smoothing imitate in numpy.
  Source fetched: https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/bevel.html
  (Blender 5.3 manual tree; use the index to reach decimate/remesh/normals).
- Python API: `bpy.ops` needs context; mesh editing via `bmesh`; the API
  reference index was fetched: https://docs.blender.org/api/current/bmesh.html
  ⚠️ Operator names/properties change between Blender versions — always
  check the installed version's docs before scripting Route B.
- Blender game-export conventions: meters, armature with automatic weights
  + manual cleanup at joints, UVs unwrapped with texel density matched to
  texture size, applied scale, FBX `bake_space_transform` off for Unity
  Humanoid when the armature is already Y-up/Z-forward in Unity space.

## Existing project patterns worth reusing (read locally)

- `Assets/Scripts/Hero/HeroMeshSculptor.cs` — lathe profiles for torso/head/
  limbs (our loft generalizes this from Y-only profiles to arbitrary joint
  paths with elliptical sections and muscle bulges).
- `HeroBuilder.NormalizeModel` — bounds-based height normalization +
  feet-grounding; reuse for any imported generated asset.
- `HeroBuilder` pivot scheme (`LeftLeg/RightLeg/LeftArm/RightArm/Muzzle`
  dummy pivots on BodyRoot) — the cheapest animation story for Route A
  parts in this codebase.

## Video curriculum (browser-verified 2026-12-13, Phase 2)

Update: both browsers came online. Direct YouTube pages **crash the in-app
browser** on this machine (`page_crashed`, twice) and stall Brave, but
**Bing Videos search works in the in-app browser** and returns real
titles/channels/durations. Verified results (Bing, this session):

Character modeling / retopology:
- "Detailed Low Poly Characters: My Workflow & Essential Tips: Blender" —
  **Grant Abbitt** (8:40, 216K views) — workflow order we mirror in code.
- "How I Retopologize Stylized Characters in Blender" — **Vertex Arcade**
  (14:12) — edge-loop placement around face/joints = our landmark rings.
- "EASY and COMPLETE Character RETOPOLOGY Tutorial | Blender 5" —
  **Proj Prod Blender** (1:28:22) — full retopo pass (Route B reference).
- "Creating Stylized Low Poly Characters in Blender" — **Blender Ustad**
  (39:30) and **lacruzo** (23:46, 1.7M views) — blockout→model→UV flow.
- "Create a 3D Low Poly Character (even if you've never opened Blender)" —
  **Crashsune Academy** (3:57:40); "Create Low Poly Characters in Blender
  (Beginner Tutorial)" — **Ryan King Art** (1:25:41).

Hard surface / weapons:
- "Master Hard Surface Modeling in Blender: Essential Tips for Beginners" —
  **Maesanconstructions** (11:57) — bevels/weighted normals = our
  `bevel_box` rationale. (Bing returned fewer results for the weapon-
  specific query; channels to search next in Brave: Josh Gambrell.)

Image-to-3D game-readiness:
- "Which AI Makes Game-Ready 3D? Hunyuan vs Tripo" — **Top 3D AI -
  Tutorials & Reviews** (16:52) — confirms Route C cleanup expectations.

Honest status: titles/thumbnails/descriptions were read via Bing;
full video playback was attempted and crashed the in-app browser, so
frame-by-frame study still needs Brave (connected, user's logins) on a
lighter page load or a user-opened video tab lent to the agent.
Extractables already encoded in SKILL.md Phase 2: blockout proportions →
retopo loops at joints/face → bevel+weighted normals → decimate LODs →
UV atlas → bake → armature autoweights → FBX Humanoid.

### Learned from prior work — watched frames (2026-12-13, session 2)

User directive: don't trial-and-error blind; study people who did this
first. Brave playback works (in-app browser YouTube crashes). Watched
frame-by-frame in Brave:
- **Thomas Potter, "Make low poly Characters in blender!"**
  (youtube.com/watch?v=XcDzDk0YjNo, 30:58) — frames at 1:30 (intro
  mannequin: quad loops ringing the shoulder/armpit highlighted),
  ~7:00 (head blocked from a subdivided cube with **Mirror modifier**
  on, one side modeled), ~15:00 (base T-pose mesh in front
  orthographic over a grid, mirror still on). Seeks to 15:00/25:00
  landed on the same segment, so later chapters (details/UV/rig) were
  only partially sampled — honest partial coverage.
  Transferred into our code: (a) symmetric template + mirror thinking
  (= symmetric joint spec), (b) orthographic front measurement
  (already our analyze+spec method), (c) shoulder loop → implemented
  as profile-following `ShoulderRing` loft, (d) head-from-cube loops →
  our head loft profile rings + brow/cheek landmarks roadmap.
- **Grant Abbitt** Bing top hit qWo5IPO-YBM turned out to be a 52s
  course promo ("Low Poly Characters - My New Course"), NOT the 8:40
  workflow video from the earlier Bing listing — flagged so nobody
  cites it as watched technique.
- **Vertex Arcade retopology** (9MMK6aQPirM, found via Bing): playback
  was interrupted by a server restart before frames were captured —
  **identified but not yet watched**; next session's first research task.
- **Open-source prior art check:** GitHub search for procedural character
  generators returned mostly games/tools, one directly relevant repo —
  MJWilde93/ps2-character-generator ("Procedural Blender add-on for
  PS2-style low-poly characters", MIT): features list matches our
  direction (procedural gen, modular hair/clothing, auto materials) but
  roadmap is mostly unchecked (base mesh, hair system, auto rig, export
  all TODO) — confirms code-only generators are early-stage; our
  pipeline is ahead of it on export+rig pivots. Code search for
  hand-written GLB skinning needs auth (401) — pygltflib route remains
  the documented next step, not yet implemented.
- **Flow/Nano Banana, used live:** uploaded hero_portrait as ingredient
  in the user's logged-in Flow (Brave), Nano Banana 3 edit prompts
  chained front→side→back produced consistent full-body refs
  (`Assets/Resources/Art/Hero/refs/hero_ref_{front,side,back}_{a,b}.png`,
  756×1344). This is now the skill's default intake path (SKILL.md
  Phase 2, two-method rule).

### Anatomy prior art — code-only procedural bodies (fetched 2026-12-13)

User requirement: assets must look like real anatomical models (Mobile
Legends-grade stylized detail), not a few primitive divisions, and the
system must NOT depend on Blender. Prior open-source work studied:

- **jonathandasilvasantos/2026-human-body-generator** (MIT, pure Python +
  OpenGL, no external assets): SMPL-style parametric `Shape`
  (height/bulk/limb_len/shoulder_w/hip_w/bust/head_size…), ~7.5-head
  anthropometric 19-bone skeleton, **compound head from rule-of-thirds
  landmarks** (chin/mouth/nose-base/eye-line/brow/hairline) with lips,
  nose ridge, cheekbones, ears, chin, jaw emphasis; MANO-inspired hands;
  multi-layer eye stack (sclera/limbal ring/iris/collarette/pupil/
  caruncle/catchlight + gaze convergence); clothing as CAPE-style
  inflated shells over bones; LBS skinning; analytical-IK walk cycle +
  BVH retargeting with joint limits. → We adopted: thirds landmarks for
  the face stack, localized muscle bulges + center offsets in `loft()`,
  garment wrinkle displacement over vests/pants. Their eye stack and
  ARKit-52 face rig are documented next steps, not yet implemented.
- **hannes-michael/basemeshweb** (MIT, TypeScript/three.js): parametric
  humanoid from per-part lathe modules (Torso lathe + cross-section,
  Head sphere deformation, Arm shoulder joint + segments), proportion
  sliders incl. waist dip / chest prominence / spine curve, presets
  calibrated so built-mesh bbox hits 1.88/1.70/1.10 m ±1cm, live preview
  + OBJ/glTF export. → Validates our lathe+cross-section approach and
  the measured-bounds normalization (now in render_preview).
- **vipenti/3D-Human-Body-Generator** (Blender-Python, measurements-driven
  customizable body): measurements-first input (our spec joints are the
  same idea, JSON instead of tape-measure UI).
- **Mobile Legends (MLBB) design language** (Bing Images roster reviewed
  this session): ~6-head stylized proportions, exaggerated shoulder/
  waist taper, large sculpted hair silhouettes, layered costume plates
  with emissive accents, big readable props. Our replica spec targets
  this via bulk/muscle + chunky hair clumps + layered gear; a dedicated
  MLBB-style preset (heads_tall≈6, hair_volume≈1.3) is encoding-ready
  in spec `build`/`extras` but not yet a separate preset file.

### Real asset files inspected (2026-12-13, session 3)

Downloaded and dissected actual production files instead of guessing:

- **Poly Haven `alarm_clock_01` 1K glTF (CC0, rigged)** — saved under
  `references/inspect_ph/alarm_clock_01/` (gltf + .bin + diffuse/normal/
  ARM-packed maps). Stats via trimesh: **5 meshes, 8,985 tris**, each with
  UVs and a shared 1024² PBR texture set (baseColor + normalGL +
  metallicRoughness/AO packed). Movable parts are **separate nodes**
  (`second_hand`, `minute_hand`, `houd_hand` [sic]) rotated by transform —
  no skinning needed for rigid-part animation. Lesson: professional
  detail lives in **textures + texel density**, mesh count stays tiny.
  (PH API metadata for other props confirms the pattern: e.g. Drill_01
  2,926 tris @ 4K maps, texel_density published per asset.)
- **basemeshweb live export** (hannes-michael.github.io/basemeshweb,
  no login): exported Male preset glTF through the page UI (blob captured
  via local receiver), saved at `references/inspect_basemesh/basemesh_male.glb`.
  Stats: **1 merged mesh, 19,624 tris, 1.94 m tall** (T-pose forced on
  export), UVs present, plain PBR material, **0/1 watertight** (merged
  lathe parts leave open seams — same trade-off as our intersections).
  Their method = our method (lathe parts + merged geometry + smooth
  shading) minus accessories/textures/rig pivots.
- **Ours (hero_replica current): 915 meshes, 42,388 tris, 912/915
  watertight, pivot nodes, no textures** (flat PBR colors). Opposite
  trade-off to PH: geometry carries all detail → draw-call heavy.
  Next step per this comparison: procedural texture maps (canvas-
  generated diffuse/normal/roughness per material zone) + merging
  static micro-parts by material for game export, keeping articulated
  chains (hair strands, cloth tails, limbs) unmerged.
- **Tripo/Meshy free tiers** were not used this session (login-gated
  generation; user has Flow/Brave already wired) — listed as the
  cloud-inspection route when a textured static mesh is wanted for
  topology comparison.

## Sources actually fetched this session

1. https://opencode.ai/docs/skills/ — skill authoring format/discovery.
2. https://github.com/Tencent-Hunyuan/Hunyuan3D-2 — VRAM, models, Blender addon.
3. https://raw.githubusercontent.com/microsoft/TRELLIS/main/README.md — GPU/OS reqs, GLB pipeline.
4. https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/bevel.html — modifier docs tree.
5. https://docs.blender.org/api/current/bmesh.html — bpy/bmesh API index.
6. Failed/blocked: web-search tool (HTTP 402 quota), duckduckgo html
   (bot challenge), youtube results (JS shell). In-app browser YouTube
   playback crashes the tab on this machine; Bing Videos works there.
7. Bing Videos searches (in-app browser, 2026-12-13): stylized low-poly
   character/retopology, hard-surface bevel/weighted-normals, character
   rigging/autoweights, Hunyuan-vs-Tripo game-ready comparison — real
   titles/channels listed in §Video curriculum above.
8. Brave via `tools.browse`: connected 2026-12-13 with user's logins
   (Flow/itch accounts per AGENT_CONTEXT) — the path for Flow generation;
   heavy pages may stall (YouTube search tab froze once).
