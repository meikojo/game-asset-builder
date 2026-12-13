# QA log — hero_commando iteration history (2026-12-13)

Source: `Assets/Resources/Art/Hero/hero_portrait.png` (1152×2048, character
cropped ~mid-thigh, perspective-distorted AI portrait).
Metric: front silhouette IoU over the visible band (see SKILL.md caveats);
visual overlay (`*_compare.png`) is the primary judge.

## Round 1 — first build (IoU 0.50 @ visible-bottom 0.55)
- 70 parts / 12,642 tris built immediately (loft + CC boxes + extrude stock).
- Defects found in render:
  - Loft normals **inverted** on upward paths → black torso. (Math check:
    cross(tangential, up) pointed inward; flipped quad winding.)
  - Catmull-Clark boxes crumpled: cube faces had **duplicated verts per
    face**, CC treated faces as disconnected shells. → weld cube grid by
    position before CC.
  - Bandana sat at eye level (band path too low + partial arc gone wrong).
  - Head too small/narrow; deltoid spheres oversized shoulder pads.
  - Vest plates buried inside vest shell (z 0.175 < shell rz 0.195).

## Round 2 — winding + weld fixes (IoU 0.48 @ 0.50)
- Outward normals verified numerically (front-vertex normal ≈ +Z, 99%
  outward dots). Bandana rebuilt as full ring at forehead; hair as offset
  flattened sphere (partial-arc loft hair read as stripes + face spikes).
- Remaining: dark pointed cone at throat (torso cap pole), armband tubes
  intersecting arm bulge → sawtooth fringe, boots floating (foot center
  above ground), thigh-strap tubes reading as diagonal tape.

## Round 3 — proportions (IoU 0.46)
- Palette lightened from analysis bands (vest steel [96,102,122], plates
  [64,70,88]); plates moved to z 0.205 → visible as two chest plates.
- Arms slimmed (0.082→0.072 base, bulge 0.34→0.24), elbows/wrists moved to
  rifle grips; compare-sheet bug found: render crop was aspect-distorted
  by resize (sheet only, IoU unaffected) → fixed to preserve aspect.

## Round 4 — neck/cap/glove fixes (IoU 0.44 @ 0.42)
- Added `cap_extend` to loft; torso/vest caps 0.55→0.08/0.10 killed the
  throat cone (cap pole was the spike). Head profile got a jaw ring
  (less pointy chin). Armband tubes **removed** (profile-following loft
  needed; documented limitation). Gloves rebuilt as 4-ring lofts.
  Thigh straps removed; pouches kept. Rifle gained shroud/side plate/
  mag stripe so the receiver isn't a purple slab; stock extrude replaced
  by L-frame boxes (paddle version rejected visually).

## Round 5 — watertight export pass
- GLB audit: 38/70 parts non-watertight → root cause duplicated seam verts
  (`seg+1` rings, sphere pole fans). Rewrote loft to wrapped indices +
  triangle-fan caps (`Mesh.tris`), sphere to single poles + wrapped seam.
- Result: **68/70 watertight** (open by design: collar shell + 1 partial),
  12,624 tris, bounds height 1.90 m incl. hair (body nominal 1.8; normalize
  on import). OBJ+GLB both reload cleanly in trimesh.

## Round 6 — generality test
- `specs/zombie_variant.json`: same code, hunched joints, sickly palette,
  green glow → coherent infected-commando render. Skill is spec-driven,
  not tuned to one image.

## Phase 2 rounds (2026-12-13, later session)

- **Reference upgrade:** Flow (Nano Banana 3, ingredient-edit chained
  front→side→back) produced full-body refs in
  `Assets/Resources/Art/Hero/refs/` — legs/boots/knee-pads/thigh-straps
  and back details now measured, not guessed.
- **Segmented rig:** limbs rebuilt as upper/fore/hand + thigh/shin/boot
  segments with GLB pivot nodes; viewer attaches hierarchy and plays a
  walk cycle (verified by screenshot mid-stride).
- **Detail pass:** fingers, mouth/trapezii, abdomen plate + MOLLE,
  knee/elbow pads, curved 3-segment magazine, panel lines, rail slots,
  trigger guard, screws, muzzle prongs/glow, stock brace, back plate,
  tall lace-up boots, profile-following thigh straps with buckles.
- **Bandana/hair checker defect (root-caused, not trial-and-error):**
  hair shell (x1.10) vs bandana (x1.12) radii differed by ~2% → the two
  shells intersected along the band's lower edge → black checker noise.
  Fix per layered-accessory modeling practice: skin < hair x1.06 <
  bandana x1.14 (and above crown-cap surface x1.05), hair shell bottom
  edge parked *inside* the band span so no edge crosses the band.
  Verified clean in both software renders and the three.js viewer.
- **Shoulder blend:** `ShoulderRing` profile-following loft added
  (retopo armhole loop translated to code).
- **Replica build:** `specs/hero_replica.json` → 133 parts, 17,276 tris,
  front IoU 0.41 vs full-body front ref (global-fit ceiling; see below).
  Files in `Assets/Resources/Generated/HeroReplica_Per/`.

## Phase 2.3 rounds — 1000± parts, strand hair, secondary motion (2026-12-13)

- **Part explosion (deliberate):** segmented plate stacks + trim +
  rivets + double-row stitch perimeters, MOLLE verticals front/back,
  belt loops, pouch flaps/buckles, knee-pad rivets, boot eyelets +
  tread blocks, pants seam stitch rows, rifle vents/overlays, two-bone
  fingers, 6-segment bandana tails, ~600 swept hair strands (fibonacci
  scalp field, face sector masked, flow swept back). Replica: **915
  meshes / 42,388 tris** (neutral 861, no rifle).
- **Defect found by walk test:** micro-parts with pivots but no viewer
  hierarchy parent (laces/eyelets/treads/seam stitches) froze in the
  authored pose while legs swung → floating debris in mid-stride
  screenshot. Fix: generic attach-by-name-convention in the viewer
  (Lace/Eyelet/Tread→Boot, SeamThigh/Shin→leg segment, KneeRivet→shin).
  Re-screenshot: legs connected, details follow, bandana weave + hair
  sway visible at wind=100%.
- **Hair v1 defect:** radial strand field read as afro/hedgehog covering
  the face. Fix from scalp-grooming logic: flow direction = outward*0.5
  + up*0.55 − back*0.42 (swept), face sector masked (dz>0.3 & dy<0.82),
  shorter crown fringe, droop at back. Result: swept-back strand mass
  over clumps, face clear.
- **Operational lesson:** piping build stdout through
  `Select-Object -First N` kills the process before GLB export
  (SIGPIPE-style early close) — builds looked successful while GLBs
  stayed stale. Always redirect to file/`$null` or use `-Last`.
- **Comparison vs real assets** (research.md §Real asset files):
  PH rigged clock = 5 meshes + 1K PBR set; basemeshweb = 1 merged mesh
  19.6k tris no textures; ours = 915 meshes geometry-only. Next: add
  procedural texture maps; merge static micro-parts for game builds.

## What "matching the reference" means here (honest ceiling)
The source is a cropped, perspective-distorted AI painting: global-fit IoU
saturates ≈0.44–0.50 even when the overlay looks right, because head/torso/
legs can't all align under one ortho scale. Judged on composition +
palette + readable gear, the build matches: red bandana + tails, hair dome,
steel vest with chest plates/straps/buckles, pouches, diagonal purple
plasma rifle with glowing core held in both gloved hands, dark pants/boots.
Close-up anatomy (elbow crease, facial sculpt, finger detail) remains
stylized-blockout level — Route B (Blender sculpt/retopo) or Route C
(cloud AI + cleanup) is the upgrade path for portrait fidelity.
