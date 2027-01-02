# `banana-batch` Metroidvania Kit — Build Plan

A repeatable **2D Metroidvania Asset & Animation Kit** using the **"Dead Cells" 3D-to-2D Pipeline**:
- **Zero-flicker 60fps characters:** Generate hero/enemies in 3D once (`TRELLIS.2` / `Pixal3D`) → Auto-Rig (`Make-It-Animatable` MIT) → Retarget animations → Bake **2D RGBA Sprite Sheets + matching 2D Normal Maps** in headless Blender (supports both **HD Painted** and **32-bit Dead Cells Pixel** output!).
- **Cohesive layered environments:** Lock a biome's art style with 1 master anchor, then generate multi-layer parallax backdrops, modular platforms, and glowing props with native RGBA transparency (**Seedream 5.5** or **Nano Banana Batch API**).
- **Razor-sharp UI:** Generate editable vector **SVG** HUD elements, minimap icons, and weapon upgrades (**Recraft V4.1**).

---

## Pipeline Overview

```mermaid
flowchart LR
  A["Hero Concept (Titanium Stealth)"] --> B["3D GLB (TRELLIS.2 / Pixal3D 1536)"]
  B --> C["Step 1: banana-batch rig (Make-It-Animatable MIT)"]
  C --> D["Step 2: banana-batch sprite-bake (Blender Ortho + Normal Maps)"]
  D --> E["Playable 2D Hero Sheet + Normal Map + frames.json"]
  F["Biome Anchor + 10-Ref Style Lock"] --> G["Step 3-4: Parallax Layers + Tiles + Props (Seedream 5.5 / Nano Banana)"]
  H["UI Spec"] --> I["Step 5: Vector SVG HUD & Icons (Recraft V4.1)"]
  E --> J["Step 6: 60fps Normal-Lit Metroidvania Test Room"]
  G --> J
  I --> J
```

---

## Tomorrow's Execution Checklist (6 Steps)

### Step 1 — Add `banana-batch rig` (Auto-Rigging on Blackwell Cloud Run)
- **Model:** `jasongzy/Make-It-Animatable` (**MIT / Apache-2.0**, <1s humanoid rigging, Mixamo-compatible skeleton + skin weights; optional `--engine tripo-rig` \$0.25 fallback for non-humanoid alien bosses).
- **Deliverables:**
  - `gcp/rig-job/` (`Dockerfile`, `cloudbuild.yaml`, `run_job.py`) deployed as zero-idle `rig-pro6000-job` on Cloud Run.
  - CLI command: `banana-batch rig input.glb -o hero_rigged.glb [--engine mia|tripo]`.
- **First test:** Rig our already-generated **Titanium Stealth** (`titanium-stealth-pixal3d-single-1536.glb` / `titanium-stealth-trellis2-1536.glb`) and verify bone hierarchy + clean limb deformations in Blender.

### Step 2 — Add `banana-batch sprite-bake` (Headless Blender 3D → 2D Sprite + Normal Sheet)
- **How it works:** Loads a rigged `.glb` + animation clips (Mixamo `.fbx`/`.bvh` or built-in procedural clips), sets an orthographic side-view camera (`+X` facing right), and renders two aligned passes per frame:
  1. **Color RGBA pass** (flat/soft studio lighting or cel-shaded).
  2. **Tangent-space 2D Normal Map pass** (enables real-time dynamic point-light reflections in 2D WebGL/PixiJS/Godot — visor glow, plasma muzzle flash, cave crystals!).
- **Output modes:**
  - `--style hd` (`256×256` or `512×512` smooth painted sprites)
  - `--style pixel32` (`96×96` or `128×128` crisp Dead Cells pixel-art pass with dark silhouette outline + palette quantization)
- **Animation clip set (v1 hero):** `idle` (8f), `run` (12f), `jump_rise` (4f), `fall` (4f), `aim_horiz` (4f), `aim_up_diag` (4f), `crouch` (4f), `wall_slide` (4f), `hurt` (4f).
- **Deliverables:** `hero_albedo.webp`, `hero_normal.webp`, `hero_frames.json` (atlas coordinates + pivot + hitbox metadata).

### Step 3 — Wire 2D Specialist Providers into `banana-batch`
- Add optional providers alongside our default 50%-off Nano Banana Batch API:
  - `--provider seedream` (via `fal.ai` — **Seedream 5.5** at \$0.02–\$0.04/img with **native RGBA transparency** & up to **10 reference images** for strict biome/prop consistency).
  - `--provider recraft` (**Recraft V4.1** — **\$0.05–\$0.08** for clean editable **native SVG** icons & HUD frames).
- Keep `banana-batch submit` (Nano Banana 50%-off Batch API) as the default whenever no third-party key is configured.

### Step 4 — Generate Biome #1: *Cryo-Spire Cavern* (Layered Environment Kit)
- Starter manifest: [biome-cryo-cavern.json](file:///Users/alexwait/personal/wait-projects/banana-batch/examples/metroidvania-kit/biome-cryo-cavern.json)
- **Assets generated (all style-locked to 1 master anchor):**
  1. `bg_far_spire.webp` — Distant bioluminescent ice-cavern silhouettes (seamless horizontal tile, 0.2× parallax).
  2. `bg_mid_ruins.webp` — Midground ancient Chozo-inspired alien pillars & pipes (seamless horizontal tile, 0.5× parallax).
  3. `fg_silhouettes.webp` — Dark foreground stalactites & girders with transparent alpha (1.2× parallax).
  4. `tiles_ground_modular.webp` — Modular alien alloy + ice-crusted floor, wall, ledge, and slope pieces.
  5. `props_interactive.webp` — Glowing save-station pedestal, energy door (locked/open), destructible crystal cluster, and hanging alien vines (native RGBA).
  6. Auto-generated **2D Normal Maps** for ground tiles and props so plasma shots light up the cavern walls!

### Step 5 — Generate Metroidvania UI & Ability Icon Pack
- Crisp vector SVGs (or transparent WebP fallbacks):
  - Energy tank bar + segmented health cells
  - Minimap room tiles (unvisited, visited, save room, boss room, item dot)
  - 6 upgrade icons: Plasma Beam, Morph Ball, Double Jump Boots, Wall Cling, Grapple Visor, Missile Pack.

### Step 6 — Playable 60fps Vertical-Slice Test Room
- Lightweight single-room **2D WebGL / PixiJS (or Three.js Ortho) Metroidvania Sandbox** to live-verify our kit:
  - Titanium Stealth runs, jumps, wall-slides, aims, and fires glowing solar-orange plasma bolts.
  - Real-time 2D normal-map lighting on both the hero sprite and cavern tiles (dynamic light follows every plasma bolt + visor glow).
  - 3-layer parallax scrolling + HUD overlay + FPS counter.

---

## Estimated Cost for the Entire Vertical-Slice Kit

| Step | Tool / Engine | Est. Cost |
| :--- | :--- | :--- |
| Hero 3D Model | Already generated (`Pixal3D` + `TRELLIS.2` 1536) | **\$0.00** (done!) |
| Auto-Rigging (Hero + 2 Enemies) | `Make-It-Animatable` on Cloud Run Blackwell | **~\$0.15** (covered by GCP credits) |
| 2D Sprite + Normal Sheet Baking | Local headless Blender (`sprite-bake`) | **\$0.00** |
| Biome #1 (8–10 layered assets) | Seedream 5.5 (\$0.04) or Nano Banana Batch (\$0.04) | **~\$0.40** |
| UI & 6 Ability Icons (SVG) | Recraft V4.1 SVG (\$0.07 × 8) | **~\$0.56** |
| **Total Kit Cost** | **Full playable vertical-slice asset kit** | **~\$1.11** |
