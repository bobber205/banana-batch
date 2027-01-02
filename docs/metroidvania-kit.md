# `banana-batch` Metroidvania Kit — Build Plan (100% GCP Credits · \$0 Out of Pocket)

A repeatable **2D Metroidvania Asset & Animation Kit** powered **100% by your GCP Cloud Run Blackwell GPU** (covered by your **\$314.90 in free GCP credits**) + local headless Blender — **zero third-party paid APIs**:
- **Zero-flicker 60fps characters:** Generate hero/enemies in 3D once (`TRELLIS.2` / `Pixal3D`) → Auto-Rig (`Make-It-Animatable` MIT on Cloud Run Blackwell) → Retarget animations → Bake **2D RGBA Sprite Sheets + matching 2D Normal Maps** in headless Blender (supports both **HD Painted** and **32-bit Dead Cells Pixel** output!).
- **Cohesive layered environments (Apache 2.0, on GCP Blackwell):** Run **`Qwen/Qwen-Image-2512`** + **`Qwen/Qwen-Image-Edit-2511`** (FP8) + **`BiRefNet`** alpha matting on a zero-idle Cloud Run Blackwell job (`art2d-pro6000-job`) to lock a biome's art style and generate multi-layer parallax backdrops, modular tilesets, and transparent props.
- **Crisp UI & Ability Icons:** Generate UI frames, minimap tiles, and upgrade icons on `art2d-pro6000-job` (with optional local `vtracer` SVG vectorization for \$0).

---

## Pipeline Overview

```mermaid
flowchart LR
  A["Hero Concept (Titanium Stealth)"] --> B["3D GLB (TRELLIS.2 / Pixal3D 1536)"]
  B --> C["Step 1: banana-batch rig (Make-It-Animatable MIT · GCP)"]
  C --> D["Step 2: banana-batch sprite-bake (Blender Ortho + Normal Maps · Local)"]
  D --> E["Playable 2D Hero Sheet + Normal Map + frames.json"]
  F["Biome Anchor"] --> G["Step 3-4: Qwen-Image-2512 + Edit-2511 + BiRefNet (art2d-pro6000-job · GCP)"]
  H["UI Spec"] --> I["Step 5: HUD & Icons + Local SVG Trace (GCP + Local)"]
  E --> J["Step 6: 60fps Normal-Lit Metroidvania Test Room"]
  G --> J
  I --> J
```

---

## Tomorrow's Execution Checklist (6 Steps)

### Step 1 — Add `banana-batch rig` (Auto-Rigging on GCP Cloud Run Blackwell)
- **Model:** `jasongzy/Make-It-Animatable` (**MIT / Apache-2.0**, <1s humanoid rigging, Mixamo-compatible skeleton + skin weights; optional `VAST-AI-Research/SkinTokens` MIT for non-humanoid alien creatures).
- **Deliverables:**
  - `gcp/rig-job/` (`Dockerfile`, `cloudbuild.yaml`, `run_job.py`) deployed as zero-idle `rig-pro6000-job` on Cloud Run.
  - CLI command: `banana-batch rig input.glb -o hero_rigged.glb`.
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

### Step 3 — Add `banana-batch art2d` (Self-Hosted 2D Art on GCP Cloud Run Blackwell)
- **Models (100% Apache 2.0, cached in GCS):**
  - **`Qwen/Qwen-Image-2512` (FP8, ~24 GB VRAM):** Flagship commercial-safe 2D biome backdrops, props, tiles, and UI concepts.
  - **`Qwen/Qwen-Image-Edit-2511` (FP8, ~24 GB VRAM):** Style-locked multi-image consistency (keeps every room, platform, and prop locked to the biome master anchor).
  - **`Tongyi-MAI/Z-Image-Turbo` (BF16/FP8, ~8–16 GB VRAM):** Blazing ~2–4s/img bulk variations & icon sweeps.
  - **`ZhengPeng7/BiRefNet` (already cached in GCS!):** Automatic clean RGBA background removal for props, midground ruins, and icons.
- **Deliverables:** `gcp/art2d-job/` deployed as zero-idle `art2d-pro6000-job` + CLI command `banana-batch art2d manifest.json`.

### Step 4 — Generate Biome #1: *Cryo-Spire Cavern* (Layered Environment Kit)
- Starter manifest: [biome-cryo-cavern.json](file:///Users/alexwait/personal/wait-projects/banana-batch/examples/metroidvania-kit/biome-cryo-cavern.json)
- **Assets generated on `art2d-pro6000-job` (all style-locked to `anchor_biome_master`):**
  1. `bg_far_spire.webp` — Distant bioluminescent ice-cavern silhouettes (seamless horizontal tile, 0.2× parallax).
  2. `bg_mid_ruins.webp` — Midground ancient alien pillars & pipes with BiRefNet RGBA alpha (0.5× parallax).
  3. `fg_silhouettes.webp` — Dark foreground stalactites & girders with transparent alpha (1.2× parallax).
  4. `tiles_ground_modular.webp` — Modular alien alloy + ice-crusted floor, wall, ledge, and slope pieces.
  5. `props_interactive.webp` — Glowing save-station pedestal, energy door (locked/open), destructible crystal cluster, and hanging alien vines (BiRefNet RGBA).
  6. Local **2D Normal Map pass** for ground tiles and props so plasma shots dynamically light up the cavern walls!

### Step 5 — Generate Metroidvania UI & Ability Icon Pack
- Generated in the same `art2d-pro6000-job` batch (clean BiRefNet RGBA + optional local `vtracer` SVG trace):
  - Energy tank bar + segmented health cells
  - Minimap room tiles (unvisited, visited, save room, boss room, item dot)
  - 6 upgrade icons: Plasma Beam, Morph Ball, Double Jump Boots, Wall Cling, Grapple Visor, Missile Pack.

### Step 6 — Playable 60fps Vertical-Slice Test Room
- Lightweight single-room **2D WebGL / Three.js Ortho Metroidvania Sandbox** to live-verify our kit:
  - Titanium Stealth runs, jumps, wall-slides, aims, and fires glowing solar-orange plasma bolts.
  - Real-time 2D normal-map lighting on both the hero sprite and cavern tiles (dynamic light follows every plasma bolt + visor glow).
  - 3-layer parallax scrolling + HUD overlay + FPS counter.

---

## Estimated Cost (100% GCP Credits · \$0 Out of Pocket)

| Step | Where It Runs | GCP Credit Usage | Out of Pocket |
| :--- | :--- | :--- | :--- |
| Hero 3D Model | Already generated (`Pixal3D` + `TRELLIS.2` 1536) | **\$0.00** (done!) | **\$0.00** |
| Auto-Rigging (Hero + 2 Enemies) | `rig-pro6000-job` (GCP Cloud Run Blackwell) | **~\$0.15** | **\$0.00** |
| 2D Sprite + Normal Sheet Baking | Local headless Blender (`sprite-bake`) | **\$0.00** | **\$0.00** |
| Biome #1 + UI & 6 Ability Icons (15–20 imgs) | `art2d-pro6000-job` (`Qwen-Image` + `Z-Image` on GCP Blackwell) | **~\$0.40** | **\$0.00** |
| **Total Kit Cost** | **100% covered by your \$314.90 GCP credits** | **~\$0.55** | **\$0.00** |
