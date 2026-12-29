# Agent Notes — `banana-batch`

## GitHub Account: ALWAYS `bobber205`
- This repo belongs to `bobber205`. ALWAYS authenticate all GitHub/git remote commands as `bobber205` using inline token auth:
  - `GH_TOKEN="$(gh auth token --user bobber205)" gh ...`
  - `(export GH_TOKEN="$(gh auth token --user bobber205)"; git -c credential.helper= -c url."https://x-access-token:${GH_TOKEN}@github.com/".insteadOf="https://github.com/" push origin main)`
- Never print or log the token value, and don't change the repo's git identity.

## Core CLI Policy (Reproducibility First)
All 2D art, 3D meshes, music, TTS, and GCP 3D infrastructure provisioning across personal projects MUST go through `banana-batch` CLI commands (avoid ad-hoc one-off scripts so every asset and server can be reproduced cleanly with another `GEMINI_API_KEY` or GCP project):

1. **2D Sprites & Concept Art (`gemini-nano-banana-3`):**
   - **ALWAYS use `banana-batch submit`** (50%-off Gemini Batch API, `~$0.023/1K`) even for a single image — **NEVER `run-now`** unless explicitly instructed by the user.
   - Use `#FF00FF` chroma background (`"chroma": true`) and `banana-batch fetch <job.json> --export`.
   - **Character portrait-first style locking:** Generate the bust portrait first (`[styleRef, photo]`), then lock the full-body front-3/4 render to `[styleRef, portrait]` (+ photo in `references`), repeating explicit face/eye rules inside the asset prompt.
   - **3/4 perspective inputs for 3D:** Always generate 3/4 perspective views (never flat orthographic front views) before sending images to `banana-batch mesh`.
   - **Clean geometry vs. separate 2D decals:** For any 3D prop with signboards, banners, lane markings, or painted icons (gates, ramps, signs), prompt the 3D concept for **COMPLETELY BLANK, text-free, icon-free surfaces** so TRELLIS.2 produces pristine geometry, and generate crisp flat front-facing **2D decal textures** separately via `banana-batch submit` (or mount 3D emblem props) in the game engine.

2. **3D PBR Meshes (`banana-batch mesh` / `glb`):**
   - **Default engine:** `trellis2` (**Microsoft TRELLIS.2-4B**, `1024_cascade`, `decimation=100000`, `textureSize=2048`, `steps=12`, `seed=42`) on zero-idle GCP Cloud Run **`0.5× NVIDIA RTX PRO 6000` Blackwell** (`48 GB VRAM`, `trellis2-pro6000-job`, `$0/hr` idle).
   - **Batch multiple models in one GPU boot** via `meshes.json` (`BATCH_JSON_REL`) to amortize ~2–3 min container/weight startup across 3–5 models (`~$0.08–$0.14/model`).
   - **Auto web JPEG packing:** Enabled by default (`repack_glb_jpeg`, core glTF 2.0 `image/jpeg`, `quality=92`, `4:4:4`, `--no-jpeg` to keep raw PNGs) — shrinks GLBs ~55% with zero visible loss.
   - **Always pass `--preview`** to generate 4-angle studio renders + a 2× front-face close-up (`<outDir>/previews/`) in headless Blender for user approval before wiring models into a game.
   - Alternative engines: `--engine hunyuan3d` (Hunyuan3D-2.1 Blackwell, ungated) and `--engine trellis1` (legacy L4).

3. **Job Monitoring (`mesh-status` & `monitor`):**
   - Terminal status + live container progress logs + est. cost: `banana-batch mesh-status [--engine trellis2] [--limit 5] [--logs 20]`
   - Live auto-refreshing local web dashboard (Cloud Run 3D jobs + Cloud Builds + local 2D `.banana-batch-job.json` files): `banana-batch monitor --port 5174`

4. **Switching Keys & Recreating GCP Infrastructure (`setup` & `setup-gcp`):**
   - Switch `GEMINI_API_KEY` or global GCP defaults (`BANANA_GCP_PROJECT`, `BANANA_GCP_REGION`, `BANANA_GCP_BUCKET`): `banana-batch setup --api-key "..." --project "..."` (supports `--env-file <profile.env>`, writes `chmod 600`).
   - Recreate the entire zero-idle Blackwell 3D server on a brand-new GCP project in 1 command: `banana-batch setup-gcp --project <NEW_PROJECT> [--dry-run] [--engine trellis2]`.

## Hard-Won Blackwell Cloud Run & Cloud Build Rules (Do NOT Regress)
- **Fractional GPU (`0.5× RTX PRO 6000`)** requires `gcloud beta run jobs deploy/execute` with `--gpu=0.5 --gpu-type=nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --cpu=10 --memory=40Gi --max-retries=0`.
- **NVIDIA MIG `2g.48gb` quirk:** MUST pass `PYTORCH_CUDA_ALLOC_CONF=` (empty) and clear it in Python before `import torch` — `expandable_segments:True` crashes with `CUDA driver error: operation not supported`.
- **Never `mmap` weights directly over GCSFuse:** Always parallel-stage required checkpoints to `/tmp` (`ThreadPoolExecutor(8)` × `16 MB` sequential reads), load into GPU VRAM, and clean `/tmp` immediately.
- **`1536_cascade` OOM guard:** On `<64 GB` VRAM, `run_job_v2.py` must keep `pipeline.low_vram = True` whenever any item uses `1536_cascade` so `CuMesh` decode never OOMs.
- **Cloud Build `E2_HIGHCPU_8` (8 GB RAM):** Keep `MAX_JOBS=2` (`MAX_JOBS=3` OOM-thrashes `CuMesh`), compile `TORCH_CUDA_ARCH_LIST="12.0"` only, and never `import flex_gemm` in CPU-only build checks.
- **Hot-patchable runner scripts:** Container entrypoints run `exec python /mnt/gcs/scripts/<runner>.py` so runner fixes deploy in 2 seconds with zero Docker rebuild.

## Development & Verification
- Zero third-party Python dependencies beyond `Pillow` (pure Python 3 stdlib CLI).
- Run the full unit test suite after any edit:
  ```sh
  python3 -m unittest discover -s tests -v
  ```


## 2-Track Studio 3D Pipeline (4-Stage PBR + Quad Retopo & Normal Bake)
Never rely on raw single-pass image-to-3D output for final game assets with fine geometric/surface detail:
- **Track A — Hard-Surface / Geometric Props** *(sleds, candy canes, gumdrops, bumpers, chevrons, signs, flags)*:
  1. **Clean Subdivision Geometry** in Blender (silky-smooth, zero AI lumpiness).
  2. **Crisp Unlit Albedo** (procedural or 2D UV texture — zero baked 2D highlights).
  3. **Separate Normal & Roughness Maps** baked to 1K PBR (e.g., Voronoi sugar-crystal normal + glossy clearcoat vs. matte snow).
  4. **Real-Time Engine Lighting & IBL** (`PMREM` environment reflections, never baked lighting).
- **Track B — Organic Characters & Hero Sculpted Props** *(rigged characters, chalets, snowmen, pine trees, dioramas)*:
  1. **High-Poly Sculpt:** Generate the ~95k–250k-tri high-poly sculpt via `banana-batch mesh` (**TRELLIS.2-4B Blackwell**).
  2. **Automated Quad Retopo + High-to-Low PBR Bake (`banana-batch retopo` or `banana-batch mesh --retopo`):** Runs local headless Blender (`$0`) to convert the high-poly sculpt to a clean low-poly quad mesh (`Voxel Remesh` → `QuadriFlow`, with `--symmetry` for rigged characters and clean decimation fallback), zeroes source `Metallic` before `DIFFUSE` bake (so metallic exports never bake black), and bakes **Albedo + crevice AO, Tangent Normal, and Roughness** onto the low-poly mesh in Cycles (`use_selected_to_active=True`).
  3. **Skin & Rig on Uniform Quads:** Bind armature & weights on the retopologized low-poly mesh so elbows, knees, and shoulders deform cleanly with zero pinching, then verify poses live in the engine.
- **Mandatory OpenCV Visual QA Gate (Default-ON in `banana-batch retopo` & `mesh --retopo`, standalone `banana-batch qa`):**
  - OpenCV visual QA runs **automatically by default** on every `banana-batch retopo` and `banana-batch mesh --retopo` run (saving `<outDir>/qa/<name>_qa.png`, skip only with `--no-qa`), and can also be run standalone via `banana-batch qa <ref_glb_or_img> <candidate.glb> --holdout [--normalize]`.
  - Evaluates **4 locked studio angles** (`front`, `45°`, `side`, `back`) + **2 holdout views under alternate lighting** (prevents overfitting), computes **Silhouette IoU**, **Mean RGB Diff**, and **Defect Area %**, and outputs **1 single compact diagnostic PNG** (Ref vs. Cand vs. Turbo Diff Heatmap + Green/Magenta silhouette overlay + Auto-Zoomed worst defect cluster + `PASS`/`WARN`/`FAIL` scorecard). Always inspect this diagnostic PNG before wiring any 3D asset into a game.
- **Hard-Won Three.js Rendering & Baking Rules (Never Regress):**
  - **Hero rigged `SkinnedMesh` characters:** Generate at `1536_cascade` (`180k` tris, `2K` PBR) and rig directly on the untouched geometry + native 2K Albedo/Roughness (clamping `Metallic >= 0.9 → 0.02`). **NEVER** bake a Smart-UV JPEG tangent `normalMap` (without exported MikkTSpace tangents) or low-sample (8-sample) Cycles AO onto a Three.js `SkinnedMesh` face — screen-space tangent derivatives across rotated UV islands + grainy AO turn smooth skin blotchy/sooty!
  - **Cycles High-to-Low PBR bake cage (`retopo`):** Always zero source `Metallic` before `DIFFUSE (COLOR)` bake (prevents black silhouettes from `Metallic=1.0` exports) and use a **tight bake cage (`0.02 × max_dim` extrusion, `0.06 × max_dim` ray distance, `margin = 12`)** so thin layers (snow caps on rock/ice) never poke through. Never rely on Blender `DECIMATE` (`COLLAPSE`) preserving original UVs — `COLLAPSE` stretches UVs across seam boundaries.
  - **Instanced Forest / High-Count Prop LOD:** Export a high-detail `LOD0` (`~28k tris`, `1024px`, `castShadow=true`) and mid/far `LOD1` (`~4.5k tris`, `1024px`, `castShadow=false`), swapping at `>= 150 m` (well past the shadow frustum) so there is zero visible LOD or shadow pop-in while cutting scene triangles by >50%.
  - **Three.js Toybox 3-Point Lighting:** High front-3/4 warm Key Sun (facing characters, never backlit!) + cool opposite sky/snow-bounce fill + warm rim light + `environmentIntensity ~0.92` + `2048×2048` `PCFSoftShadowMap` with `normalBias = 0.14` to eliminate sloped-terrain shadow striping.
