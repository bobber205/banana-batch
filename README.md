# banana-batch

Reusable **Gemini Media CLI** for personal projects (games, macOS apps, web projects) — covering **Nano Banana 3** (2D sprites & art), **Lyria 3** (music & stingers), and **Gemini TTS** (voices & announcer lines) using one `GEMINI_API_KEY`.

- **2D Sprites (`gemini-nano-banana-3`):** **50% cheaper** via the Gemini Batch API (`submit` → `status` → `fetch`), shared `style` + multimodal `styleReference` for consistency, and zero-halo offline `#FF00FF` chroma-keying + strip slicing + 2x WebP export (`export`).
- **3D Meshes (`mesh` / `glb` via GCP Cloud Run Blackwell / L4):** Convert `banana-batch` PNGs into high-detail PBR `.glb` 3D models on zero-idle serverless GPUs (`$0/hr` idle) — supporting **Microsoft TRELLIS.2-4B** (`1024_cascade` / `1536_cascade`, `0.5× NVIDIA RTX PRO 6000` 48 GB VRAM, recommended!), **Tencent Hunyuan3D-2.1**, and legacy **TRELLIS-1** (`NVIDIA L4`), with multi-model single-boot batching, automatic core-glTF JPEG packing, 4-angle + 2× face Blender previews (`--preview`), and built-in job monitoring (`mesh-status` & `monitor`).
- **Music & Jingles (`lyria-3-clip-preview` / `lyria-3-pro-preview` / `lyria-3.5`):** Parallel stereo MP3 generation for title themes, stage loops, ambient beds, and musical stingers (`music`).
- **Voice & Announcer Lines (`gemini-2.5-flash-preview-tts` / `gemini-3.8-flash-tts`):** Single-speaker and multi-speaker dialogue/callouts with automatic raw `audio/L16` PCM → playable `.wav` wrapping (`tts`).
- **Zero SDK dependencies:** pure Python 3 stdlib + `Pillow` (for local WebP sprite export).

## Setup & Switching API Keys / Recreating on a New GCP Account

```sh
chmod +x banana_batch.py
ln -sf "$PWD/banana_batch.py" ~/.local/bin/banana-batch

# 1. Save or switch your GEMINI_API_KEY (and optional GCP defaults) cleanly with chmod 600:
banana-batch setup --api-key "YOUR_NEW_GEMINI_API_KEY"
banana-batch credits   # $0.00 preflight check

# Tip: Maintain multiple API keys / accounts via --env-file profiles!
banana-batch --env-file ~/.config/banana-batch/other-account.env setup --api-key "OTHER_KEY"
banana-batch --env-file ~/.config/banana-batch/other-account.env submit assets.json
```

### Recreate the Entire Zero-Idle Blackwell 3D Server on Any New GCP Project (1 Command)

If you ever move to a new Google account, new GCP project, or fresh Mac, `banana-batch setup-gcp` recreates the entire 3D infrastructure automatically (enables APIs, creates Artifact Registry + GCS bucket, uploads the hot-patchable runner script, caches HF weights offline in GCS, builds the Blackwell Docker image on Cloud Build, deploys the `$0/hr` idle Cloud Run `0.5× RTX PRO 6000` job, and saves your defaults into `.env`):

```sh
# Preview every exact command first (offline, $0):
banana-batch setup-gcp --project YOUR_NEW_GCP_PROJECT --dry-run

# Recreate everything (default engine: trellis2 Blackwell; also supports --engine hunyuan3d | trellis1):
gcloud auth login
uvx --from huggingface_hub hf auth login   # one-time for Meta DINOv3 (trellis2 only)
banana-batch setup-gcp --project YOUR_NEW_GCP_PROJECT --api-key "YOUR_NEW_GEMINI_API_KEY"
```

*(Optional flags: `--bucket <name>`, `--ar-repo <name>`, `--skip-weights`, `--skip-build`, `--env-file <profile.env>`.)*

### Billing & Prepay Gotchas

- **Prepay wallet vs. Monthly Spend Cap:** AI Studio requires a positive **Prepay** balance (separate from the Monthly Spend Cap). If it hits `$0`, `submit` and `credits` return `HTTP 402`. Top-ups can take 1–2 minutes to propagate.
- **GCP Credits:** Google Developer Program `$10` credits are eligible for Gemini API and apply automatically first; the `$300` GCP Free Trial credit is **not** applicable to AI Studio (GCP/Vertex AI only).
- **No balance API:** Google does not expose an exact dollar balance endpoint via API key — `banana-batch credits` does a `$0.00` preflight check (model lookup + 2-byte Files API upload & immediate delete) to catch `HTTP 402` before submitting a batch.
- **Temp batch files:** `submit` writes `.banana-batch-requests.jsonl` and `.banana-batch-job.json` next to your manifest; add `.banana-batch-*` to your project's `.gitignore` (or delete them after `fetch`).

## Workflow

```sh
# 0. Zero-cost preflight check (verifies API key, model, and active credits)
banana-batch credits

# 1. Preview Standard vs Batch (50% off) cost before spending
banana-batch estimate examples/lovely-arlen.json

# 2. Submit an async 50%-off Batch API job
banana-batch submit examples/lovely-arlen.json

# 3. Check progress
banana-batch status examples/.banana-batch-job.json

# 4. Download raw masters, print exact cost, and export keyed WebP sprites
banana-batch fetch examples/.banana-batch-job.json --export

# Or run a small 1-3 asset test immediately on Standard tier:
banana-batch run-now examples/lovely-arlen.json --only prop-sheldon-house --export

# Re-run local chroma-keying & WebP/PNG export anytime (offline, $0):
banana-batch export examples/lovely-arlen.json
```

- **Multiple references:** `styleReference` (manifest or asset) accepts either a single path or a list of paths; per-asset `"references": [...]` appends extra images (e.g. a real-life photo) after the shared `styleReference`.
- **Pixel-art export:** Set `"pixelArt": true` (or `--pixel-art`) for contrast-aware downscaling that preserves 1px dark outlines with hard binary alpha, `"paletteReference"` to lock colors to a reference sheet, and `"format": "png"` for lossless sprites.

### Music & Jingles (`lyria-3`)

```sh
# Dry-run cost estimate (offline, $0):
banana-batch music examples/music.json --estimate

# Generate stereo MP3 tracks in parallel:
banana-batch music examples/music.json --workers 3
banana-batch music examples/music.json --only title-theme
```

- **Models:** `lyria-4` (`$0.10` per full 48 kHz stereo track), `lyria-3.5` / `lyria-3-pro-preview` (`$0.08` per full ~3 min track), `lyria-3-clip-preview` (`$0.04` per 30s clip, fast ~10–15s).
- **Best for:** Title themes, looping level music, ambient beds, musical victory/level-up stingers (set `"instrumental": true` for game loops; optionally pass `"imageReference"` to match a screenshot/mood board).
- **Not ideal for:** Dry one-shot SFX/foley (clicks, footsteps, hits, explosions) — Lyria always generates ~30s musical tracks; use Web Audio, local Stable Audio Open, or ElevenLabs SFX for dry one-shots.
- **No Batch API:** Lyria 3 only supports synchronous `generateContent` (no `batchGenerateContent`), so `--workers 3` runs clips in parallel.

### Voice & Announcer Lines (`gemini-tts`)

```sh
# Dry-run cost estimate (offline, $0):
banana-batch tts examples/tts.json --estimate

# Generate playable 24 kHz mono WAV clips in parallel:
banana-batch tts examples/tts.json --workers 4
banana-batch tts examples/tts.json --only announcer-ready-go
```

- **Models:** `gemini-2.5-flash-preview-tts` (`$0.50/1M` input, `$10/1M` audio output ≈ 25 tok/sec → `~$0.0003` per short callout), `gemini-3.8-flash-tts`, `gemini-3.8-flash-lite-tts`, `gemini-2.5-pro-preview-tts`.
- **Voices:** 30 prebuilt voices (e.g., `Puck`, `Kore`, `Fenrir`, `Charon`, `Aoede`, `Zephyr`). Direct emotion/pacing in plain English via `"style"` (e.g., `"Speak with energetic arcade announcer delivery:"`).
- **Multi-speaker:** Pass `"speakers": {"Guide": "Kore", "Player": "Puck"}` in a line entry and format `"text"` with `Guide: ...` / `Player: ...` lines.
- **Auto-WAV:** Gemini TTS returns headerless 16-bit LE PCM (`audio/L16; rate=24000`); `banana-batch tts` automatically wraps it in a standard RIFF/WAV header.

### 3D Meshes (`mesh` / `glb` via GCP Cloud Run Blackwell — TRELLIS.2 Default)

Convert transparent `banana-batch` front-3/4 PNG renders into high-detail PBR `.glb` 3D models using **Microsoft TRELLIS.2-4B (`1024_cascade`)** running on a private, zero-idle **Google Cloud Run Job** (`0.5× NVIDIA RTX PRO 6000` · 48 GB VRAM, scales immediately to `$0/hr` on exit). Also supports `--engine hunyuan3d` and legacy `--engine trellis1` (NVIDIA L4).

```sh
# Dry-run cost estimate (offline, $0):
banana-batch mesh examples/meshes.json --estimate

# Generate all models in ONE single GPU boot + JPEG-pack textures + 4-angle & 2x face Blender previews:
banana-batch mesh examples/meshes.json --preview

# Generate high-poly sculpts AND auto-run Stage 2+3 QuadriFlow retopo + High-to-Low PBR bake locally ($0):
banana-batch mesh examples/meshes.json --retopo --retopo-faces 3500 --preview

# Standalone local QuadriFlow retopo + tight-cage Cycles PBR bake + automatic OpenCV QA ($0):
banana-batch retopo raw/prop-chalet.glb -o public/models/prop-chalet.glb --target-faces 4500 --preview
banana-batch retopo raw/prop-pine-tree.glb -o public/models/prop-pine-tree.glb --target-faces 14000 --lod 2250 --clean-albedo
banana-batch retopo raw-dir/ -o game-ready/ --target-faces 2600

# Automated OpenCV Visual QA Ruler (4 locked angles + 2 holdout angles + Silhouette IoU + Diff Heatmap + Worst-Defect Zoom):
banana-batch qa raw/prop-ice-arch.glb public/models/prop-ice-arch.glb --holdout
banana-batch qa raw/edward-apose.glb public/models/edward-rigged.glb --normalize --holdout
banana-batch qa art/refs/sled-front34.png public/models/sled-costco-blue.glb --angle front34

# Generate a single model or switch engines:
banana-batch glb  examples/meshes.json --only hero-character --preview
banana-batch mesh examples/meshes.json --engine hunyuan3d --preview
banana-batch mesh examples/meshes.json --no-jpeg   # keep raw uncompressed PNG textures
```

#### 2-Track Studio 3D Pipeline (4-Stage PBR + Automated QuadriFlow Retopo & Bake)

Raw single-pass image-to-3D output bakes fine details (sugar crystals, tight stripes, specular highlights) into lumpy geometry and flat diffuse textures. Follow the **2-Track Studio Pipeline** for crisp real-time PBR lighting and 10×–20× smaller game assets:

- **Track A — Hard-Surface / Geometric Props** *(sleds, candy canes, gumdrops, bumpers, chevrons, signs, flags)*:
  1. **Clean Subdivision Geometry** in Blender (silky-smooth surfaces, zero AI lumpiness).
  2. **Crisp Unlit Albedo** (procedural or 2D UV texture — zero baked 2D highlights).
  3. **Separate Normal & Roughness Maps** baked to 1K PBR (e.g., Voronoi sugar-crystal normals + clearcoat vs. matte snow).
  4. **Real-Time Engine Lighting & IBL** (`PMREM` reflections, never baked lighting).
- **Track B — Organic Characters & Hero Sculpted Props** *(rigged characters, chalets, snowmen, pine trees, dioramas)*:
  1. **High-Poly Sculpt (`banana-batch mesh`):** Generate the ~95k–250k-tri sculpt on **TRELLIS.2-4B Blackwell**.
  2. **Automated Quad Retopo + High-to-Low PBR Bake (`banana-batch retopo` or `mesh --retopo`):** Runs local headless Blender (`$0`) to convert the sculpt into a watertight low-poly quad mesh (`Voxel Remesh` → `QuadriFlow`, with `--symmetry` for characters and automatic clean decimation fallback), unwraps non-overlapping UVs, zeroes source `Metallic` (preventing black albedo bakes from metallic exports), and bakes **Albedo + crevice AO, Tangent Normal, and Roughness** maps from the high-poly sculpt onto the low-poly mesh in Cycles (`use_selected_to_active=True`).
  3. **Skin & Rig on Uniform Quads:** Bind bones and vertex weights on the clean low-poly quad mesh so joints deform smoothly with zero pinching.

- **Recommended 3-stage recipe (proven on stylized Nintendo/Pixar toybox characters):**
  1. **2D Style-Locked Concept (`banana-batch submit`):** Generate bust portrait first, then lock a **single front-3/4 render** to that portrait on `#FF00FF` and chroma-key via `banana-batch fetch --export`.
  2. **Batched 3D PBR (`banana-batch mesh` · `trellis2` default):** Batch 2–5 models in one `trellis2-pro6000-job` boot (`1024_cascade`, `decimation: 100000`, `textureSize: 2048`, `steps: 12`, `seed: 42`) → `~$0.08–$0.12/model`. Automatically clears `PYTORCH_CUDA_ALLOC_CONF` for NVIDIA MIG `2g.48gb` and invokes `gcloud beta run jobs execute`.
  3. **Auto Web Packing & Blender QA (`--preview`):** Automatically repacks embedded 2K PNG textures inside each `.glb` to core glTF 2.0 JPEG (`quality=92`, `4:4:4`) — cutting file sizes in half (`~13.5 MB → ~5.5–6 MB`) with zero visible loss — and renders 4 studio angles + a 2× front-face close-up (`<outDir>/previews/`) in headless Blender for visual sign-off before wiring into your game.
- **Default GCP config:** Set `engine`, `project`, `region`, `job`, and `bucket` in `meshes.json`, via CLI flags (`--engine`, `--project`, `--region`, `--job`, `--bucket`), or once in `~/.config/banana-batch/.env` (`BANANA_GCP_PROJECT`, `BANANA_GCP_REGION`, `BANANA_GCP_JOB`, `BANANA_GCP_BUCKET`).
- **Reusable Cloud Run containers:** Source lives in `gcp/trellis2-job/` (recommended), `gcp/hunyuan3d-job/`, and `gcp/trellis-job/` (`Dockerfile`, `cloudbuild.yaml`, `run_job.py`). Runner scripts execute from GCS (`/mnt/gcs/scripts/`) so updates take 2 seconds with zero Docker rebuild.
- **Cost guardrails:** Cloud Run Jobs have **no public URL**, scale to **0** immediately (`$0/hr` idle), and deploy with `--no-gpu-zonal-redundancy --max-retries=0` plus a GCP Billing Budget alert (`--credit-types-treatment=exclude-all-credits`).

#### Monitoring Running Jobs (`mesh-status` & `monitor`)

Track active or completed 3D GPU runs, Docker Cloud Builds, estimated costs, and local 2D Gemini batch jobs directly from `banana-batch`:

```sh
# Quick terminal check of Cloud Run 3D executions, elapsed time, est. cost & latest container progress logs:
banana-batch mesh-status
banana-batch mesh-status --engine hunyuan3d --limit 5 --logs 30

# Launch a live auto-refreshing local web dashboard (Cloud Run 3D jobs + Cloud Builds + local 2D batches):
banana-batch monitor --port 5174
```

#### Lessons Learned: Portrait-First Style Locking for 3D Characters

When turning real-life photos into stylized 3D game characters (e.g., *Link's Awakening* / Nintendo toybox vinyl figures), **do NOT generate the full-body character directly from the raw photo in one step** — heavy outfit + prop prompts cause the image model to drift back toward realistic/Pixar facial features (white sclera, eyelashes, realistic skin) that clash with stylized HUD portraits.

Instead, follow this 3-stage recipe (all 2D renders via 50%-off `banana-batch submit`):

1. **Bust Portrait First (`<char>-portrait`):** Generate the head-and-shoulders portrait from `[styleReference, real_photo]` first. Put explicit face/eye rules **directly inside the asset prompt** (not just manifest-level `style`), e.g. *"pure solid glossy black vertical oval button eyes with ZERO white sclera and ZERO eyelashes"*.
2. **Full-Body Hero Locked to the Portrait (`<char>-front34`):** Pass **both** the world/pose anchor **and** `<char>-portrait.jpg` in `styleReference`, plus the raw photo in `references` for lower-body outfit details, and repeat the exact eye/face rules inside the asset prompt.
3. **Locked Multi-View Views (Optional):** Never generate back/side views independently from the raw photo — lock `styleReference` to the approved `<char>-front34.jpg` so proportions, props, and hood/hair align verbatim before calling `banana-batch mesh`.

## Pricing Reference

### Images (`gemini-nano-banana-3`)

| Resolution | Standard | Batch API (50% off) |
| --- | --- | --- |
| 1K (1,120 img tokens) | ~$0.045 / image | **~$0.023 / image** |
| 2K (1,680 img tokens) | ~$0.062 / image | **~$0.031 / image** |
| 4K (3,780 img tokens) | ~$0.125 / image | **~$0.063 / image** |

*(Includes empirical ~1,500 thinking tokens + ~1,120 input tokens when `styleReference` is attached.)*

### Music (`lyria-3`) & Speech (`gemini-tts`)

| Model | Billing | Typical Cost |
| --- | --- | --- |
| `lyria-3-clip-preview` | Flat per 30s stereo MP3 | **$0.04 / clip** |
| `lyria-3-pro-preview` / `lyria-3.5` | Flat per full track (~3 min) | **$0.08 / song** |
| `gemini-2.5-flash-preview-tts` | `$0.50/1M` in, `$10/1M` audio out (~25 tok/s) | **~$0.0003–$0.001 / line** |

#### Lessons Learned: Next-Gen Blackwell 3D Engines (`TRELLIS.2-4B` vs. `Hunyuan3D-2.1` vs. `TRELLIS-1`)

Real-world head-to-head testing on stylized Nintendo/toybox characters (`edward-front34.png`) on **`0.5× NVIDIA RTX PRO 6000 Blackwell`** (`48 GB VRAM`, `us-central1`) produced clear winners and critical engineering rules:

1. **Engine Winner — Microsoft `TRELLIS.2-4B` (`gcp/trellis2-job/`):**
   - **Why it won decisively:** `1024³–1536³` O-Voxel geometry + native PBR predictor preserved chunky quilted puffer jackets, silver zippers, 3D sculpted boot laces & treads, crisp spiky hair tufts, and soft matte skin/fabric roughness out of the box (zero glossy plastic glare).
   - **Why `Hunyuan3D-2.1` (`gcp/hunyuan3d-job/`) lost on stylized toybox art:** Its PBR painter over-estimated shininess on stylized highlights (`roughness ~0.15–0.25`, giving skin/jackets a wet-plastic sheen) and its 40k-tri remesh smoothed out puffy clothing baffles and boots. *(Still useful if you ever need lighter 40k-tri watertight meshes with zero HF gating — and Three.js roughness clamping `>= 0.72` fixes the shine.)*
   - **Why legacy `TRELLIS-1` (`gcp/trellis-job/`) is retired for hero characters:** Its internal `64³` voxel cap + baked splat textures causes clay-like/melted faces and hair even at 2048px.

2. **`1024_cascade` vs. `1536_cascade` & 2D Input Hygiene:**
   - **3/4 perspective inputs only:** Flat orthographic 2D art (e.g., head-on windmill blades) causes 3D generators to extrude flat dark boxes; always generate 3/4 perspective concept views with real depth cues.
   - **Separate 3D geometry from 2D text/decals:** Single-image 3D models excel at bold chunky geometry, stripes, and bevels, but warp painted typography and fine painted icons (e.g., `START`/`FINISH` banner letters or painted ramp arrows). Always generate 3D concepts with **blank, text-free, icon-free signboards/decks** and generate crisp flat 2D signboard/decal graphics separately via `banana-batch submit` to apply in your engine!
   - **Check tiny 2D facial details before `1536_cascade`:** `1536_cascade` is so high-resolution that tiny 4–8 px dark notches in 2D art (like a small gap between cartoon front teeth) can get over-sculpted into an unintended upper-lip notch! Either smooth tiny dark gaps in the 2D mouth crop first, or batch `1024_cascade` + 2 `1536_cascade` seeds in **one** GPU boot (`+$0.05` per extra variant).
   - **Default to `1024_cascade` for stylized toybox characters:** Head-to-head 2× face zooms proved `1024_cascade` beats `1536_cascade` on smooth stylized Nintendo/Pixar figures — brighter teeth, warmer shallower smile, crisp glossy eye catchlights, fuller eyebrows, solid wooden struts, **30% faster** (`~101s` vs `~148s`), and fits completely resident on 48 GB VRAM (`low_vram=False`). Reserve `1536_cascade` for gritty photoreal assets (and always set `low_vram=True` for multi-model `1536_cascade` batches on 48 GB VRAM so `CuMesh` decode doesn't OOM).
   - **GLB web optimization:** Re-encoding TRELLIS.2's embedded `2048×2048` PNG textures to core glTF `image/jpeg` (`quality=92`, `4:4:4`) shrinks GLBs by >50% (`13.6 MB → 6.0 MB`) with zero visible loss and 100% browser compatibility.

3. **Cloud Run Blackwell (`0.5× RTX PRO 6000`) & Cloud Build Gotchas (Already Baked Into `gcp/*/run_job.py`):**
   - **Fractional GPU requires `gcloud beta`:** Deploy with `gcloud beta run jobs deploy ... --gpu=0.5 --gpu-type=nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --cpu=10 --memory=40Gi --max-retries=0`.
   - **NVIDIA MIG `2g.48gb` crash fix:** Fractional `0.5×` RTX PRO 6000 runs as an NVIDIA MIG slice, which does **not** support CUDA VMM. You **MUST** unset `PYTORCH_CUDA_ALLOC_CONF` (`expandable_segments:True` crashes with `RuntimeError: CUDA driver error: operation not supported` on first `.to("cuda")`).
   - **Never `mmap` weights directly over GCSFuse:** `safetensors` / `torch.load` random seeks over GCSFuse stall for 15–20 minutes! Instead, parallel-stage **only required checkpoints** (`ThreadPoolExecutor(8)` × `16 MB` sequential reads — skipping unused `shape_enc`/`tex_enc` and duplicate `pytorch_model.bin`) into `/tmp`, load onto GPU VRAM (`low_vram=False`), and immediately delete `/tmp/hf` (or use two-phase staging for Hunyuan3D: Shape → free `/tmp` → Paint).
   - **Cloud Build `E2_HIGHCPU_8` (8 GB RAM) limits:** Always keep `MAX_JOBS=2` (`MAX_JOBS=3` OOM-thrashes `nvcc` while compiling `CuMesh`), target `TORCH_CUDA_ARCH_LIST="12.0"` only for Blackwell, and never `import flex_gemm` in CPU-only Dockerfile build checks (it calls `torch.cuda.get_device_name()` on import).
   - **Ungated `BiRefNet` swap + offline GCS cache:** Patch `pipeline.json` in `/tmp` from gated `briaai/RMBG-2.0` → ungated `ZhengPeng7/BiRefNet`. Only `facebook/dinov3-vitl16-pretrain-lvd1689m` needs a one-time HF approval, after which all weights run offline from GCS forever.
   - **Hot-patchable runners:** Run `exec python /mnt/gcs/scripts/run_job_v2.py` from GCS so runner logic tweaks take 2 seconds and `$0` without rebuilding Docker images.

### 3D Meshes Pricing (`mesh` / `glb` on GCP Cloud Run)

| Resource | Billing | Typical Cost |
| --- | --- | --- |
| Active Blackwell Job (`0.5× RTX PRO 6000` · 48 GB VRAM · 10 vCPU · 40 GiB) | `~$0.00045 / sec` (`~$0.027 / min`, scales to 0 on exit) | **~$0.08–$0.14 / `.glb`** (batched 3–5 models) |
| Active Legacy L4 Job (`1× L4 non-zonal`, `4 vCPU`, `16 GiB`) | `~$0.00029 / sec` (scales to 0 on exit) | **~$0.04–$0.10 / `.glb`** |
| Idle compute | Scaled to zero | **$0.00 / month** |
| Single Blackwell engine storage (AR image + GCS weights) | Storage only (deletable anytime) | **~$1.40–$1.60 / month** |

## Tests

```sh
python3 -m unittest discover -s tests -v
```
