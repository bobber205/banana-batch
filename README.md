# banana-batch

Reusable **Gemini Media CLI** for personal projects (games, macOS apps, web projects) — covering **Nano Banana 3** (2D sprites & art), **Lyria 3** (music & stingers), and **Gemini TTS** (voices & announcer lines) using one `GEMINI_API_KEY`.

- **2D Sprites (`gemini-nano-banana-3`):** **50% cheaper** via the Gemini Batch API (`submit` → `status` → `fetch`), shared `style` + multimodal `styleReference` for consistency, and zero-halo offline `#FF00FF` chroma-keying + strip slicing + 2x WebP export (`export`).
- **Music & Jingles (`lyria-3-clip-preview` / `lyria-3-pro-preview` / `lyria-3.5`):** Parallel stereo MP3 generation for title themes, stage loops, ambient beds, and musical stingers (`music`).
- **Voice & Announcer Lines (`gemini-2.5-flash-preview-tts` / `gemini-3.8-flash-tts`):** Single-speaker and multi-speaker dialogue/callouts with automatic raw `audio/L16` PCM → playable `.wav` wrapping (`tts`).
- **Zero SDK dependencies:** pure Python 3 stdlib + `Pillow` (for local WebP sprite export).

## Setup

```sh
chmod +x banana_batch.py
ln -sf "$PWD/banana_batch.py" ~/.local/bin/banana-batch

# Store your Gemini API key once (never committed)
mkdir -p ~/.config/banana-batch
echo 'GEMINI_API_KEY=your-key-here' > ~/.config/banana-batch/.env
chmod 600 ~/.config/banana-batch/.env
```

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

- **Models:** `lyria-3-clip-preview` (`$0.04` per 30s clip, fast ~10–15s), `lyria-3-pro-preview` or `lyria-3.5` (`$0.08` per full ~3 min track).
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

## Tests

```sh
python3 -m unittest discover -s tests -v
```
