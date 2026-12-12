# banana-batch

Reusable **Nano Banana 3** (`gemini-nano-banana-3`) **Batch API** & 2D sprite export pipeline for personal projects (games, macOS apps, web projects).

- **50% cheaper** via the Gemini Batch API (`submit` → `status` → `fetch`)
- **Style consistency** via shared `style` prompt + optional multimodal `styleReference` image attached to every request
- **Zero-halo sprite export** (`export`): global `#FF00FF` chroma-keying (including interior handle/branch holes), 2px fringe despill, column-run horizontal strip slicing, baseline alignment, and 2x WebP + `manifest.json`
- **Zero SDK dependencies**: pure Python 3 stdlib + `Pillow` (for local WebP export)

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

# Re-run local chroma-keying & WebP export anytime (offline, $0):
banana-batch export examples/lovely-arlen.json
```

## Pricing Reference (`gemini-nano-banana-3`)

| Resolution | Standard | Batch API (50% off) |
| --- | --- | --- |
| 1K (1,120 img tokens) | ~$0.041 / image | **~$0.021 / image** |
| 2K (1,680 img tokens) | ~$0.058 / image | **~$0.029 / image** |
| 4K (3,780 img tokens) | ~$0.121 / image | **~$0.061 / image** |

*(Includes typical ~1,000 thinking tokens.)*

## Tests

```sh
python3 -m unittest discover -s tests -v
```
