#!/usr/bin/env python3
"""
banana-batch: Reusable Nano Banana 3 (Gemini Image) Batch API & sprite pipeline CLI.

Supports:
  - estimate : Show exact Standard vs Batch (50% off) cost before spending
  - submit   : Upload JSONL + submit an async Gemini Batch API job (50% off)
  - status   : Poll an existing batch job
  - fetch    : Download batch results, extract raw images, print exact cost, optionally export WebPs
  - run-now  : Run synchronously on Standard tier (fast parallel worker pool) for small tests
  - export   : Locally key #FF00FF magenta (including interior holes), despill, slice strips, export WebP + manifest.json

Zero external dependencies beyond Pillow (PIL) for the local `export` step.
"""
from __future__ import annotations

import argparse
import base64
import getpass
import io
import json
import mimetypes
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

API_BASE = "https://generativelanguage.googleapis.com"
DEFAULT_MODEL = "gemini-nano-banana-3"
DEFAULT_MUSIC_MODEL = "lyria-3-clip-preview"
DEFAULT_TTS_MODEL = "gemini-2.5-flash-preview-tts"
DEFAULT_GCP_REGION = "us-central1"
DEFAULT_MESH_ENGINE = "trellis2"
DEFAULT_GCP_JOB = "trellis2-pro6000-job"

# Estimated GCP Cloud Run GPU billing rates (USD/sec, non-zonal, $0/hr idle)
# L4: 1x L4 + 4 vCPU + 16 GiB RAM ≈ $0.00029/s
# Blackwell: 0.5x RTX PRO 6000 (48 GB VRAM MIG) + 10 vCPU + 40 GiB RAM ≈ $0.00045/s
GCP_L4_COST_PER_SEC = 0.00029
GCP_PRO6000_COST_PER_SEC = 0.00045
MESH_EST_SECS_SINGLE_WARM = 110.0
MESH_EST_SECS_MULTI_WARM = 135.0

MESH_ENGINES: dict[str, dict] = {
    "trellis2": {
        "label": "TRELLIS.2-4B Blackwell (0.5x RTX PRO 6000 · 48 GB VRAM)",
        "default_job": "trellis2-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "rate_per_sec": GCP_PRO6000_COST_PER_SEC,
        "startup_sec": 340.0,  # parallel /tmp staging (16.6 GB) + pipeline load
        "per_model_sec": {"512": 45.0, "1024_cascade": 85.0, "1536_cascade": 165.0},
    },
    "pixal3d": {
        "label": "Pixal3D Blackwell (0.5x RTX PRO 6000 · 48 GB VRAM)",
        "default_job": "pixal3d-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "rate_per_sec": GCP_PRO6000_COST_PER_SEC,
        "startup_sec": 540.0,  # 1-file sequential GCS staging (22 GB) + pipeline load
        "per_model_sec": {"1024": 35.0, "1536": 50.0},
    },
    "hunyuan3d": {
        "label": "Hunyuan3D-2.1 Blackwell (0.5x RTX PRO 6000 · 48 GB VRAM)",
        "default_job": "hunyuan3d-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "rate_per_sec": GCP_PRO6000_COST_PER_SEC,
        "startup_sec": 340.0,  # two-phase parallel /tmp staging + pipeline loads
        "per_model_sec": {"default": 95.0},
    },
    "trellis1": {
        "label": "Legacy TRELLIS-1 L4 (1x NVIDIA L4 · 24 GB VRAM)",
        "default_job": "trellis-l4-job",
        "gcloud_prefix": ["gcloud"],
        "rate_per_sec": GCP_L4_COST_PER_SEC,
        "startup_sec": 0.0,
        "per_model_sec": {"single": MESH_EST_SECS_SINGLE_WARM, "multi": MESH_EST_SECS_MULTI_WARM},
    },
}

# Flat per-track pricing (USD) for Lyria music generation (no Batch API)
MUSIC_PRICING = {
    "lyria-3-clip-preview": 0.04,
    "lyria-3-pro-preview": 0.08,
    "lyria-3.5": 0.08,
    "lyria-4": 0.10,
}

# Token pricing per 1M tokens (USD) for Gemini TTS (~25 audio tokens/sec)
TTS_PRICING = {
    "gemini-2.5-flash-preview-tts": {"input": 0.50, "audio": 10.00},
    "gemini-2.5-pro-preview-tts": {"input": 1.00, "audio": 20.00},
    "gemini-3.8-flash-tts": {"input": 0.50, "audio": 10.00},
    "gemini-3.8-flash-lite-tts": {"input": 0.25, "audio": 5.00},
}

# Paid-tier pricing per 1M tokens (USD) for gemini-nano-banana-3
PRICING = {
    "gemini-nano-banana-3": {
        "standard": {"input": 1.50, "thinking": 7.50, "image": 30.00},
        "batch": {"input": 0.75, "thinking": 3.75, "image": 15.00},
    },
    "gemini-3.1-flash-image": {
        "standard": {"input": 0.50, "thinking": 3.00, "image": 60.00},
        "batch": {"input": 0.25, "thinking": 1.50, "image": 30.00},
    },
}

RESOLUTION_TOKENS = {
    "1K": 1120,
    "2K": 1680,
    "4K": 3780,
    "8K": 11340,
}

CHROMA_SUFFIX = (
    "on a completely flat, solid, uniform bright magenta (#FF00FF) chroma-key background "
    "with NO ground shadow, NO gradient, NO grid lines, NO border, and NO text."
)


def load_env_value(var_name: str, env_file: str | None = None) -> str | None:
    if os.environ.get(var_name):
        return os.environ[var_name].strip()
    candidates = []
    if env_file:
        candidates.append(Path(env_file))
    candidates.extend([
        Path.cwd() / ".env.local",
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env.local",
        Path.home() / ".config" / "banana-batch" / ".env",
    ])
    prefix = f"{var_name}="
    for path in candidates:
        if path.is_file():
            for line in path.read_text().splitlines():
                s = line.strip()
                if s.startswith(prefix):
                    val = s.split("=", 1)[1].strip().strip("\"'")
                    if val:
                        return val
    return None


def load_api_key(env_file: str | None = None) -> str:
    val = load_env_value("GEMINI_API_KEY", env_file)
    if val:
        return val
    raise SystemExit(
        "Missing GEMINI_API_KEY. Set it in your environment, pass --env-file, or place it in ~/.config/banana-batch/.env"
    )


def load_manifest(path: Path) -> tuple[dict, Path]:
    data = json.loads(path.read_text())
    return data, path.resolve().parent


def select_assets(manifest: dict, only: str | None) -> list[dict]:
    assets = list(manifest.get("assets", []))
    if only:
        wanted = {name.strip() for name in only.split(",") if name.strip()}
        assets = [a for a in assets if a["name"] in wanted]
    return assets


def build_prompt(manifest: dict, asset: dict) -> str:
    parts = [asset["prompt"].strip()]
    use_chroma = asset.get("chroma", manifest.get("chroma", True))
    if use_chroma and asset.get("mode", "single") != "full":
        parts.append(CHROMA_SUFFIX)
    style = asset.get("style", manifest.get("style", "")).strip()
    if style:
        parts.append(style)
    return " ".join(parts)


def encode_image_part(image_path: Path) -> dict:
    mime, _ = mimetypes.guess_type(str(image_path))
    mime = mime or "image/jpeg"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return {"inlineData": {"mimeType": mime, "data": data}}


def _as_str_list(val) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val]
    return [str(v) for v in val if v]


def resolve_reference_paths(manifest: dict, manifest_dir: Path, asset: dict) -> list[Path]:
    """Return ordered, deduplicated reference image paths for an asset.

    - `asset.styleReference` (str or list[str]) overrides `manifest.styleReference` (str or list[str]).
    - `asset.references` (str or list[str]) appends additional per-asset images (e.g. a real-life photo)
      after the style reference(s).
    """
    base_refs = _as_str_list(asset.get("styleReference")) or _as_str_list(manifest.get("styleReference"))
    extra_refs = _as_str_list(asset.get("references"))
    seen: set[Path] = set()
    out: list[Path] = []
    for raw in base_refs + extra_refs:
        resolved = (manifest_dir / raw).resolve()
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def build_generate_request(
    manifest: dict,
    manifest_dir: Path,
    asset: dict,
    style_part: dict | list[dict] | None = None,
) -> dict:
    parts: list[dict] = []
    asset_style_refs = _as_str_list(asset.get("styleReference"))
    extra_refs = _as_str_list(asset.get("references"))
    seen: set[Path] = set()

    if asset_style_refs:
        for raw in asset_style_refs:
            p = (manifest_dir / raw).resolve()
            if p not in seen:
                seen.add(p)
                parts.append(encode_image_part(p))
    elif style_part is not None:
        if isinstance(style_part, list):
            parts.extend(style_part)
        else:
            parts.append(style_part)
        for raw in _as_str_list(manifest.get("styleReference")):
            seen.add((manifest_dir / raw).resolve())
    else:
        for raw in _as_str_list(manifest.get("styleReference")):
            p = (manifest_dir / raw).resolve()
            if p not in seen:
                seen.add(p)
                parts.append(encode_image_part(p))

    for raw in extra_refs:
        p = (manifest_dir / raw).resolve()
        if p not in seen:
            seen.add(p)
            parts.append(encode_image_part(p))

    parts.append({"text": build_prompt(manifest, asset)})

    image_cfg: dict = {}
    if asset.get("aspectRatio"):
        image_cfg["aspectRatio"] = asset["aspectRatio"]
    if asset.get("resolution") and asset["resolution"] != "1K":
        image_cfg["imageSize"] = asset["resolution"]

    gen_cfg: dict = {"responseModalities": ["IMAGE"]}
    if image_cfg:
        gen_cfg["imageConfig"] = image_cfg

    return {
        "contents": [{"parts": parts}],
        "generationConfig": gen_cfg,
    }


def compute_cost(model: str, tier: str, prompt_tokens: int, thinking_tokens: int, image_tokens: int) -> float:
    rates = PRICING.get(model, PRICING[DEFAULT_MODEL])[tier]
    return (
        prompt_tokens * rates["input"]
        + thinking_tokens * rates["thinking"]
        + image_tokens * rates["image"]
    ) / 1_000_000


def estimate_manifest(manifest: dict, assets: list[dict]) -> dict:
    model = manifest.get("model", DEFAULT_MODEL)
    est_std = 0.0
    est_batch = 0.0
    rows = []
    for a in assets:
        res = a.get("resolution", "1K").upper()
        img_tok = RESOLUTION_TOKENS.get(res, 1120)
        base_refs = _as_str_list(a.get("styleReference")) or _as_str_list(manifest.get("styleReference"))
        extra_refs = _as_str_list(a.get("references"))
        num_refs = len(dict.fromkeys(base_refs + extra_refs))
        prompt_tok = max(80, len(build_prompt(manifest, a)) // 4) + (1120 * num_refs)
        think_tok = 1500  # empirical average thinking tokens for Nano Banana 3 (measured ~1,546/img)
        c_std = compute_cost(model, "standard", prompt_tok, think_tok, img_tok)
        c_batch = compute_cost(model, "batch", prompt_tok, think_tok, img_tok)
        est_std += c_std
        est_batch += c_batch
        rows.append((a["name"], res, a.get("aspectRatio", "1:1"), c_std, c_batch))
    return {"model": model, "standard": est_std, "batch": est_batch, "rows": rows}


def api_json(url: str, key: str, payload: dict | None = None, method: str | None = None, timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"x-goog-api-key": key}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:500]}") from exc


def upload_jsonl_file(jsonl_path: Path, key: str) -> str:
    raw = jsonl_path.read_bytes()
    url = f"{API_BASE}/upload/v1beta/files?uploadType=media"
    req = urllib.request.Request(
        url,
        data=raw,
        method="POST",
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/jsonl",
            "X-Goog-Upload-Protocol": "raw",
            "X-Goog-Upload-File-Name": jsonl_path.name,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"File upload HTTP {exc.code}: {err[:500]}") from exc
    file_obj = body.get("file", body)
    name = file_obj.get("name")
    if not name:
        raise RuntimeError(f"Unexpected upload response: {body}")
    return name


def save_inline_image(response_body: dict, out_dir: Path, asset_name: str) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cand in response_body.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and inline.get("data"):
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/jpeg"
                ext = ".jpg" if ("jpeg" in mime or "jpg" in mime) else ".png"
                out_path = out_dir / f"{asset_name}{ext}"
                for old in (".jpg", ".jpeg", ".png", ".webp"):
                    if old != ext:
                        (out_dir / f"{asset_name}{old}").unlink(missing_ok=True)
                out_path.write_bytes(base64.b64decode(inline["data"]))
                return out_path
    return None


def cmd_estimate(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(Path(args.manifest))
    assets = select_assets(manifest, args.only)
    est = estimate_manifest(manifest, assets)
    print(f"Model: {est['model']} ({len(assets)} assets)")
    for name, res, ar, c_std, c_batch in est["rows"]:
        print(f"  {name:28s} {res:3s} {ar:5s}  standard=${c_std:.4f}   batch=${c_batch:.4f}")
    print(f"Estimated total -> Standard: ${est['standard']:.4f} | Batch API (50% off): ${est['batch']:.4f}")


def cmd_submit(args: argparse.Namespace) -> None:
    key = load_api_key(args.env_file)
    manifest_path = Path(args.manifest)
    manifest, manifest_dir = load_manifest(manifest_path)
    assets = select_assets(manifest, args.only)
    if not assets:
        raise SystemExit("No assets matched.")

    model = manifest.get("model", DEFAULT_MODEL)
    style_part = None
    manifest_style_refs = _as_str_list(manifest.get("styleReference"))
    if manifest_style_refs:
        style_part = [encode_image_part((manifest_dir / r).resolve()) for r in manifest_style_refs]

    jsonl_path = manifest_dir / ".banana-batch-requests.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for asset in assets:
            row = {
                "key": asset["name"],
                "request": build_generate_request(manifest, manifest_dir, asset, style_part),
            }
            f.write(json.dumps(row) + "\n")

    est = estimate_manifest(manifest, assets)
    print(f"Wrote {len(assets)} requests to {jsonl_path} (est. Batch cost ~${est['batch']:.4f})")
    uploaded_name = upload_jsonl_file(jsonl_path, key)
    print(f"Uploaded file: {uploaded_name}")

    payload = {
        "batch": {
            "display_name": args.name or f"banana-batch-{manifest_path.stem}",
            "input_config": {"file_name": uploaded_name},
        }
    }
    resp = api_json(f"{API_BASE}/v1beta/models/{model}:batchGenerateContent", key, payload=payload)
    job_name = resp.get("name")
    job_file = manifest_dir / ".banana-batch-job.json"
    job_meta = {
        "jobName": job_name,
        "model": model,
        "manifest": str(manifest_path.resolve()),
        "uploadedFile": uploaded_name,
        "assetCount": len(assets),
    }
    job_file.write_text(json.dumps(job_meta, indent=2) + "\n")
    print(f"Submitted batch job: {job_name}")
    print(f"Saved metadata to {job_file}")
    print(f"Check progress: banana-batch status {job_file}")


def resolve_job_meta(ref: str) -> tuple[str, dict]:
    p = Path(ref)
    if p.is_file():
        meta = json.loads(p.read_text())
        return meta["jobName"], meta
    return ref, {}


def cmd_status(args: argparse.Namespace) -> None:
    key = load_api_key(args.env_file)
    job_name, _ = resolve_job_meta(args.job)
    resp = api_json(f"{API_BASE}/v1beta/{job_name}", key)
    meta = resp.get("metadata", {})
    state = meta.get("state") or resp.get("state") or ("DONE" if resp.get("done") else "UNKNOWN")
    print(f"Job:   {job_name}")
    print(f"State: {state}")
    if "batchStats" in meta:
        print(f"Stats: {json.dumps(meta['batchStats'])}")


def cmd_fetch(args: argparse.Namespace) -> None:
    key = load_api_key(args.env_file)
    job_name, meta = resolve_job_meta(args.job)
    resp = api_json(f"{API_BASE}/v1beta/{job_name}", key)
    if not resp.get("done"):
        state = resp.get("metadata", {}).get("state", "IN_PROGRESS")
        raise SystemExit(f"Job is not finished yet (state: {state}). Run `banana-batch status` again later.")

    response_obj = resp.get("response", {})
    out_file = response_obj.get("responsesFile") or response_obj.get("responses_file")
    if not out_file:
        raise SystemExit(f"No responsesFile in completed job: {json.dumps(resp)[:500]}")

    manifest_path = Path(args.manifest or meta.get("manifest") or "")
    if not manifest_path.is_file():
        raise SystemExit("Pass --manifest <assets.json> so fetch knows where rawDir/outDir live.")
    manifest, manifest_dir = load_manifest(manifest_path)
    raw_dir = manifest_dir / manifest.get("rawDir", "art/raw")
    model = meta.get("model") or manifest.get("model", DEFAULT_MODEL)

    dl_url = f"{API_BASE}/download/v1beta/{out_file}:download?alt=media"
    dl_req = urllib.request.Request(dl_url, headers={"x-goog-api-key": key})
    with urllib.request.urlopen(dl_req, timeout=180) as dl:
        lines = dl.read().decode("utf-8").splitlines()

    tot_in = tot_think = tot_img = 0
    saved = 0
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        asset_name = item.get("key", f"item-{saved}")
        body = item.get("response", {})
        if "error" in item:
            print(f"ERR {asset_name}: {item['error']}")
            continue
        u = body.get("usageMetadata", {})
        tot_in += u.get("promptTokenCount", 0)
        tot_think += u.get("thoughtsTokenCount", 0)
        tot_img += u.get("candidatesTokenCount", 0)
        out_path = save_inline_image(body, raw_dir, asset_name)
        if out_path:
            saved += 1
            print(f"OK  {asset_name} -> {out_path}")

    cost = compute_cost(model, "batch", tot_in, tot_think, tot_img)
    print(f"Fetched {saved} images | tokens: in={tot_in} think={tot_think} img={tot_img} | Batch cost: ${cost:.4f}")
    if args.export:
        export_sprites_from_manifest(manifest, manifest_dir)


def cmd_run_now(args: argparse.Namespace) -> None:
    key = load_api_key(args.env_file)
    manifest_path = Path(args.manifest)
    manifest, manifest_dir = load_manifest(manifest_path)
    assets = select_assets(manifest, args.only)
    if not assets:
        raise SystemExit("No assets matched.")

    model = manifest.get("model", DEFAULT_MODEL)
    raw_dir = manifest_dir / manifest.get("rawDir", "art/raw")
    style_part = None
    manifest_style_refs = _as_str_list(manifest.get("styleReference"))
    if manifest_style_refs:
        style_part = [encode_image_part((manifest_dir / r).resolve()) for r in manifest_style_refs]

    def worker(asset: dict):
        req_body = build_generate_request(manifest, manifest_dir, asset, style_part)
        resp = api_json(f"{API_BASE}/v1beta/models/{model}:generateContent", key, payload=req_body, timeout=150)
        out_path = save_inline_image(resp, raw_dir, asset["name"])
        return asset["name"], out_path, resp.get("usageMetadata", {})

    tot_in = tot_think = tot_img = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(worker, a): a["name"] for a in assets}
        failed = []
        for fut in as_completed(futs):
            try:
                name, out_path, u = fut.result()
            except Exception as exc:
                failed.append(futs[fut])
                print(f"ERR {futs[fut]:26s} -> {exc}")
                continue
            pin = u.get("promptTokenCount", 0)
            th = u.get("thoughtsTokenCount", 0)
            img = u.get("candidatesTokenCount", 0)
            tot_in += pin
            tot_think += th
            tot_img += img
            c = compute_cost(model, "standard", pin, th, img)
            print(f"OK  {name:26s} -> {out_path.name if out_path else 'NONE'} | ${c:.4f}")

    total = compute_cost(model, "standard", tot_in, tot_think, tot_img)
    print(f"TOTAL ({len(assets) - len(failed)}/{len(assets)} assets, Standard tier): ${total:.4f}")
    if args.export:
        export_sprites_from_manifest(manifest, manifest_dir)
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")


# --- Local Pillow chroma-key, despill, column-run strip slicing, and 2x WebP exporter ---

def is_magenta_bg(r: int, g: int, b: int) -> bool:
    return (min(r, b) - g) > 70 and r > 130 and b > 130 and g < 145


def key_magenta(img):
    rgba = img.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    bg = bytearray(w * h)
    for y in range(h):
        row = y * w
        for x in range(w):
            r, g, b, _ = px[x, y]
            if is_magenta_bg(r, g, b):
                bg[row + x] = 1
                px[x, y] = (0, 0, 0, 0)

    fringe = set()
    for y in range(h):
        row = y * w
        for x in range(w):
            if not bg[row + x]:
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < w and 0 <= ny < h and bg[ny * w + nx]:
                        fringe.add((x, y))
                        break
    fringe2 = set(fringe)
    for x, y in fringe:
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < w and 0 <= ny < h and not bg[ny * w + nx]:
                fringe2.add((nx, ny))

    for x, y in fringe2:
        r, g, b, a = px[x, y]
        m_excess = min(r, b) - g
        if m_excess > 24:
            nr = min(r, g + 20)
            nb = min(b, g + 20)
            na = int(a * max(0.0, 1.0 - (m_excess - 24) / 70.0))
            px[x, y] = (nr, g, nb, na)
    return rgba


def trim_alpha(img, pad: int = 2):
    bbox = img.getbbox()
    if not bbox:
        return img
    x0, y0, x1, y1 = bbox
    w, h = img.size
    return img.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))


def find_horizontal_runs(rgba, min_width: int = 8) -> list[tuple[int, int]]:
    w, h = rgba.size
    alpha = rgba.getchannel("A")
    px = alpha.load()
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        has_ink = any(px[x, y] > 16 for y in range(h))
        if has_ink and not in_run:
            start = x
            in_run = True
        elif not has_ink and in_run:
            if x - start >= min_width:
                runs.append((start, x))
            in_run = False
    if in_run and w - start >= min_width:
        runs.append((start, w))
    return runs


def _luma(r: int, g: int, b: int) -> float:
    return 0.299 * r + 0.587 * g + 0.114 * b


def pixelize_rgba(img, target_w: int, target_h: int):
    """Contrast-aware pixel-art downscaler: preserves dark 1px outlines & sharp highlights with hard binary alpha."""
    from PIL import Image

    rgba = img.convert("RGBA")
    sw, sh = rgba.size
    if sw == target_w and sh == target_h:
        return rgba
    src = rgba.load()
    out = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    dst = out.load()

    for ty in range(target_h):
        y0 = int(ty * sh / target_h)
        y1 = max(y0 + 1, int((ty + 1) * sh / target_h))
        for tx in range(target_w):
            x0 = int(tx * sw / target_w)
            x1 = max(x0 + 1, int((tx + 1) * sw / target_w))
            total = (x1 - x0) * (y1 - y0)
            opaque = []
            for sy in range(y0, min(sh, y1)):
                for sx in range(x0, min(sw, x1)):
                    r, g, b, a = src[sx, sy]
                    if a >= 128:
                        opaque.append((_luma(r, g, b), r, g, b))
            if len(opaque) * 100 < total * 42:
                continue
            opaque.sort(key=lambda t: t[0])
            med = opaque[len(opaque) // 2]
            dark = opaque[0]
            bright = opaque[-1]
            # Anchor dark outline pixels so 1px linework never disappears on downscale
            if (med[0] - dark[0]) > 38.0 and dark[0] < 92.0:
                chosen = dark
            elif (bright[0] - med[0]) > 55.0 and bright[0] > 205.0:
                chosen = bright
            else:
                chosen = med
            dst[tx, ty] = (chosen[1], chosen[2], chosen[3], 255)
    return out


def extract_palette(ref_path: Path) -> list[tuple[int, int, int]]:
    """Extract unique opaque RGB colors from a reference sprite sheet."""
    from PIL import Image

    rgba = Image.open(ref_path).convert("RGBA")
    colors = set()
    pixels = rgba.get_flattened_data() if hasattr(rgba, "get_flattened_data") else rgba.getdata()
    for r, g, b, a in pixels:
        if a >= 128:
            colors.add((r, g, b))
    return sorted(colors)


def lock_palette(rgba, palette: list[tuple[int, int, int]]):
    """Snap every opaque pixel to its perceptually nearest RGB color in `palette`."""
    if not palette:
        return rgba
    out = rgba.copy()
    w, h = out.size
    px = out.load()
    cache: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for y in range(h):
        for x in range(w):
            r, g, b, a = px[x, y]
            if a < 128:
                px[x, y] = (0, 0, 0, 0)
                continue
            key = (r, g, b)
            mapped = cache.get(key)
            if mapped is None:
                best = palette[0]
                best_d = 10**12
                for pr, pg, pb in palette:
                    dr = r - pr
                    dg = g - pg
                    db = b - pb
                    d = 2 * dr * dr + 4 * dg * dg + 3 * db * db
                    if d < best_d:
                        best_d = d
                        best = (pr, pg, pb)
                cache[key] = best
                mapped = best
            px[x, y] = (mapped[0], mapped[1], mapped[2], 255)
    return out


def resize_sprite(rgba, target_w: int, target_h: int, pixel_art: bool = False):
    from PIL import Image

    if pixel_art:
        return pixelize_rgba(rgba, target_w, target_h)
    return rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)


def process_strip(rgba, frames: int, target_h: int, pixel_art: bool = False, cell_w_override: int = 0):
    from PIL import Image

    w, h = rgba.size
    runs = find_horizontal_runs(rgba)
    cells = []
    if len(runs) == frames:
        for x0, x1 in runs:
            cells.append(trim_alpha(rgba.crop((max(0, x0 - 2), 0, min(w, x1 + 2), h)), pad=2))
    else:
        cw = w / frames
        for i in range(frames):
            cells.append(trim_alpha(rgba.crop((round(i * cw), 0, round((i + 1) * cw), h)), pad=2))

    max_w = max(c.size[0] for c in cells)
    max_h = max(c.size[1] for c in cells)
    scale = target_h / max_h
    out_cw = cell_w_override if cell_w_override > 0 else max(1, round(max_w * scale))
    sheet = Image.new("RGBA", (out_cw * frames, target_h), (0, 0, 0, 0))
    for i, c in enumerate(cells):
        rw = max(1, round(c.size[0] * scale))
        rh = max(1, round(c.size[1] * scale))
        resized = resize_sprite(c, rw, rh, pixel_art=pixel_art)
        sheet.paste(resized, (i * out_cw + (out_cw - rw) // 2, target_h - rh), resized)
    return sheet, out_cw, target_h


def export_sprites_from_manifest(manifest: dict, manifest_dir: Path, force_pixel_art: bool = False, fmt_override: str | None = None) -> dict:
    from PIL import Image

    raw_dir = manifest_dir / manifest.get("rawDir", "art/raw")
    out_dir = manifest_dir / manifest.get("outDir", "sprites")
    out_dir.mkdir(parents=True, exist_ok=True)
    quality = int(manifest.get("webpQuality", 86))
    default_pixel_art = force_pixel_art or bool(manifest.get("pixelArt", False))
    default_fmt = (fmt_override or manifest.get("format", "png" if default_pixel_art else "webp")).lower()
    palette_cache: dict[str, list[tuple[int, int, int]]] = {}
    out_manifest: dict[str, dict] = {}
    total_bytes = 0

    for asset in manifest.get("assets", []):
        name = asset["name"]
        raw_path = next((raw_dir / f"{name}{ext}" for ext in (".jpg", ".jpeg", ".png", ".webp") if (raw_dir / f"{name}{ext}").exists()), None)
        if not raw_path:
            print(f"SKIP {name}: not found in {raw_dir}")
            continue
        img = Image.open(raw_path)
        crop_bottom = float(asset.get("cropBottom", 0.0))
        if crop_bottom > 0:
            w, h = img.size
            img = img.crop((0, 0, w, round(h * (1.0 - crop_bottom))))

        mode = asset.get("mode", "single")
        frames = int(asset.get("frames", 1))
        target_h = int(asset.get("height", 256))
        pixel_art = force_pixel_art or bool(asset.get("pixelArt", default_pixel_art))
        fmt = (fmt_override or asset.get("format", default_fmt)).lower()

        if mode == "full":
            rgba = img.convert("RGBA")
            w, h = rgba.size
            out = resize_sprite(rgba, max(1, round(w * (target_h / h))), target_h, pixel_art=pixel_art)
            fw, fh = out.size
        elif mode == "strip":
            out, fw, fh = process_strip(key_magenta(img), frames, target_h, pixel_art=pixel_art)
        else:
            keyed = trim_alpha(key_magenta(img), pad=2)
            w, h = keyed.size
            out = resize_sprite(keyed, max(1, round(w * (target_h / h))), target_h, pixel_art=pixel_art)
            fw, fh = out.size

        pal_ref = asset.get("paletteReference") or manifest.get("paletteReference")
        if pal_ref:
            ref_resolved = str((manifest_dir / pal_ref).resolve())
            if ref_resolved not in palette_cache:
                palette_cache[ref_resolved] = extract_palette(Path(ref_resolved))
            out = lock_palette(out, palette_cache[ref_resolved])

        ext = "png" if fmt == "png" else "webp"
        out_name = f"{name}.{ext}"
        out_path = out_dir / out_name
        if ext == "png":
            out.save(out_path, format="PNG", optimize=True)
        else:
            out.save(out_path, format="WEBP", quality=quality, method=6)
        size = out_path.stat().st_size
        total_bytes += size
        out_manifest[name] = {
            "file": out_name,
            "width": out.size[0],
            "height": out.size[1],
            "frames": frames,
            "frameWidth": fw,
            "frameHeight": fh,
        }
        print(f"EXP {out_name:26s} {out.size[0]:4d}x{out.size[1]:<4d} ({frames}f) {size / 1024:6.1f} KB")

    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n")
    budget = manifest.get("budgetKb")
    budget_note = f" (budget: {budget} KB)" if budget else ""
    print(f"TOTAL: {len(out_manifest)} sprites, {total_bytes / 1024:.1f} KB{budget_note}")
    return out_manifest


def cmd_export(args: argparse.Namespace) -> None:
    manifest, manifest_dir = load_manifest(Path(args.manifest))
    export_sprites_from_manifest(
        manifest,
        manifest_dir,
        force_pixel_art=bool(getattr(args, "pixel_art", False)),
        fmt_override=getattr(args, "format", None),
    )


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000, channels: int = 1, sample_width: int = 2) -> bytes:
    """Wrap raw 16-bit little-endian PCM (audio/L16) from Gemini TTS in a standard RIFF/WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def parse_pcm_rate(mime_type: str, default: int = 24000) -> int:
    m = re.search(r"rate=(\d+)", mime_type or "", re.IGNORECASE)
    return int(m.group(1)) if m else default


def build_music_request(manifest: dict, manifest_dir: Path, track: dict, style_part: dict | None = None) -> dict:
    parts: list[dict] = []
    ref = track.get("imageReference")
    if ref:
        parts.append(encode_image_part((manifest_dir / ref).resolve()))
    elif style_part is not None:
        parts.append(style_part)
    text_bits = []
    if track.get("instrumental", manifest.get("instrumental", False)):
        text_bits.append("Instrumental only, no vocals.")
    text_bits.append(track["prompt"].strip())
    style = track.get("style", manifest.get("style", "")).strip()
    if style:
        text_bits.append(style)
    parts.append({"text": " ".join(text_bits)})
    return {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseModalities": ["AUDIO", "TEXT"]},
    }


def estimate_music_manifest(manifest: dict, tracks: list[dict]) -> dict:
    default_model = manifest.get("model", DEFAULT_MUSIC_MODEL)
    total = 0.0
    rows = []
    for t in tracks:
        m = t.get("model", default_model)
        cost = MUSIC_PRICING.get(m, 0.04)
        total += cost
        rows.append((t["name"], m, cost))
    return {"total": total, "rows": rows}


def cmd_music(args: argparse.Namespace) -> None:
    manifest, manifest_dir = load_manifest(Path(args.manifest))
    tracks = list(manifest.get("tracks", manifest.get("assets", [])))
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        tracks = [t for t in tracks if t["name"] in wanted]
    if not tracks:
        raise SystemExit("No matching tracks in manifest.")

    est = estimate_music_manifest(manifest, tracks)
    if args.estimate:
        print(f"Lyria 3 Music ({len(tracks)} tracks, synchronous):")
        for name, model, cost in est["rows"]:
            print(f"  {name:30s} {model:24s} ~${cost:.4f}")
        print(f"Estimated total: ~${est['total']:.4f}")
        return

    key = load_api_key(args.env_file)
    default_model = manifest.get("model", DEFAULT_MUSIC_MODEL)
    out_dir = (manifest_dir / manifest.get("outDir", "audio/music")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    style_part = None
    if manifest.get("imageReference"):
        style_part = encode_image_part((manifest_dir / manifest["imageReference"]).resolve())

    def worker(track: dict) -> tuple[str, str, float]:
        model = track.get("model", default_model)
        payload = build_music_request(manifest, manifest_dir, track, style_part)
        res = api_json(f"{API_BASE}/v1beta/models/{model}:generateContent", key, payload, timeout=180)
        for cand in res.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if "inlineData" in part:
                    mime = part["inlineData"].get("mimeType", "audio/mpeg")
                    raw = base64.b64decode(part["inlineData"]["data"])
                    if "l16" in mime.lower() or "pcm" in mime.lower():
                        raw = pcm_to_wav(raw, parse_pcm_rate(mime))
                        ext = ".wav"
                    elif "wav" in mime.lower():
                        ext = ".wav"
                    else:
                        ext = ".mp3"
                    dest = out_dir / f"{track['name']}{ext}"
                    dest.write_bytes(raw)
                    return track["name"], str(dest), MUSIC_PRICING.get(model, 0.04)
        raise RuntimeError(f"No audio returned for {track['name']}")

    total_cost = 0.0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(worker, t): t["name"] for t in tracks}
        failed = []
        for fut in as_completed(futs):
            try:
                name, dest, cost = fut.result()
            except Exception as exc:
                failed.append(futs[fut])
                print(f"ERR {futs[fut]:30s} -> {exc}")
                continue
            total_cost += cost
            print(f"OK  {name:30s} -> {dest} (~${cost:.4f})")
    print(f"Generated {len(tracks) - len(failed)}/{len(tracks)} music tracks | est. cost: ~${total_cost:.4f}")
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")


def build_tts_request(manifest: dict, line: dict) -> dict:
    style = line.get("style", manifest.get("style", "")).strip()
    text = line["text"].strip()
    prompt = f"{style}\n{text}" if style else text

    speakers = line.get("speakers", manifest.get("speakers"))
    if speakers:
        speech_cfg = {
            "multiSpeakerVoiceConfig": {
                "speakerVoiceConfigs": [
                    {"speaker": spk, "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": vname}}}
                    for spk, vname in speakers.items()
                ]
            }
        }
    else:
        voice = line.get("voice", manifest.get("voice", "Kore"))
        speech_cfg = {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}

    return {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": speech_cfg,
        },
    }


def estimate_tts_manifest(manifest: dict, lines: list[dict]) -> dict:
    model = manifest.get("model", DEFAULT_TTS_MODEL)
    rates = TTS_PRICING.get(model, TTS_PRICING[DEFAULT_TTS_MODEL])
    total = 0.0
    rows = []
    for ln in lines:
        words = max(1, len(ln["text"].split()))
        est_sec = max(1.0, words / 2.5)
        in_tok = max(10, len(ln["text"]) // 4)
        aud_tok = int(est_sec * 25)
        cost = (in_tok * rates["input"] + aud_tok * rates["audio"]) / 1_000_000
        total += cost
        rows.append((ln["name"], ln.get("voice", manifest.get("voice", "Kore")), est_sec, cost))
    return {"model": model, "total": total, "rows": rows}


def cmd_tts(args: argparse.Namespace) -> None:
    manifest, manifest_dir = load_manifest(Path(args.manifest))
    lines = list(manifest.get("lines", manifest.get("assets", [])))
    if args.only:
        wanted = {n.strip() for n in args.only.split(",") if n.strip()}
        lines = [ln for ln in lines if ln["name"] in wanted]
    if not lines:
        raise SystemExit("No matching lines in manifest.")

    est = estimate_tts_manifest(manifest, lines)
    if args.estimate:
        print(f"Gemini TTS ({est['model']}, {len(lines)} lines):")
        for name, voice, sec, cost in est["rows"]:
            print(f"  {name:30s} voice={voice:10s} ~{sec:4.1f}s  ~${cost:.5f}")
        print(f"Estimated total: ~${est['total']:.5f}")
        return

    key = load_api_key(args.env_file)
    model = manifest.get("model", DEFAULT_TTS_MODEL)
    rates = TTS_PRICING.get(model, TTS_PRICING[DEFAULT_TTS_MODEL])
    out_dir = (manifest_dir / manifest.get("outDir", "audio/tts")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def worker(line: dict) -> tuple[str, str, int, int]:
        payload = build_tts_request(manifest, line)
        res = api_json(f"{API_BASE}/v1beta/models/{model}:generateContent", key, payload, timeout=120)
        usage = res.get("usageMetadata") or {}
        in_tok = usage.get("promptTokenCount", 0)
        out_tok = usage.get("candidatesTokenCount", 0)
        for cand in res.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if "inlineData" in part:
                    mime = part["inlineData"].get("mimeType", "audio/l16;rate=24000")
                    raw = base64.b64decode(part["inlineData"]["data"])
                    if "l16" in mime.lower() or "pcm" in mime.lower():
                        raw = pcm_to_wav(raw, parse_pcm_rate(mime))
                        ext = ".wav"
                    elif "wav" in mime.lower():
                        ext = ".wav"
                    else:
                        ext = ".mp3"
                    dest = out_dir / f"{line['name']}{ext}"
                    dest.write_bytes(raw)
                    return line["name"], str(dest), in_tok, out_tok
        raise RuntimeError(f"No audio returned for {line['name']}")

    tot_in = tot_out = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(worker, ln): ln["name"] for ln in lines}
        failed = []
        for fut in as_completed(futs):
            try:
                name, dest, in_tok, out_tok = fut.result()
            except Exception as exc:
                failed.append(futs[fut])
                print(f"ERR {futs[fut]:30s} -> {exc}")
                continue
            tot_in += in_tok
            tot_out += out_tok
            print(f"OK  {name:30s} -> {dest}")
    cost = (tot_in * rates["input"] + tot_out * rates["audio"]) / 1_000_000
    print(f"Generated {len(lines) - len(failed)}/{len(lines)} TTS clips | tokens: in={tot_in} audio_out={tot_out} | cost: ${cost:.5f}")
    if failed:
        raise SystemExit(f"FAILED: {', '.join(failed)}")


def resolve_mesh_images(entry: dict, manifest_dir: Path) -> list[Path]:
    raw_imgs = _as_str_list(entry.get("images")) or _as_str_list(entry.get("image"))
    if not raw_imgs:
        raise ValueError(f"Model entry '{entry.get('name', '?')}' requires 'image' or 'images'.")
    return [(manifest_dir / p).resolve() for p in raw_imgs]


def resolve_mesh_engine(manifest: dict, cli_engine: str | None = None, cli_job: str | None = None) -> str:
    raw = (cli_engine or manifest.get("engine") or "").strip().lower()
    if raw:
        if raw not in MESH_ENGINES:
            raise ValueError(f"Unsupported mesh engine '{raw}'. Choose from: {', '.join(MESH_ENGINES)}")
        return raw
    job = (cli_job or manifest.get("job") or "").strip().lower()
    if "trellis-l4" in job:
        return "trellis1"
    if "pixal" in job:
        return "pixal3d"
    if "hunyuan" in job:
        return "hunyuan3d"
    return DEFAULT_MESH_ENGINE


def estimate_mesh_manifest(manifest: dict, models: list[dict], engine: str | None = None) -> dict:
    eng_name = resolve_mesh_engine(manifest, cli_engine=engine)
    eng = MESH_ENGINES[eng_name]
    rate = eng["rate_per_sec"]
    rows = []

    if eng_name == "trellis1":
        total = 0.0
        for entry in models:
            imgs = _as_str_list(entry.get("images")) or _as_str_list(entry.get("image"))
            n_views = max(1, len(imgs))
            est_sec = MESH_EST_SECS_MULTI_WARM if n_views > 1 else MESH_EST_SECS_SINGLE_WARM
            cost = est_sec * rate
            total += cost
            mode = f"multi-view ({n_views})" if n_views > 1 else "single-view"
            rows.append((entry["name"], mode, est_sec, cost))
        return {"engine": eng_name, "label": eng["label"], "total": total, "rows": rows, "ratePerSec": rate}

    # Blackwell engines amortize one startup/staging window across the whole batch
    startup_share = eng["startup_sec"] / max(1, len(models))
    total = 0.0
    for entry in models:
        if eng_name == "trellis2":
            ptype = str(entry.get("pipelineType", manifest.get("pipelineType", "1024_cascade")))
            infer_sec = eng["per_model_sec"].get(ptype, 85.0)
            mode = ptype
        elif eng_name == "pixal3d":
            res = str(entry.get("resolution", manifest.get("resolution", "1536")))
            infer_sec = eng["per_model_sec"].get(res, 50.0)
            mode = f"{res} single"
        else:
            infer_sec = eng["per_model_sec"]["default"]
            mode = "shape+pbr"
        est_sec = startup_share + infer_sec
        cost = est_sec * rate
        total += cost
        rows.append((entry["name"], mode, est_sec, cost))
    return {"engine": eng_name, "label": eng["label"], "total": total, "rows": rows, "ratePerSec": rate}


def build_gcp_mesh_env(
    entry: dict,
    manifest: dict,
    uploaded_rels: list[str],
    out_rel: str,
    engine: str | None = None,
) -> str:
    eng_name = resolve_mesh_engine(manifest, cli_engine=engine)
    seed = entry.get("seed", manifest.get("seed", 42))
    steps = entry.get("steps", manifest.get("steps", 50 if eng_name == "hunyuan3d" else 12))

    if eng_name == "trellis2":
        ptype = entry.get("pipelineType", manifest.get("pipelineType", "1024_cascade"))
        decimation = entry.get("decimation", manifest.get("decimation", 100000))
        tex_size = entry.get("textureSize", manifest.get("textureSize", 2048))
        pairs = [
            "PYTORCH_CUDA_ALLOC_CONF=",
            f"INPUT_REL={uploaded_rels[0]}",
            f"OUTPUT_REL={out_rel}",
            f"PIPELINE_TYPE={ptype}",
            f"DECIMATION={decimation}",
            f"TEX_SIZE={tex_size}",
            f"STEPS={steps}",
            f"SEED={seed}",
        ]
        return ",".join(pairs)

    if eng_name == "pixal3d":
        res = entry.get("resolution", manifest.get("resolution", 1536))
        decimation = entry.get("decimation", manifest.get("decimation", 300000))
        tex_size = entry.get("textureSize", manifest.get("textureSize", 2048))
        fov_deg = entry.get("manualFovDeg", manifest.get("manualFovDeg", 40.0))
        pairs = [
            "PYTORCH_CUDA_ALLOC_CONF=",
            "MODE=single",
            f"INPUT_REL={uploaded_rels[0]}",
            f"OUTPUT_REL={out_rel}",
            f"RESOLUTION={res}",
            f"DECIMATION={decimation}",
            f"TEX_SIZE={tex_size}",
            f"MANUAL_FOV_DEG={fov_deg}",
            f"SEED={seed}",
        ]
        return ",".join(pairs)

    if eng_name == "hunyuan3d":
        views = entry.get("maxNumView", manifest.get("maxNumView", 6))
        paint_res = entry.get("paintRes", manifest.get("paintRes", 512))
        tex_size = entry.get("textureSize", manifest.get("textureSize", 2048))
        pairs = [
            "PYTORCH_CUDA_ALLOC_CONF=",
            f"INPUT_REL={uploaded_rels[0]}",
            f"OUTPUT_REL={out_rel}",
            f"MAX_NUM_VIEW={views}",
            f"PAINT_RES={paint_res}",
            f"TEX_SIZE={tex_size}",
            f"STEPS={steps}",
            f"SEED={seed}",
        ]
        return ",".join(pairs)

    # Legacy TRELLIS-1 on NVIDIA L4
    simplify = entry.get("simplify", manifest.get("simplify", 0.95))
    tex_size = entry.get("textureSize", manifest.get("textureSize", 1024))
    pairs = [
        f"OUTPUT_REL={out_rel}",
        f"SIMPLIFY={simplify}",
        f"TEX_SIZE={tex_size}",
        f"SEED={seed}",
        "HF_HUB_OFFLINE=1",
    ]
    if len(uploaded_rels) == 1:
        pairs.insert(0, f"INPUT_REL={uploaded_rels[0]}")
        return ",".join(pairs)
    # Cloud Run --update-env-vars splits on commas, so use ^@^ delimiter when passing comma-separated INPUT_RELS
    pairs.insert(0, f"INPUT_RELS={','.join(uploaded_rels)}")
    algo = entry.get("multiimageAlgo", manifest.get("multiimageAlgo", "stochastic"))
    pairs.append(f"MULTIIMAGE_ALGO={algo}")
    return "^@^" + "@".join(pairs)


def repack_glb_jpeg(src_path: Path, dst_path: Path | None = None, quality: int = 92) -> tuple[int, int]:
    """Re-encode embedded PNG textures inside a GLB to core glTF 2.0 JPEG (4:4:4) for ~55% smaller web files."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for GLB JPEG texture repacking.") from exc

    dst = dst_path or src_path
    data = src_path.read_bytes()
    before = len(data)
    if before < 28 or data[:4] != b"glTF":
        return before, before

    jlen, _jtype = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    if bin_off + 8 > before:
        return before, before
    blen, _btype = struct.unpack_from("<II", data, bin_off)
    bin_data = data[bin_off + 8 : bin_off + 8 + blen]

    png_bv_indices = {
        img["bufferView"]
        for img in gltf.get("images", [])
        if "bufferView" in img and img.get("mimeType") == "image/png"
    }
    if not png_bv_indices:
        if dst != src_path:
            dst.write_bytes(data)
        return before, before

    new_bin = bytearray()
    for bv_idx, bv in enumerate(gltf.get("bufferViews", [])):
        off = bv.get("byteOffset", 0)
        sz = bv["byteLength"]
        chunk = bin_data[off : off + sz]
        if bv_idx in png_bv_indices:
            im = Image.open(io.BytesIO(chunk)).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
            chunk = buf.getvalue()
        while len(new_bin) % 4 != 0:
            new_bin.append(0)
        bv["byteOffset"] = len(new_bin)
        bv["byteLength"] = len(chunk)
        new_bin.extend(chunk)

    while len(new_bin) % 4 != 0:
        new_bin.append(0)

    for img in gltf.get("images", []):
        if img.get("bufferView") in png_bv_indices:
            img["mimeType"] = "image/jpeg"

    gltf["buffers"][0]["byteLength"] = len(new_bin)
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jbytes) % 4 != 0:
        jbytes += b" "

    total_len = 12 + 8 + len(jbytes) + 8 + len(new_bin)
    out = bytearray()
    out.extend(struct.pack("<4sII", b"glTF", 2, total_len))
    out.extend(struct.pack("<I4s", len(jbytes), b"JSON"))
    out.extend(jbytes)
    out.extend(struct.pack("<I4s", len(new_bin), b"BIN\x00"))
    out.extend(new_bin)
    if len(out) >= before:
        if dst != src_path:
            dst.write_bytes(data)
        return before, before
    dst.write_bytes(bytes(out))
    return before, len(out)


def find_blender_binary() -> str | None:
    return shutil.which("blender") or (
        "/Applications/Blender.app/Contents/MacOS/Blender"
        if Path("/Applications/Blender.app/Contents/MacOS/Blender").is_file()
        else None
    )


def build_retopo_bake_script(
    src_glb: Path,
    dst_glb: Path,
    *,
    target_faces: int = 3500,
    tex_size: int = 1024,
    symmetry: bool = False,
    ao_strength: float = 0.22,
    normal_strength: float = 0.85,
    clean_albedo: bool = False,
    samples: int = 8,
    jpeg_quality: int = 88,
    no_jpeg: bool = False,
) -> str:
    """Build a self-contained headless Blender script for Stage 2+3 QuadriFlow retopo + Cycles High-to-Low PBR bake."""
    export_fmt = "AUTO" if no_jpeg else "JPEG"
    eff_ao = 0.0 if clean_albedo else float(ao_strength)
    eff_norm = 0.0 if clean_albedo else float(normal_strength)
    return f"""
import json, math, os, bpy
from mathutils import Vector

src = {str(src_glb)!r}
dst = {str(dst_glb)!r}
target_faces = {int(target_faces)}
tex_size = {int(tex_size)}
use_symmetry = {bool(symmetry)!r}
ao_strength = {eff_ao}
normal_strength = {eff_norm}
clean_albedo = {bool(clean_albedo)!r}
samples = {int(samples)}
export_fmt = {export_fmt!r}
jpeg_quality = {int(jpeg_quality)}

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh objects found in {{src}}")

bpy.ops.object.select_all(action="DESELECT")
for m in meshes:
    m.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
high_obj = bpy.context.active_object
stem = os.path.splitext(os.path.basename(dst))[0]
high_obj.name = f"{{stem}}_HighPoly"
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
high_tris = sum(len(p.vertices) - 2 for p in high_obj.data.polygons)

corners = [high_obj.matrix_world @ Vector(c) for c in high_obj.bound_box]
xs = [c.x for c in corners]
ys = [c.y for c in corners]
zs = [c.z for c in corners]
max_dim = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 0.1)

low_obj = high_obj.copy()
low_obj.data = high_obj.data.copy()
low_obj.name = stem
bpy.context.collection.objects.link(low_obj)

bpy.ops.object.select_all(action="DESELECT")
low_obj.select_set(True)
bpy.context.view_layer.objects.active = low_obj

retopo_mode = "quadriflow"
try:
    low_obj.data.remesh_voxel_size = max(0.008, max_dim / 96.0)
    bpy.ops.object.voxel_remesh()
    bpy.ops.object.quadriflow_remesh(
        use_mesh_symmetry=use_symmetry,
        use_preserve_sharp=True,
        use_preserve_boundary=True,
        preserve_attributes=False,
        smooth_normals=True,
        mode="FACES",
        target_faces=target_faces,
    )
    cur_tris = sum(len(p.vertices) - 2 for p in low_obj.data.polygons)
    if cur_tris < 80 or cur_tris > target_faces * 4:
        raise RuntimeError(f"quadriflow unexpected tris={{cur_tris}}")
except Exception:
    retopo_mode = "decimate-fallback"
    bpy.data.objects.remove(low_obj, do_unlink=True)
    low_obj = high_obj.copy()
    low_obj.data = high_obj.data.copy()
    low_obj.name = stem
    bpy.context.collection.objects.link(low_obj)
    bpy.ops.object.select_all(action="DESELECT")
    low_obj.select_set(True)
    bpy.context.view_layer.objects.active = low_obj
    mod = low_obj.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = min(0.95, max(0.02, (target_faces * 2.0) / max(1, high_tris)))
    bpy.ops.object.modifier_apply(modifier=mod.name)

bpy.ops.object.shade_smooth()

while len(low_obj.data.uv_layers):
    low_obj.data.uv_layers.remove(low_obj.data.uv_layers[0])
low_obj.data.uv_layers.new(name="UVMap")
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.015)
bpy.ops.object.mode_set(mode="OBJECT")

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = samples
scene.render.bake.use_selected_to_active = True
scene.render.bake.cage_extrusion = max(0.012, max_dim * 0.02)
scene.render.bake.max_ray_distance = max(0.04, max_dim * 0.06)
scene.render.bake.margin = 12

img_col = bpy.data.images.new(f"{{stem}}_Col", width=tex_size, height=tex_size)
img_norm = bpy.data.images.new(f"{{stem}}_Norm", width=tex_size, height=tex_size)
img_norm.colorspace_settings.name = "Non-Color"
img_rough = bpy.data.images.new(f"{{stem}}_Rough", width=tex_size, height=tex_size)
img_rough.colorspace_settings.name = "Non-Color"
img_ao = bpy.data.images.new(f"{{stem}}_AO", width=tex_size, height=tex_size)
img_ao.colorspace_settings.name = "Non-Color"

pbr = bpy.data.materials.new(f"{{stem}}_PBR")
pbr.use_nodes = True
nt = pbr.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Metallic"].default_value = 0.02

bake_target = nt.nodes.new("ShaderNodeTexImage")
bake_target.image = img_col
nt.nodes.active = bake_target
nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

low_obj.data.materials.clear()
low_obj.data.materials.append(pbr)

# Zero out Metallic on high-poly source materials before DIFFUSE bake so
# Metallic=1.0 exports (e.g. Hunyuan3D / TripoSR) never bake pure black.
for mat in high_obj.data.materials:
    if mat and mat.use_nodes:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                m_in = node.inputs.get("Metallic")
                if m_in:
                    for lk in list(m_in.links):
                        mat.node_tree.links.remove(lk)
                    m_in.default_value = 0.0

bpy.ops.object.select_all(action="DESELECT")
high_obj.select_set(True)
low_obj.select_set(True)
bpy.context.view_layer.objects.active = low_obj

bpy.ops.object.bake(type="DIFFUSE", pass_filter={{"COLOR"}})
if normal_strength > 0.0:
    bake_target.image = img_norm
    bpy.ops.object.bake(type="NORMAL")
if not clean_albedo:
    bake_target.image = img_rough
    bpy.ops.object.bake(type="ROUGHNESS")
if ao_strength > 0.0:
    bake_target.image = img_ao
    bpy.ops.object.bake(type="AO")

nt.nodes.remove(bake_target)
n_col = nt.nodes.new("ShaderNodeTexImage")
n_col.image = img_col
if ao_strength > 0.0:
    n_ao = nt.nodes.new("ShaderNodeTexImage")
    n_ao.image = img_ao
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = ao_strength
    nt.links.new(n_col.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(n_ao.outputs["Color"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
else:
    nt.links.new(n_col.outputs["Color"], bsdf.inputs["Base Color"])

if clean_albedo:
    bsdf.inputs["Roughness"].default_value = 0.72
else:
    n_rough = nt.nodes.new("ShaderNodeTexImage")
    n_rough.image = img_rough
    nt.links.new(n_rough.outputs["Color"], bsdf.inputs["Roughness"])

if normal_strength > 0.0:
    n_norm = nt.nodes.new("ShaderNodeTexImage")
    n_norm.image = img_norm
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(n_norm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

bpy.data.objects.remove(high_obj, do_unlink=True)
bpy.ops.object.select_all(action="DESELECT")
low_obj.select_set(True)
bpy.context.view_layer.objects.active = low_obj

os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
bpy.ops.export_scene.gltf(
    filepath=dst,
    export_format="GLB",
    use_selection=True,
    export_image_format=export_fmt,
    export_jpeg_quality=jpeg_quality,
)
low_tris = sum(len(p.vertices) - 2 for p in low_obj.data.polygons)
print("BANANA_RETOPO_RESULT:" + json.dumps({{
    "mode": retopo_mode,
    "high_tris": high_tris,
    "low_tris": low_tris,
}}))
"""


def retopo_bake_glb(
    src_glb: Path,
    dst_glb: Path,
    *,
    target_faces: int = 3500,
    tex_size: int = 1024,
    symmetry: bool = False,
    ao_strength: float = 0.22,
    normal_strength: float = 0.85,
    clean_albedo: bool = False,
    samples: int = 8,
    jpeg_quality: int = 88,
    no_jpeg: bool = False,
    blender_bin: str | None = None,
) -> dict:
    """Run automated local headless Blender QuadriFlow retopo + Cycles High-to-Low PBR bake on a .glb."""
    blender = blender_bin or find_blender_binary()
    if not blender:
        raise SystemExit(
            "Local 'blender' binary not found on PATH (or /Applications/Blender.app). "
            "Install Blender 4.2+ / 5.x to run automated QuadriFlow retopo + PBR baking."
        )
    src_path = Path(src_glb).resolve()
    dst_path = Path(dst_glb).resolve()
    if not src_path.is_file():
        raise SystemExit(f"Source GLB not found: {src_path}")

    before_bytes = src_path.stat().st_size
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    script = build_retopo_bake_script(
        src_path,
        dst_path,
        target_faces=target_faces,
        tex_size=tex_size,
        symmetry=symmetry,
        ao_strength=ao_strength,
        normal_strength=normal_strength,
        clean_albedo=clean_albedo,
        samples=samples,
        jpeg_quality=jpeg_quality,
        no_jpeg=no_jpeg,
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [blender, "--background", "--python-expr", script],
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed = time.monotonic() - t0
    stats: dict = {"mode": "unknown", "high_tris": 0, "low_tris": 0}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("BANANA_RETOPO_RESULT:"):
            stats = json.loads(line.split("BANANA_RETOPO_RESULT:", 1)[1])
            break
    stats["before_bytes"] = before_bytes
    stats["after_bytes"] = dst_path.stat().st_size if dst_path.is_file() else 0
    stats["elapsed_sec"] = round(elapsed, 2)
    stats["output"] = str(dst_path)
    return stats


def cmd_retopo(args: argparse.Namespace) -> None:
    """Automated Track-B Stage 2+3: QuadriFlow quad retopo + Cycles High-to-Low Albedo/Normal/Roughness/AO PBR bake."""
    inp = Path(args.input).resolve()
    if not inp.exists():
        raise SystemExit(f"Input path not found: {inp}")

    if inp.is_dir():
        glb_files = sorted(p for p in inp.glob("*.glb") if p.is_file())
        if not glb_files:
            raise SystemExit(f"No .glb files found in directory: {inp}")
        if args.in_place:
            out_dir = inp
        elif args.out:
            out_dir = Path(args.out).resolve()
        else:
            out_dir = inp / "retopo"
        pairs = [(p, out_dir / p.name) for p in glb_files]
    else:
        if args.in_place:
            dst = inp
        elif args.out:
            out_p = Path(args.out).resolve()
            dst = out_p / inp.name if out_p.is_dir() else out_p
        else:
            dst = inp.with_name(f"{inp.stem}-retopo.glb")
        pairs = [(inp, dst)]

    for src, dst in pairs:
        lod1_faces = getattr(args, "lod", None)
        primary_dst = dst.with_name(f"{dst.stem}-lod0.glb") if lod1_faces else dst
        stats = retopo_bake_glb(
            src,
            primary_dst,
            target_faces=args.target_faces,
            tex_size=args.tex_size,
            symmetry=args.symmetry,
            ao_strength=args.ao_strength,
            normal_strength=args.normal_strength,
            clean_albedo=getattr(args, "clean_albedo", False),
            samples=args.samples,
            jpeg_quality=args.jpeg_quality,
            no_jpeg=args.no_jpeg,
        )
        before_kb = stats["before_bytes"] / 1024.0
        after_kb = stats["after_bytes"] / 1024.0
        print(
            f"OK  {primary_dst.name:30s} | {stats['mode']:17s} | "
            f"{stats['high_tris']:6d} -> {stats['low_tris']:5d} tris | "
            f"{before_kb:7.1f} KB -> {after_kb:6.1f} KB | {stats['elapsed_sec']:.1f}s"
        )
        if lod1_faces:
            lod1_stats = retopo_bake_glb(
                src,
                dst,
                target_faces=int(lod1_faces),
                tex_size=args.tex_size,
                symmetry=args.symmetry,
                ao_strength=args.ao_strength,
                normal_strength=args.normal_strength,
                clean_albedo=getattr(args, "clean_albedo", False),
                samples=args.samples,
                jpeg_quality=args.jpeg_quality,
                no_jpeg=args.no_jpeg,
            )
            print(
                f"OK  {dst.name:30s} | {lod1_stats['mode']:17s} | "
                f"{lod1_stats['high_tris']:6d} -> {lod1_stats['low_tris']:5d} tris | "
                f"{lod1_stats['before_bytes'] / 1024.0:7.1f} KB -> {lod1_stats['after_bytes'] / 1024.0:6.1f} KB | {lod1_stats['elapsed_sec']:.1f}s (LOD1)"
            )
        if args.preview:
            preview_dir = primary_dst.parent / "previews"
            previews = render_blender_preview(primary_dst, preview_dir)
            if previews:
                print(f"    Blender 4-angle + face-zoom previews saved in {preview_dir}")
        if getattr(args, "qa", True) and not getattr(args, "no_qa", False):
            if src == primary_dst:
                print("WARN: OpenCV QA skipped with --in-place (no separate high-poly reference kept).")
            else:
                try:
                    _import_cv2()
                    qa_out = primary_dst.parent / "qa" / f"{primary_dst.stem}_qa.png"
                    qa_res = run_qa_3d(src, primary_dst, qa_out, holdout=True)
                    print(
                        f"    QA  [{qa_res['verdict']}] meanIoU={qa_res['mean_iou']:.4f} "
                        f"minIoU={qa_res['min_iou']:.4f} meanDiff={qa_res['mean_diff']:.1f} "
                        f"maxDefect={qa_res['max_defect_pct']:.2f}% -> {qa_out}"
                    )
                except SystemExit:
                    print("WARN: OpenCV not installed; skipping automatic QA (install opencv-python-headless numpy or pass --no-qa).")


QA_STANDARD_VIEWS: list[tuple[str, float, float]] = [
    ("front", 0.0, 14.0),
    ("front34", -45.0, 18.0),
    ("side", -90.0, 14.0),
    ("back", 180.0, 18.0),
]
QA_HOLDOUT_VIEWS: list[tuple[str, float, float]] = [
    ("holdout_top34", 45.0, 38.0),
    ("holdout_low", -135.0, -4.0),
]


def build_qa_render_script(
    ref_glb: Path | None,
    cand_glb: Path,
    out_dir: Path,
    *,
    views: list[tuple[str, float, float]],
    res: int = 384,
    normalize: bool = False,
) -> str:
    """Build a headless Blender script rendering ref (optional) and candidate from identical locked cameras with alpha."""
    return f"""
import math, os, bpy
from mathutils import Vector

ref_path = {str(ref_glb) if ref_glb else None!r}
cand_path = {str(cand_glb)!r}
out_dir = {str(out_dir)!r}
views = {views!r}
res = {int(res)}
normalize = {bool(normalize)!r}

os.makedirs(out_dir, exist_ok=True)

def setup_studio(use_alt_light=False):
    scene = bpy.context.scene
    engines = bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items
    if 'BLENDER_EEVEE' in engines:
        scene.render.engine = 'BLENDER_EEVEE'
        scene.eevee.taa_render_samples = 16
    elif 'BLENDER_EEVEE_NEXT' in engines:
        scene.render.engine = 'BLENDER_EEVEE_NEXT'
        scene.eevee.taa_render_samples = 16
    else:
        scene.render.engine = 'CYCLES'
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 16
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.view_settings.view_transform = 'Standard'
    world = bpy.data.worlds.new('QAWorld')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs[0].default_value = (0.78, 0.88, 0.98, 1.0)
        bg.inputs[1].default_value = 0.85
    lights = (
        [('Key', 2.8, (25, 0, 55)), ('Fill', 1.2, (60, 0, -125)), ('Rim', 1.8, (20, 0, 15))]
        if use_alt_light
        else [('Key', 3.2, (45, 0, -35)), ('Fill', 1.4, (55, 0, 145)), ('Rim', 1.2, (30, 0, 180))]
    )
    for name, energy, rot in lights:
        ld = bpy.data.lights.new(name, type='SUN')
        ld.energy = energy
        lo = bpy.data.objects.new(name, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)
    cam_d = bpy.data.cameras.new('QACam')
    cam_d.lens = 50
    cam = bpy.data.objects.new('QACam', cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return scene, cam

def compute_bounds():
    bpy.context.view_layer.update()
    meshes = [
        o for o in bpy.context.scene.objects
        if o.type == 'MESH' and not o.hide_render and o.visible_get()
        and not o.name.startswith('Icosphere')
    ]
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        for v in obj.data.vertices:
            w = obj.matrix_world @ v.co
            mins.x, mins.y, mins.z = min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)
    center = (mins + maxs) * 0.5
    size = maxs - mins
    radius = max(size.x, size.y, size.z, 0.1) * 0.55
    return center, radius

def render_model(glb_path, prefix, locked_bounds=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    bounds = compute_bounds() if (normalize or locked_bounds is None) else locked_bounds
    center, radius = bounds
    dist = radius * 3.1
    # Standard views
    std_views = [v for v in views if not v[0].startswith('holdout_')]
    hold_views = [v for v in views if v[0].startswith('holdout_')]
    scene, cam = setup_studio(use_alt_light=False)
    for vname, az_d, el_d in std_views:
        az, el = math.radians(az_d), math.radians(el_d)
        cam.location = center + Vector((math.sin(az)*math.cos(el)*dist, -math.cos(az)*math.cos(el)*dist, math.sin(el)*dist))
        cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(out_dir, f'{{prefix}}_{{vname}}.png')
        bpy.ops.render.render(write_still=True)
    if hold_views:
        for o in list(bpy.context.scene.objects):
            if o.type in ('LIGHT', 'CAMERA'):
                bpy.data.objects.remove(o, do_unlink=True)
        scene, cam = setup_studio(use_alt_light=True)
        for vname, az_d, el_d in hold_views:
            az, el = math.radians(az_d), math.radians(el_d)
            cam.location = center + Vector((math.sin(az)*math.cos(el)*dist, -math.cos(az)*math.cos(el)*dist, math.sin(el)*dist))
            cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
            scene.render.filepath = os.path.join(out_dir, f'{{prefix}}_{{vname}}.png')
            bpy.ops.render.render(write_still=True)
    return bounds

locked = None
if ref_path:
    locked = render_model(ref_path, 'ref', locked_bounds=None)
render_model(cand_path, 'cand', locked_bounds=locked)
"""


def _import_cv2():
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        return cv2, np
    except ImportError as exc:
        raise SystemExit(
            "OpenCV + NumPy required for `banana-batch qa`. Install with:\n"
            "  python3 -m pip install --break-system-packages opencv-python-headless numpy"
        ) from exc


def analyze_qa_pair_cv2(
    ref_rgba,
    cand_rgba,
    *,
    diff_thresh: int = 38,
    bg_rgb: tuple[int, int, int] = (195, 222, 250),
) -> dict:
    """Pixel-level OpenCV comparison between aligned RGBA reference and candidate renders.

    Returns Silhouette IoU, mean RGB diff inside union silhouette, defect pixel %,
    worst contiguous defect bounding box, and a combined heatmap+silhouette BGR image.
    """
    cv2, np = _import_cv2()
    h, w = ref_rgba.shape[:2]
    if cand_rgba.shape[:2] != (h, w):
        cand_rgba = cv2.resize(cand_rgba, (w, h), interpolation=cv2.INTER_AREA)

    ref_mask = ref_rgba[..., 3] > 20
    cand_mask = cand_rgba[..., 3] > 20
    inter = ref_mask & cand_mask
    union = ref_mask | cand_mask
    union_cnt = int(union.sum())
    iou = float(inter.sum()) / float(union_cnt) if union_cnt > 0 else 1.0

    # Composite both onto identical studio background for clean RGB diff
    bg = np.full((h, w, 3), bg_rgb, dtype=np.float32)
    ra = ref_rgba[..., 3:4].astype(np.float32) / 255.0
    ca = cand_rgba[..., 3:4].astype(np.float32) / 255.0
    ref_rgb = (ref_rgba[..., :3].astype(np.float32) * ra + bg * (1.0 - ra)).astype(np.uint8)
    cand_rgb = (cand_rgba[..., :3].astype(np.float32) * ca + bg * (1.0 - ca)).astype(np.uint8)

    diff_rgb = np.abs(ref_rgb.astype(np.int16) - cand_rgb.astype(np.int16))
    diff_mag = diff_rgb.mean(axis=2).astype(np.uint8)

    union_vals = diff_mag[union] if union_cnt > 0 else np.zeros((1,), dtype=np.uint8)
    mean_diff = float(union_vals.mean())
    defect_mask = (diff_mag > diff_thresh) & union
    sil_xor = ref_mask ^ cand_mask
    combined_defect = (defect_mask | sil_xor).astype(np.uint8)
    defect_pct = (float(combined_defect.sum()) / float(max(1, union_cnt))) * 100.0

    # Build diagnostic heatmap (Turbo colormap inside intersection + Green/Magenta silhouette diff)
    scaled = np.clip(diff_mag.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    # Darken background outside union
    heat_rgb[~union] = (24, 32, 48)
    # Mark silhouette discrepancies: Green = missing from candidate, Magenta = extra in candidate
    heat_rgb[ref_mask & (~cand_mask)] = (40, 240, 110)
    heat_rgb[cand_mask & (~ref_mask)] = (255, 60, 220)

    # Locate largest contiguous defect cluster via connected components for auto-zoom crop
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(combined_defect, connectivity=8)
    best_box = (w // 4, h // 4, (3 * w) // 4, (3 * h) // 4)
    best_area = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > best_area:
            best_area = area
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            pad = max(24, int(max(bw, bh) * 0.45))
            side = max(bw, bh) + 2 * pad
            side = min(max(side, 96), min(w, h))
            cx, cy = x + bw // 2, y + bh // 2
            x0 = max(0, min(w - side, cx - side // 2))
            y0 = max(0, min(h - side, cy - side // 2))
            best_box = (x0, y0, x0 + side, y0 + side)

    return {
        "iou": round(iou, 4),
        "mean_diff": round(mean_diff, 2),
        "defect_pct": round(defect_pct, 2),
        "worst_cluster_px": best_area,
        "crop_box": best_box,
        "ref_rgb": ref_rgb,
        "cand_rgb": cand_rgb,
        "heat_rgb": heat_rgb,
    }


def _extract_2d_ref_rgba(img_path: Path, size: int):
    """Load a 2D reference image, extract foreground silhouette (alpha or border color), and center-pad to size x size."""
    cv2, np = _import_cv2()
    raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise SystemExit(f"Could not read reference image: {img_path}")
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
    elif raw.shape[2] == 3:
        # Estimate background from 4 corners and create foreground alpha mask
        corners = np.vstack([raw[0, 0], raw[0, -1], raw[-1, 0], raw[-1, -1]]).astype(np.float32)
        bg = np.median(corners, axis=0)
        dist = np.linalg.norm(raw.astype(np.float32) - bg[None, None, :], axis=2)
        alpha = np.where(dist > 28.0, 255, 0).astype(np.uint8)
        raw = np.dstack([raw, alpha])
    rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
    ys, xs = np.where(rgba[..., 3] > 20)
    if len(xs) == 0:
        return cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = rgba[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    target = int(size * 0.82)
    scale = min(target / max(1, cw), target / max(1, ch))
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def run_qa_3d(
    ref_path: Path,
    cand_glb: Path,
    out_png: Path,
    *,
    res: int = 384,
    diff_thresh: int = 38,
    min_iou_pass: float = 0.94,
    max_defect_pass: float = 3.5,
    holdout: bool = False,
    normalize: bool = False,
    angle_2d: str = "front34",
    blender_bin: str | None = None,
) -> dict:
    """Run automated OpenCV visual QA comparing a 3D reference GLB (or 2D reference image) vs a candidate GLB."""
    cv2, np = _import_cv2()
    import tempfile

    blender = blender_bin or find_blender_binary()
    if not blender:
        raise SystemExit("Local 'blender' binary not found on PATH (or /Applications/Blender.app).")

    ref_p = Path(ref_path).resolve()
    cand_p = Path(cand_glb).resolve()
    out_p = Path(out_png).resolve()
    if not ref_p.is_file():
        raise SystemExit(f"Reference file not found: {ref_p}")
    if not cand_p.is_file():
        raise SystemExit(f"Candidate GLB not found: {cand_p}")

    is_2d_ref = ref_p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    if is_2d_ref:
        angle_map = {v[0]: v for v in QA_STANDARD_VIEWS}
        views = [angle_map.get(angle_2d, QA_STANDARD_VIEWS[1])]
    else:
        views = list(QA_STANDARD_VIEWS) + (list(QA_HOLDOUT_VIEWS) if holdout else [])

    with tempfile.TemporaryDirectory(prefix="banana_qa_") as tmp:
        tmp_dir = Path(tmp)
        script = build_qa_render_script(
            None if is_2d_ref else ref_p,
            cand_p,
            tmp_dir,
            views=views,
            res=res,
            normalize=normalize,
        )
        subprocess.run([blender, "--background", "--python-expr", script], capture_output=True, text=True, check=True)

        per_view: dict[str, dict] = {}
        for vname, _, _ in views:
            cand_im = cv2.imread(str(tmp_dir / f"cand_{vname}.png"), cv2.IMREAD_UNCHANGED)
            cand_rgba = cv2.cvtColor(cand_im, cv2.COLOR_BGRA2RGBA)
            if is_2d_ref:
                ref_rgba = _extract_2d_ref_rgba(ref_p, res)
                # Normalize candidate bounding box to match 2D reference framing
                ys, xs = np.where(cand_rgba[..., 3] > 20)
                if len(xs) > 0:
                    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
                    crop = cand_rgba[y0:y1, x0:x1]
                    ch, cw = crop.shape[:2]
                    target = int(res * 0.82)
                    sc = min(target / max(1, cw), target / max(1, ch))
                    nw, nh = max(1, int(cw * sc)), max(1, int(ch * sc))
                    rz = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
                    c_can = np.zeros((res, res, 4), dtype=np.uint8)
                    ox, oy = (res - nw) // 2, (res - nh) // 2
                    c_can[oy : oy + nh, ox : ox + nw] = rz
                    cand_rgba = c_can
            else:
                ref_im = cv2.imread(str(tmp_dir / f"ref_{vname}.png"), cv2.IMREAD_UNCHANGED)
                ref_rgba = cv2.cvtColor(ref_im, cv2.COLOR_BGRA2RGBA)
            per_view[vname] = analyze_qa_pair_cv2(ref_rgba, cand_rgba, diff_thresh=diff_thresh)

    std_names = [v[0] for v in views if not v[0].startswith("holdout_")]
    hold_names = [v[0] for v in views if v[0].startswith("holdout_")]
    all_names = std_names + hold_names

    mean_iou = round(sum(per_view[n]["iou"] for n in all_names) / len(all_names), 4)
    min_iou = round(min(per_view[n]["iou"] for n in all_names), 4)
    mean_diff = round(sum(per_view[n]["mean_diff"] for n in all_names) / len(all_names), 2)
    max_defect_pct = round(max(per_view[n]["defect_pct"] for n in all_names), 2)
    worst_view = max(all_names, key=lambda n: per_view[n]["defect_pct"] + (1.0 - per_view[n]["iou"]) * 100.0)

    if min_iou >= min_iou_pass and max_defect_pct <= max_defect_pass:
        verdict = "PASS"
        verdict_color = (46, 204, 113)
    elif min_iou >= min_iou_pass - 0.04 and max_defect_pct <= max_defect_pass * 2.2:
        verdict = "WARN"
        verdict_color = (241, 196, 15)
    else:
        verdict = "FAIL"
        verdict_color = (231, 76, 60)

    # Compose ONE compact diagnostic sheet:
    # Rows 1-3: Ref, Cand, Heatmap across standard views (1 or 4 cols)
    # Row 4: Auto-zoomed worst-defect crop (Ref | Cand | Heatmap | Scorecard)
    cols = max(4, len(std_names))
    sheet = np.full((res * 4, res * cols, 3), (18, 24, 38), dtype=np.uint8)

    def stamp(img, text, color=(255, 255, 255), y_off=0):
        cv2.rectangle(img, (0, y_off), (img.shape[1], y_off + 26), (14, 20, 32), -1)
        cv2.putText(img, text, (8, y_off + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    for ci, vname in enumerate(std_names):
        r = per_view[vname]
        x = ci * res
        t_ref = r["ref_rgb"].copy()
        stamp(t_ref, f"REF: {vname}")
        t_cand = r["cand_rgb"].copy()
        stamp(t_cand, f"CAND: {vname}")
        t_heat = r["heat_rgb"].copy()
        stamp(t_heat, f"IoU={r['iou']:.3f} Diff={r['mean_diff']:.1f} Def={r['defect_pct']:.1f}%", (255, 220, 120))
        # Highlight crop box on worst view
        if vname == worst_view:
            bx0, by0, bx1, by1 = r["crop_box"]
            cv2.rectangle(t_cand, (bx0, by0), (bx1, by1), (255, 80, 80), 2)
            cv2.rectangle(t_heat, (bx0, by0), (bx1, by1), (255, 255, 255), 2)
        sheet[0:res, x : x + res] = t_ref
        sheet[res : 2 * res, x : x + res] = t_cand
        sheet[2 * res : 3 * res, x : x + res] = t_heat

    # Row 4: Auto-zoomed worst-defect crops + Scorecard
    wr = per_view[worst_view]
    bx0, by0, bx1, by1 = wr["crop_box"]
    for idx, (label, src_arr) in enumerate([
        (f"ZOOM REF ({worst_view})", wr["ref_rgb"]),
        (f"ZOOM CAND ({worst_view})", wr["cand_rgb"]),
        (f"ZOOM HEAT ({wr['worst_cluster_px']}px)", wr["heat_rgb"]),
    ]):
        crop = src_arr[by0:by1, bx0:bx1]
        zoom = cv2.resize(crop, (res, res), interpolation=cv2.INTER_NEAREST)
        stamp(zoom, label, (140, 230, 255))
        sheet[3 * res : 4 * res, idx * res : (idx + 1) * res] = zoom

    card = np.full((res, res, 3), (16, 22, 36), dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (res, 56), verdict_color, -1)
    cv2.putText(card, f"QA {verdict}", (16, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (15, 20, 30), 3, cv2.LINE_AA)
    lines = [
        f"Model: {cand_p.stem}",
        f"Mean IoU: {mean_iou:.4f} (pass >= {min_iou_pass})",
        f"Min  IoU: {min_iou:.4f}",
        f"Mean Diff: {mean_diff:.2f} / 255",
        f"Max Defect: {max_defect_pct:.2f}% (pass <= {max_defect_pass}%)",
        f"Worst View: {worst_view}",
        "Heatmap: Turbo=RGB diff",
        "Green=Ref-only  Magenta=Cand-only",
    ]
    if hold_names:
        h_iou = sum(per_view[n]["iou"] for n in hold_names) / len(hold_names)
        h_def = max(per_view[n]["defect_pct"] for n in hold_names)
        lines.append(f"Holdout(2): IoU={h_iou:.3f} Def={h_def:.1f}%")
    for li, text in enumerate(lines):
        cv2.putText(card, text, (14, 86 + li * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 240, 255), 1, cv2.LINE_AA)
    sheet[3 * res : 4 * res, 3 * res : 4 * res] = card

    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))

    return {
        "verdict": verdict,
        "mean_iou": mean_iou,
        "min_iou": min_iou,
        "mean_diff": mean_diff,
        "max_defect_pct": max_defect_pct,
        "worst_view": worst_view,
        "per_view": {k: {m: v[m] for m in ("iou", "mean_diff", "defect_pct", "worst_cluster_px")} for k, v in per_view.items()},
        "diagnostic_png": str(out_p),
    }


def cmd_qa(args: argparse.Namespace) -> None:
    """Run automated OpenCV visual QA (Silhouette IoU, Diff Heatmap, Auto-Crop Zoom, 4-angle + Holdout checks)."""
    ref_p = Path(args.reference).resolve()
    cand_p = Path(args.candidate).resolve()
    out_p = Path(args.out).resolve() if args.out else cand_p.with_name(f"{cand_p.stem}_qa.png")
    res = run_qa_3d(
        ref_p,
        cand_p,
        out_p,
        res=args.res,
        diff_thresh=args.diff_thresh,
        min_iou_pass=args.min_iou,
        max_defect_pass=args.max_defect,
        holdout=args.holdout,
        normalize=args.normalize,
        angle_2d=args.angle,
    )
    print(f"=== banana-batch qa [{res['verdict']}] : {cand_p.name} ===")
    for vname, m in res["per_view"].items():
        print(f"  {vname:15s} | IoU={m['iou']:.4f} | meanDiff={m['mean_diff']:5.2f} | defect={m['defect_pct']:5.2f}% | cluster={m['worst_cluster_px']}px")
    print(
        f"SUMMARY: verdict={res['verdict']} | meanIoU={res['mean_iou']:.4f} | "
        f"minIoU={res['min_iou']:.4f} | meanDiff={res['mean_diff']:.2f} | "
        f"maxDefect={res['max_defect_pct']:.2f}% | worst={res['worst_view']}"
    )
    print(f"Diagnostic sheet: {res['diagnostic_png']}")
    if args.strict and res["verdict"] == "FAIL":
        raise SystemExit(1)


def render_blender_preview(glb_path: Path, preview_dir: Path, face_zoom: bool = True) -> list[Path]:
    blender = find_blender_binary()
    if not blender:
        print("WARN: 'blender' not found on PATH; skipping 4-angle preview.")
        return []
    preview_dir.mkdir(parents=True, exist_ok=True)
    stem = glb_path.stem
    script = f"""
import bpy, math
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_path)!r})
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for c in obj.bound_box:
        w = obj.matrix_world @ Vector(c)
        mins.x, mins.y, mins.z = min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)
        maxs.x, maxs.y, maxs.z = max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)
center = (mins + maxs) * 0.5
size = maxs - mins
radius = max(size.x, size.y, size.z, 0.1) * 0.55
scene = bpy.context.scene
engines = bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items
scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in engines else 'CYCLES'
if scene.render.engine == 'CYCLES':
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
else:
    scene.eevee.taa_render_samples = 32
scene.render.resolution_x = 768
scene.render.resolution_y = 768
scene.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new('StudioWorld')
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get('Background')
if bg:
    bg.inputs[0].default_value = (0.78, 0.88, 0.98, 1.0)
    bg.inputs[1].default_value = 0.85
for name, energy, rot in [('Key', 3.2, (45, 0, -35)), ('Fill', 1.4, (55, 0, 145)), ('Rim', 1.2, (30, 0, 180))]:
    ld = bpy.data.lights.new(name, type='SUN')
    ld.energy = energy
    lo = bpy.data.objects.new(name, ld)
    lo.rotation_euler = tuple(math.radians(a) for a in rot)
    scene.collection.objects.link(lo)
cam_data = bpy.data.cameras.new('Cam')
cam_data.lens = 50
cam = bpy.data.objects.new('Cam', cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
dist = radius * 3.1
for name, (az_d, el_d) in [('front', (0, 14)), ('front34', (-38, 18)), ('side', (-90, 14)), ('back', (180, 18))]:
    az, el = math.radians(az_d), math.radians(el_d)
    cam.location = center + Vector((math.sin(az)*math.cos(el)*dist, -math.cos(az)*math.cos(el)*dist, math.sin(el)*dist))
    cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = str({str(preview_dir)!r} + '/' + {stem!r} + '_' + name + '.png')
    bpy.ops.render.render(write_still=True)
"""
    subprocess.run([blender, "--background", "--python-expr", script], check=True)
    rendered = [preview_dir / f"{stem}_{v}.png" for v in ("front", "front34", "side", "back")]
    if face_zoom:
        try:
            from PIL import Image
            front_p = preview_dir / f"{stem}_front.png"
            if front_p.is_file():
                im = Image.open(front_p)
                w, h = im.size
                zoom_p = preview_dir / f"{stem}_face_zoom.png"
                im.crop((int(w * 0.26), int(h * 0.14), int(w * 0.74), int(h * 0.48))).save(zoom_p)
                rendered.append(zoom_p)
        except ImportError:
            pass
    return rendered


def cmd_mesh(args: argparse.Namespace) -> None:
    """Convert reference PNGs to 3D .glb meshes via zero-idle GCP Cloud Run (TRELLIS.2 / Hunyuan3D / L4 TRELLIS-1)."""
    manifest_path = Path(args.manifest).resolve()
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models = manifest.get("models", [])
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        models = [m for m in models if m["name"] in wanted]
    if not models:
        raise SystemExit("No matching models in manifest.")

    eng_name = resolve_mesh_engine(manifest, cli_engine=args.engine, cli_job=args.job)
    eng = MESH_ENGINES[eng_name]

    est = estimate_mesh_manifest(manifest, models, engine=eng_name)
    if args.estimate:
        print(f"GCP Cloud Run {est['label']} ({len(models)} model(s) | scales to $0/hr when idle):")
        for name, mode, sec, cost in est["rows"]:
            print(f"  {name:30s} {mode:16s} ~{sec:4.0f}s  ~${cost:.4f}")
        print(f"Estimated total active GPU cost: ~${est['total']:.4f}")
        if eng_name in ("trellis2", "pixal3d"):
            print("Tip: Batch 2-5 models in one run to amortize weight staging across all models (~$0.03-$0.12/model).")
        return

    project = (
        args.project
        or manifest.get("project")
        or load_env_value("BANANA_GCP_PROJECT", args.env_file)
    )
    if not project:
        raise SystemExit("GCP project required: set 'project' in manifest, pass --project, or set BANANA_GCP_PROJECT in ~/.config/banana-batch/.env")
    region = args.region or manifest.get("region") or load_env_value("BANANA_GCP_REGION", args.env_file) or DEFAULT_GCP_REGION
    job = (
        args.job
        or manifest.get("job")
        or (load_env_value("BANANA_GCP_JOB", args.env_file) if not args.engine and not manifest.get("engine") else None)
        or eng["default_job"]
    )
    bucket = args.bucket or manifest.get("bucket") or load_env_value("BANANA_GCP_BUCKET", args.env_file) or f"shougsledding-3d-{project}"

    out_dir = (manifest_dir / manifest.get("outDir", "models")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"

    # Validate & upload all inputs upfront before launching the GPU job
    prepared: list[dict] = []
    for entry in models:
        name = entry["name"]
        img_paths = resolve_mesh_images(entry, manifest_dir)
        for p in img_paths:
            if not p.is_file():
                raise SystemExit(f"Input image not found for '{name}': {p}")

        uploaded_rels = []
        for idx, p in enumerate(img_paths):
            in_rel = f"in/{name}_{idx}{p.suffix}"
            subprocess.run(["gcloud", "storage", "cp", str(p), f"gs://{bucket}/{in_rel}", "--quiet"], check=True)
            uploaded_rels.append(in_rel)

        out_rel = f"out/{name}.glb"
        item_spec: dict = {
            "entry": entry,
            "name": name,
            "inputs": uploaded_rels,
            "output": out_rel,
            "seed": int(entry.get("seed", manifest.get("seed", 42))),
        }
        if eng_name == "trellis2":
            item_spec.update(
                {
                    "pipeline_type": str(entry.get("pipelineType", manifest.get("pipelineType", "1024_cascade"))),
                    "decimation": int(entry.get("decimation", manifest.get("decimation", 100000))),
                    "tex_size": int(entry.get("textureSize", manifest.get("textureSize", 2048))),
                    "steps": int(entry.get("steps", manifest.get("steps", 12))),
                }
            )
        elif eng_name == "pixal3d":
            item_spec.update(
                {
                    "resolution": int(entry.get("resolution", manifest.get("resolution", 1536))),
                    "decimation": int(entry.get("decimation", manifest.get("decimation", 300000))),
                    "tex_size": int(entry.get("textureSize", manifest.get("textureSize", 2048))),
                    "manual_fov_deg": float(entry.get("manualFovDeg", manifest.get("manualFovDeg", 40.0))),
                }
            )
        elif eng_name == "hunyuan3d":
            item_spec.update(
                {
                    "max_num_view": int(entry.get("maxNumView", manifest.get("maxNumView", 6))),
                    "paint_res": int(entry.get("paintRes", manifest.get("paintRes", 512))),
                    "tex_size": int(entry.get("textureSize", manifest.get("textureSize", 2048))),
                    "steps": int(entry.get("steps", manifest.get("steps", 50))),
                }
            )
        else:
            item_spec.update(
                {
                    "simplify": float(entry.get("simplify", manifest.get("simplify", 0.95))),
                    "tex_size": int(entry.get("textureSize", manifest.get("textureSize", 1024))),
                    "steps": int(entry.get("steps", manifest.get("steps", 12))),
                    "multiimage_algo": str(entry.get("multiimageAlgo", manifest.get("multiimageAlgo", "stochastic"))),
                }
            )
        prepared.append(item_spec)

    if len(prepared) == 1:
        item = prepared[0]
        env_arg = build_gcp_mesh_env(item["entry"], manifest, item["inputs"], item["output"], engine=eng_name)
        if eng_name == "trellis2":
            mode_desc = item["pipeline_type"]
        elif eng_name == "pixal3d":
            mode_desc = f"{item['resolution']} single-view"
        elif eng_name == "hunyuan3d":
            mode_desc = "shape+pbr"
        else:
            mode_desc = f"{len(item['inputs'])}-view multi-image" if len(item["inputs"]) > 1 else "single-view"
        print(f"[mesh] Running '{item['name']}' ({eng_name} · {mode_desc}) on {job} ({region})...")
    else:
        batch_payload = [{k: v for k, v in item.items() if k != "entry"} for item in prepared]
        batch_rel = f"in/batch_{eng_name}_{int(time.time())}.json"
        tmp_batch = out_dir / ".banana-mesh-batch.json"
        tmp_batch.write_text(json.dumps(batch_payload, indent=2), encoding="utf-8")
        subprocess.run(["gcloud", "storage", "cp", str(tmp_batch), f"gs://{bucket}/{batch_rel}", "--quiet"], check=True)
        tmp_batch.unlink(missing_ok=True)
        env_prefix = "PYTORCH_CUDA_ALLOC_CONF=," if eng_name in ("trellis2", "pixal3d", "hunyuan3d") else ""
        env_arg = f"{env_prefix}BATCH_JSON_REL={batch_rel}"
        print(f"[mesh] Running {len(prepared)} models in 1 batched {eng_name} job on {job} ({region})...")

    t0 = time.monotonic()
    subprocess.run(
        [
            *eng["gcloud_prefix"],
            "run",
            "jobs",
            "execute",
            job,
            f"--project={project}",
            f"--region={region}",
            "--wait",
            f"--update-env-vars={env_arg}",
            "--quiet",
        ],
        check=True,
    )
    elapsed = time.monotonic() - t0
    total_cost = elapsed * eng["rate_per_sec"]

    jpeg_pack = (not args.no_jpeg) and bool(manifest.get("jpegTextures", eng_name in ("trellis2", "pixal3d")))
    jpeg_quality = int(manifest.get("jpegQuality", 92))

    for item in prepared:
        name = item["name"]
        entry = item["entry"]
        dest_glb = out_dir / f"{name}.glb"
        do_retopo = bool(args.retopo or entry.get("retopo", manifest.get("retopo", False)))
        raw_glb = (out_dir / "raw" / f"{name}.glb") if do_retopo else dest_glb
        raw_glb.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", f"gs://{bucket}/{item['output']}", str(raw_glb), "--quiet"], check=True)

        if do_retopo:
            r_faces = int(args.retopo_faces if args.retopo_faces is not None else entry.get("retopoFaces", manifest.get("retopoFaces", 3500)))
            r_tex = int(args.retopo_tex if args.retopo_tex is not None else entry.get("retopoTexSize", manifest.get("retopoTexSize", 1024)))
            r_sym = bool(args.retopo_symmetry or entry.get("retopoSymmetry", manifest.get("retopoSymmetry", False)))
            stats = retopo_bake_glb(
                raw_glb,
                dest_glb,
                target_faces=r_faces,
                tex_size=r_tex,
                symmetry=r_sym,
                jpeg_quality=jpeg_quality,
                no_jpeg=args.no_jpeg,
            )
            print(
                f"OK  {name:30s} -> {dest_glb} "
                f"({stats['mode']} {stats['high_tris']} -> {stats['low_tris']} tris, "
                f"{stats['before_bytes'] / (1024 * 1024):.2f} MB -> {stats['after_bytes'] / (1024 * 1024):.2f} MB PBR baked)"
            )
            if not getattr(args, "no_qa", False):
                try:
                    _import_cv2()
                    qa_out = out_dir / "qa" / f"{name}_qa.png"
                    qa_res = run_qa_3d(raw_glb, dest_glb, qa_out, holdout=True)
                    print(
                        f"    QA  [{qa_res['verdict']}] meanIoU={qa_res['mean_iou']:.4f} "
                        f"minIoU={qa_res['min_iou']:.4f} meanDiff={qa_res['mean_diff']:.1f} "
                        f"maxDefect={qa_res['max_defect_pct']:.2f}% -> {qa_out}"
                    )
                except SystemExit:
                    print("WARN: OpenCV not installed; skipping automatic QA.")
        elif jpeg_pack:
            before_b, after_b = repack_glb_jpeg(dest_glb, quality=jpeg_quality)
            if after_b < before_b:
                print(
                    f"OK  {name:30s} -> {dest_glb} "
                    f"({before_b / (1024 * 1024):.2f} MB -> {after_b / (1024 * 1024):.2f} MB JPEG-packed)"
                )
            else:
                print(f"OK  {name:30s} -> {dest_glb} ({after_b / (1024 * 1024):.2f} MB)")
        else:
            size_mb = dest_glb.stat().st_size / (1024 * 1024)
            print(f"OK  {name:30s} -> {dest_glb} ({size_mb:.2f} MB)")

        if args.preview:
            previews = render_blender_preview(dest_glb, preview_dir)
            if previews:
                print(f"    Blender 4-angle + face-zoom previews saved in {preview_dir}")

    print(
        f"Generated {len(prepared)} GLB model(s) in {elapsed:.1f}s ({eng_name}) | "
        f"Est. total GCP cost: ${total_cost:.4f} (idle: $0.00/hr)"
    )


def cmd_credits(args: argparse.Namespace) -> None:
    """Zero-cost preflight check: verify API key, model access, and whether prepayment credits are active."""
    key = load_api_key(args.env_file)
    model = args.model or DEFAULT_MODEL

    # 1. Check API key & model reachability
    try:
        info = api_json(f"{API_BASE}/v1beta/models/{model}", key)
        print(f"Model:   OK ({info.get('displayName') or model})")
    except RuntimeError as exc:
        print(f"Model:   ERROR ({exc})")
        raise SystemExit(1) from exc

    # 2. Zero-cost Files API upload + immediate delete probe (triggers HTTP 402 if prepay credits are depleted)
    upload_url = f"{API_BASE}/upload/v1beta/files?uploadType=media"
    req = urllib.request.Request(
        upload_url,
        data=b"{}\n",
        method="POST",
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/jsonl",
            "X-Goog-Upload-Protocol": "raw",
            "X-Goog-Upload-File-Name": "banana-batch-credit-probe.jsonl",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            uploaded = json.loads(resp.read().decode("utf-8"))
        file_name = (uploaded.get("file") or uploaded).get("name")
        if file_name:
            try:
                api_json(f"{API_BASE}/v1beta/{file_name}", key, method="DELETE", timeout=15)
            except RuntimeError:
                pass
        print("Credits: OK (prepayment/billing active — Files & Batch API accepted)")
        print("Note:    Google does not expose an exact dollar balance via API; view exact remaining credits at https://ai.studio/projects")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 402:
            print("Credits: DEPLETED (HTTP 402 — prepayment credits exhausted)")
            print("Action:  Top up prepayment credits at https://ai.studio/projects (separate from the monthly spend cap)")
            raise SystemExit(1) from None
        print(f"Credits: ERROR (HTTP {exc.code}: {body[:300]})")
        raise SystemExit(1) from None


def upsert_env_file(env_path: Path, updates: dict[str, str]) -> Path:
    """Create or update key=value entries in a chmod-600 .env file without clobbering unrelated keys."""
    env_path = env_path.expanduser().resolve()
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []

    remaining = {k: v for k, v in updates.items() if v is not None}
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                out_lines.append(f"{key}={remaining.pop(key)}")
                continue
        out_lines.append(line)

    if remaining:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        for key, val in remaining.items():
            out_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(out_lines).rstrip("\n") + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    return env_path


def cmd_setup(args: argparse.Namespace) -> None:
    """Save or switch GEMINI_API_KEY and default GCP 3D server settings in ~/.config/banana-batch/.env (or --env-file)."""
    env_path = Path(args.env_file).expanduser() if args.env_file else Path.home() / ".config" / "banana-batch" / ".env"
    updates: dict[str, str] = {}

    if args.api_key:
        updates["GEMINI_API_KEY"] = args.api_key.strip()
    if args.project:
        updates["BANANA_GCP_PROJECT"] = args.project.strip()
    if args.region:
        updates["BANANA_GCP_REGION"] = args.region.strip()
    if args.bucket:
        updates["BANANA_GCP_BUCKET"] = args.bucket.strip()

    if not updates:
        entered = getpass.getpass("Enter GEMINI_API_KEY (input hidden, leave blank to skip): ").strip()
        if entered:
            updates["GEMINI_API_KEY"] = entered
        proj = input("Default GCP project ID (leave blank to skip): ").strip()
        if proj:
            updates["BANANA_GCP_PROJECT"] = proj
        bkt = input("Default GCS bucket name (leave blank to skip): ").strip()
        if bkt:
            updates["BANANA_GCP_BUCKET"] = bkt
        reg = input(f"Default GCP region [{DEFAULT_GCP_REGION}] (leave blank to skip): ").strip()
        if reg:
            updates["BANANA_GCP_REGION"] = reg

    if not updates:
        print("No values changed.")
        return

    saved = upsert_env_file(env_path, updates)
    masked_keys = [f"{k}=<set>" if "KEY" in k else f"{k}={v}" for k, v in updates.items()]
    print(f"Saved config to {saved} (chmod 600): {', '.join(masked_keys)}")
    print("Tip: Run `banana-batch credits` to verify the new key, or pass `--env-file <path>` to switch profiles anytime.")


GCP_ENGINE_SETUP_SPECS: dict[str, dict] = {
    "trellis2": {
        "dir_name": "trellis2-job",
        "image_name": "trellis2-blackwell",
        "script_gcs_name": "run_job_v2.py",
        "job_name": "trellis2-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "gpu_type": "nvidia-rtx-pro-6000",
        "gpu_count": "0.5",
        "cpu": "10",
        "memory": "40Gi",
        "timeout": "1200s",
        "extra_env": "PYTORCH_CUDA_ALLOC_CONF=",
        "requires_hf_login": True,
        "hf_repos": [
            {"repo_id": "microsoft/TRELLIS.2-4B", "ignore_patterns": ["*shape_enc_*", "*tex_enc_*"]},
            {"repo_id": "microsoft/TRELLIS-image-large", "allow_patterns": ["*ss_dec_conv3d_16l8_fp16*"]},
            {"repo_id": "ZhengPeng7/BiRefNet"},
            {"repo_id": "facebook/dinov3-vitl16-pretrain-lvd1689m"},
        ],
    },
    "pixal3d": {
        "dir_name": "pixal3d-job",
        "image_name": "pixal3d-blackwell",
        "script_gcs_name": "run_pixal3d.py",
        "job_name": "pixal3d-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "gpu_type": "nvidia-rtx-pro-6000",
        "gpu_count": "0.5",
        "cpu": "10",
        "memory": "40Gi",
        "timeout": "1800s",
        "extra_env": "PYTORCH_CUDA_ALLOC_CONF=",
        "requires_hf_login": True,
        "hf_repos": [
            {"repo_id": "ZhengPeng7/BiRefNet"},
            {"repo_id": "facebook/dinov3-vitl16-pretrain-lvd1689m"},
        ],
    },
    "hunyuan3d": {
        "dir_name": "hunyuan3d-job",
        "image_name": "hunyuan3d-21-blackwell",
        "script_gcs_name": "run_job_hunyuan.py",
        "job_name": "hunyuan3d-pro6000-job",
        "gcloud_prefix": ["gcloud", "beta"],
        "gpu_type": "nvidia-rtx-pro-6000",
        "gpu_count": "0.5",
        "cpu": "10",
        "memory": "40Gi",
        "timeout": "1200s",
        "extra_env": "PYTORCH_CUDA_ALLOC_CONF=",
        "requires_hf_login": False,
        "hf_repos": [
            {"repo_id": "tencent/Hunyuan3D-2.1"},
            {"repo_id": "facebook/dinov2-giant", "ignore_patterns": ["pytorch_model.bin"]},
        ],
    },
    "trellis1": {
        "dir_name": "trellis-job",
        "image_name": "trellis-l4",
        "script_gcs_name": "run_job.py",
        "job_name": "trellis-l4-job",
        "gcloud_prefix": ["gcloud"],
        "gpu_type": "nvidia-l4",
        "gpu_count": "1",
        "cpu": "4",
        "memory": "16Gi",
        "timeout": "900s",
        "extra_env": "",
        "requires_hf_login": False,
        "hf_repos": [
            {"repo_id": "microsoft/TRELLIS-image-large"},
        ],
    },
}


def build_setup_gcp_plan(
    project: str,
    region: str = DEFAULT_GCP_REGION,
    bucket: str | None = None,
    ar_repo: str = "banana-batch-3d",
    engine: str = DEFAULT_MESH_ENGINE,
    repo_root: Path | None = None,
    skip_weights: bool = False,
    skip_build: bool = False,
) -> dict:
    """Build the ordered, idempotent provisioning plan to recreate the zero-idle 3D GPU stack on any GCP project."""
    if engine not in GCP_ENGINE_SETUP_SPECS:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from: {', '.join(GCP_ENGINE_SETUP_SPECS)}")
    spec = GCP_ENGINE_SETUP_SPECS[engine]
    root = (repo_root or Path(__file__).resolve().parent).resolve()
    gcp_dir = root / "gcp" / spec["dir_name"]
    resolved_bucket = bucket or f"banana-batch-3d-{project}"
    image_uri = f"{region}-docker.pkg.dev/{project}/{ar_repo}/{spec['image_name']}:latest"
    script_src = gcp_dir / "run_job.py"
    script_dst = f"gs://{resolved_bucket}/scripts/{spec['script_gcs_name']}"

    steps: list[dict] = [
        {
            "name": "Enable GCP APIs",
            "cmd": [
                "gcloud", "services", "enable",
                "run.googleapis.com",
                "cloudbuild.googleapis.com",
                "artifactregistry.googleapis.com",
                "storage.googleapis.com",
                f"--project={project}",
                "--quiet",
            ],
        },
        {
            "name": f"Ensure Artifact Registry repo '{ar_repo}' ({region})",
            "check_cmd": [
                "gcloud", "artifacts", "repositories", "describe", ar_repo,
                f"--location={region}", f"--project={project}", "--quiet",
            ],
            "cmd": [
                "gcloud", "artifacts", "repositories", "create", ar_repo,
                "--repository-format=docker",
                f"--location={region}",
                f"--project={project}",
                "--description=banana-batch reusable 3D GPU containers",
                "--quiet",
            ],
        },
        {
            "name": f"Ensure GCS bucket gs://{resolved_bucket}",
            "check_cmd": ["gcloud", "storage", "buckets", "describe", f"gs://{resolved_bucket}", f"--project={project}", "--quiet"],
            "cmd": [
                "gcloud", "storage", "buckets", "create", f"gs://{resolved_bucket}",
                f"--project={project}",
                f"--location={region}",
                "--uniform-bucket-level-access",
                "--quiet",
            ],
        },
        {
            "name": f"Upload hot-patchable runner script -> {script_dst}",
            "cmd": ["gcloud", "storage", "cp", str(script_src), script_dst, "--quiet"],
        },
    ]

    if not skip_weights:
        steps.append(
            {
                "name": f"Cache Hugging Face weights to gs://{resolved_bucket}/cache/hf/hub/",
                "kind": "seed_weights",
                "repos": spec["hf_repos"],
                "bucket": resolved_bucket,
                "requires_hf_login": spec["requires_hf_login"],
            }
        )

    if not skip_build:
        steps.append(
            {
                "name": f"Build & push {image_uri} on Cloud Build (E2_HIGHCPU_8)",
                "cwd": str(gcp_dir),
                "cmd": [
                    "gcloud", "builds", "submit",
                    "--config=cloudbuild.yaml",
                    f"--project={project}",
                    f"--region={region}",
                    f"--substitutions=_REGION={region},_AR_REPO={ar_repo}",
                    "--quiet",
                    ".",
                ],
            }
        )

    deploy_cmd = [
        *spec["gcloud_prefix"], "run", "jobs", "deploy", spec["job_name"],
        f"--project={project}",
        f"--region={region}",
        f"--image={image_uri}",
        "--command=/bin/sh",
        f"--args=-c,exec python /mnt/gcs/scripts/{spec['script_gcs_name']}",
        f"--gpu={spec['gpu_count']}",
        f"--gpu-type={spec['gpu_type']}",
        "--no-gpu-zonal-redundancy",
        f"--cpu={spec['cpu']}",
        f"--memory={spec['memory']}",
        "--max-retries=0",
        f"--task-timeout={spec['timeout']}",
        f"--add-volume=name=gcs,type=cloud-storage,bucket={resolved_bucket}",
        "--add-volume-mount=volume=gcs,mount-path=/mnt/gcs",
        "--quiet",
    ]
    if spec["extra_env"]:
        deploy_cmd.append(f"--set-env-vars={spec['extra_env']}")

    steps.append(
        {
            "name": f"Deploy zero-idle Cloud Run GPU job '{spec['job_name']}' ($0/hr idle)",
            "cmd": deploy_cmd,
        }
    )

    return {
        "engine": engine,
        "project": project,
        "region": region,
        "bucket": resolved_bucket,
        "ar_repo": ar_repo,
        "job_name": spec["job_name"],
        "image_uri": image_uri,
        "steps": steps,
    }


def _seed_hf_weights_to_gcs(repos: list[dict], bucket: str, requires_hf_login: bool) -> None:
    if requires_hf_login:
        chk = subprocess.run(["uvx", "--from", "huggingface_hub", "hf", "auth", "whoami"], capture_output=True, text=True)
        if chk.returncode != 0:
            raise SystemExit(
                "TRELLIS.2 requires one-time Hugging Face approval for Meta DINOv3:\n"
                "  1. Request access at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m\n"
                "  2. Run: uvx --from huggingface_hub hf auth login\n"
                "  3. Re-run `banana-batch setup-gcp ...` (weights will cache offline in GCS forever!)"
            )

    seed_code = """
import json, shutil, subprocess, sys
from pathlib import Path
from huggingface_hub import snapshot_download

repos = json.loads(sys.argv[1])
bucket = sys.argv[2]
cache = Path('/tmp/banana_hf_seed')
stage = Path('/tmp/banana_hf_stage')
if stage.exists():
    shutil.rmtree(stage)

for spec in repos:
    repo_id = spec['repo_id']
    print(f'[seed] Downloading {repo_id}...', flush=True)
    kwargs = {'repo_id': repo_id, 'cache_dir': str(cache / 'hub')}
    if spec.get('allow_patterns'):
        kwargs['allow_patterns'] = spec['allow_patterns']
    if spec.get('ignore_patterns'):
        kwargs['ignore_patterns'] = spec['ignore_patterns']
    snap = Path(snapshot_download(**kwargs))
    repo_dir = snap.parent.parent
    dest = stage / repo_dir.name
    shutil.copytree(repo_dir / 'refs', dest / 'refs', dirs_exist_ok=True)
    shutil.copytree(repo_dir / 'snapshots', dest / 'snapshots', symlinks=False, dirs_exist_ok=True)
    print(f'[seed] Uploading {repo_dir.name} -> gs://{bucket}/cache/hf/hub/...', flush=True)
    subprocess.run(['gcloud', 'storage', 'cp', '-r', str(dest), f'gs://{bucket}/cache/hf/hub/', '--quiet'], check=True)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.rmtree(repo_dir, ignore_errors=True)
shutil.rmtree(stage, ignore_errors=True)
shutil.rmtree(cache, ignore_errors=True)
print('[seed] All weights cached cleanly in GCS!', flush=True)
"""
    subprocess.run(
        ["uv", "run", "--with", "huggingface_hub", "python", "-c", seed_code, json.dumps(repos), bucket],
        check=True,
    )


def cmd_setup_gcp(args: argparse.Namespace) -> None:
    """Recreate the entire zero-idle GCP Cloud Run 3D server (APIs, AR, GCS, weights, Docker build, Job, .env) on any GCP project."""
    engine = args.engine or DEFAULT_MESH_ENGINE
    plan = build_setup_gcp_plan(
        project=args.project,
        region=args.region or DEFAULT_GCP_REGION,
        bucket=args.bucket,
        ar_repo=args.ar_repo or "banana-batch-3d",
        engine=engine,
        skip_weights=args.skip_weights,
        skip_build=args.skip_build,
    )

    print(f"=== banana-batch setup-gcp ({engine}) ===")
    print(f"  Project : {plan['project']}")
    print(f"  Region  : {plan['region']}")
    print(f"  Bucket  : gs://{plan['bucket']}")
    print(f"  Image   : {plan['image_uri']}")
    print(f"  Job     : {plan['job_name']} ($0/hr idle)")

    if args.dry_run:
        print("\n[dry-run] Planned steps:")
        for idx, step in enumerate(plan["steps"], start=1):
            print(f"  {idx}. {step['name']}")
            if step.get("cmd"):
                print(f"     $ {' '.join(step['cmd'])}")
            elif step.get("kind") == "seed_weights":
                names = ", ".join(r["repo_id"] for r in step["repos"])
                print(f"     (uv run huggingface_hub -> gs://{step['bucket']}/cache/hf/hub/: {names})")
        env_path = Path(args.env_file).expanduser() if args.env_file else Path.home() / ".config" / "banana-batch" / ".env"
        print(f"  {len(plan['steps']) + 1}. Save BANANA_GCP_PROJECT / REGION / BUCKET to {env_path}")
        return

    for idx, step in enumerate(plan["steps"], start=1):
        print(f"\n[{idx}/{len(plan['steps'])}] {step['name']}...")
        if step.get("kind") == "seed_weights":
            _seed_hf_weights_to_gcs(step["repos"], step["bucket"], step["requires_hf_login"])
            continue
        if step.get("check_cmd"):
            chk = subprocess.run(step["check_cmd"], capture_output=True)
            if chk.returncode == 0:
                print("  Already exists — skipping.")
                continue
        subprocess.run(step["cmd"], cwd=step.get("cwd"), check=True)

    env_path = Path(args.env_file).expanduser() if args.env_file else Path.home() / ".config" / "banana-batch" / ".env"
    updates = {
        "BANANA_GCP_PROJECT": plan["project"],
        "BANANA_GCP_REGION": plan["region"],
        "BANANA_GCP_BUCKET": plan["bucket"],
    }
    if args.api_key:
        updates["GEMINI_API_KEY"] = args.api_key.strip()
    saved = upsert_env_file(env_path, updates)
    print(f"\nDONE! Saved defaults to {saved}. You can now run `banana-batch mesh <meshes.json> --preview` from any project!")
    print("Tip: Add a $10 safety budget alert in GCP Billing (Billing -> Budgets & alerts) so GPU usage never surprises you.")


def fetch_gcp_mesh_status(
    project: str,
    region: str,
    job: str,
    engine: str,
    limit: int = 5,
    log_lines: int = 20,
) -> dict:
    """Query Cloud Run executions & container progress logs for a banana-batch 3D GPU job."""
    rate = MESH_ENGINES.get(engine, MESH_ENGINES[DEFAULT_MESH_ENGINE])["rate_per_sec"]
    proc = subprocess.run(
        [
            "gcloud", "run", "jobs", "executions", "list",
            f"--job={job}",
            f"--region={region}",
            f"--project={project}",
            f"--limit={limit}",
            "--format=json",
            "--quiet",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return {"job": job, "engine": engine, "error": proc.stderr.strip() or "Failed to list executions", "executions": [], "logs": []}

    raw_execs = json.loads(proc.stdout or "[]")
    executions = []
    now = datetime.now(timezone.utc)
    for ex in raw_execs:
        meta = ex.get("metadata") or {}
        st = ex.get("status") or {}
        name = meta.get("name", "?")
        start_s = st.get("startTime") or meta.get("creationTimestamp")
        comp_s = st.get("completionTime")
        conds = st.get("conditions") or []
        state = "RUNNING"
        for c in conds:
            if c.get("type") == "Completed":
                if c.get("status") == "True":
                    state = "SUCCEEDED"
                elif c.get("status") == "False":
                    state = "FAILED"
                break
        dur_sec = None
        if start_s:
            try:
                t0 = datetime.fromisoformat(start_s.replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(comp_s.replace("Z", "+00:00")) if comp_s else now
                dur_sec = max(0.0, (t1 - t0).total_seconds())
            except ValueError:
                pass
        executions.append(
            {
                "name": name,
                "state": state,
                "startTime": start_s,
                "completionTime": comp_s,
                "durationSec": dur_sec,
                "estCost": (dur_sec * rate) if dur_sec is not None else None,
                "consoleUrl": f"https://console.cloud.google.com/run/jobs/executions/details/{region}/{name}?project={project}",
            }
        )

    logs: list[str] = []
    if executions and log_lines > 0:
        latest_name = executions[0]["name"]
        log_proc = subprocess.run(
            [
                "gcloud", "logging", "read",
                f'resource.type="cloud_run_job" AND labels."run.googleapis.com/execution_name"="{latest_name}"',
                f"--project={project}",
                f"--limit={log_lines}",
                "--format=value(timestamp,textPayload)",
                "--order=desc",
            ],
            capture_output=True,
            text=True,
        )
        if log_proc.returncode == 0:
            lines = [ln.strip() for ln in log_proc.stdout.splitlines() if ln.strip()]
            lines.reverse()
            # Filter out noisy gcsfuse startup/mount dumps
            logs = [ln for ln in lines if "GCSFuse Config" not in ln and "MountConfigsHeader" not in ln and "mount-id=" not in ln][-log_lines:]

    return {"job": job, "engine": engine, "executions": executions, "logs": logs}


def cmd_mesh_status(args: argparse.Namespace) -> None:
    """Inspect active/recent GCP Cloud Run 3D GPU executions and stream latest container progress logs."""
    project = args.project or load_env_value("BANANA_GCP_PROJECT", args.env_file)
    if not project:
        raise SystemExit("GCP project required: pass --project or configure BANANA_GCP_PROJECT via `banana-batch setup`.")
    region = args.region or load_env_value("BANANA_GCP_REGION", args.env_file) or DEFAULT_GCP_REGION
    engine = args.engine or DEFAULT_MESH_ENGINE
    job = args.job or MESH_ENGINES[engine]["default_job"]

    info = fetch_gcp_mesh_status(project, region, job, engine, limit=args.limit, log_lines=args.logs)
    if info.get("error"):
        raise SystemExit(f"ERROR querying {job}: {info['error']}")

    print(f"=== {job} ({engine} · {region} · {project}) ===")
    if not info["executions"]:
        print("  (no executions yet)")
        return
    for ex in info["executions"]:
        dur = f"{ex['durationSec']:.0f}s" if ex["durationSec"] is not None else "—"
        cost = f"~${ex['estCost']:.3f}" if ex["estCost"] is not None else "—"
        print(f"  {ex['name']:32s} {ex['state']:10s} {dur:>6s}  {cost}")
    if info["logs"]:
        print(f"\nLatest logs ({info['executions'][0]['name']}):")
        for ln in info["logs"]:
            print(f"  {ln}")


def collect_monitor_snapshot(project: str | None, region: str, root_dir: Path) -> dict:
    """Collect live status for Cloud Run 3D jobs, Cloud Builds, and local 2D Gemini batch job files."""
    gpu_jobs: list[dict] = []
    builds: list[dict] = []

    if project:
        for eng_name, spec in MESH_ENGINES.items():
            st = fetch_gcp_mesh_status(project, region, spec["default_job"], eng_name, limit=2, log_lines=10)
            if not st.get("error") and st["executions"]:
                gpu_jobs.append(st)

        b_proc = subprocess.run(
            [
                "gcloud", "builds", "list",
                f"--region={region}",
                f"--project={project}",
                "--limit=5",
                "--format=json",
                "--quiet",
            ],
            capture_output=True,
            text=True,
        )
        if b_proc.returncode == 0:
            now = datetime.now(timezone.utc)
            for b in json.loads(b_proc.stdout or "[]"):
                st_s = b.get("startTime") or b.get("createTime")
                fn_s = b.get("finishTime")
                dur = None
                if st_s:
                    try:
                        t0 = datetime.fromisoformat(st_s.replace("Z", "+00:00"))
                        t1 = datetime.fromisoformat(fn_s.replace("Z", "+00:00")) if fn_s else now
                        dur = max(0.0, (t1 - t0).total_seconds())
                    except ValueError:
                        pass
                imgs = b.get("images") or []
                builds.append(
                    {
                        "id": (b.get("id") or "")[:8],
                        "status": b.get("status", "?"),
                        "image": imgs[0].split("/")[-1] if imgs else "docker-build",
                        "durationSec": dur,
                        "estCost": (dur / 60.0 * 0.024) if dur is not None else None,
                        "logUrl": b.get("logUrl", ""),
                    }
                )

    local_batches: list[dict] = []
    if root_dir.exists():
        for jf in sorted(root_dir.rglob(".banana-batch-job.json"))[:12]:
            try:
                meta = json.loads(jf.read_text(encoding="utf-8"))
                local_batches.append(
                    {
                        "path": str(jf.relative_to(root_dir)),
                        "job": meta.get("jobName") or meta.get("name") or meta.get("job") or "?",
                        "model": meta.get("model", DEFAULT_MODEL),
                        "submittedAt": meta.get("submittedAt", ""),
                    }
                )
            except Exception:
                pass

    return {
        "updatedAt": time.strftime("%I:%M:%S %p"),
        "project": project or "(unset)",
        "region": region,
        "gpuJobs": gpu_jobs,
        "builds": builds,
        "localBatches": local_batches,
    }


MONITOR_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>banana-batch · Live Job Monitor</title>
  <style>
    :root {
      --bg-l: #f4f7fb; --bg-d: #0b1120;
      --card-l: #ffffff; --card-d: #131c31;
      --border-l: #d7e2f0; --border-d: #263556;
      --text-l: #0f172a; --text-d: #e6eefc;
      --muted-l: #475569; --muted-d: #94a3b8;
      --accent-l: #0284c7; --accent-d: #38bdf8;
      --ok-l: #15803d; --ok-d: #4ade80;
      --err-l: #b91c1c; --err-d: #f87171;
      --bg: var(--bg-l); --card: var(--card-l); --border: var(--border-l);
      --text: var(--text-l); --muted: var(--muted-l); --accent: var(--accent-l);
      --ok: var(--ok-l); --err: var(--err-l);
      color-scheme: light dark;
    }
    @media (prefers-color-scheme: dark) {
      :root { --bg: var(--bg-d); --card: var(--card-d); --border: var(--border-d); --text: var(--text-d); --muted: var(--muted-d); --accent: var(--accent-d); --ok: var(--ok-d); --err: var(--err-d); }
    }
    @supports (color: light-dark(white, black)) {
      :root {
        --bg: light-dark(var(--bg-l), var(--bg-d)); --card: light-dark(var(--card-l), var(--card-d));
        --border: light-dark(var(--border-l), var(--border-d)); --text: light-dark(var(--text-l), var(--text-d));
        --muted: light-dark(var(--muted-l), var(--muted-d)); --accent: light-dark(var(--accent-l), var(--accent-d));
        --ok: light-dark(var(--ok-l), var(--ok-d)); --err: light-dark(var(--err-l), var(--err-d));
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1160px; margin: 0 auto; padding: 20px 22px 48px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 18px; }
    h1 { margin: 0; font-size: 1.4rem; }
    h2 { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin: 22px 0 10px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 15px 17px; }
    .row { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px; }
    .badge { font-size: 0.7rem; font-weight: 800; padding: 2px 8px; border-radius: 999px; text-transform: uppercase; }
    .SUCCEEDED, .SUCCESS { background: color-mix(in srgb, var(--ok) 18%, transparent); color: var(--ok); }
    .RUNNING, .WORKING { background: color-mix(in srgb, var(--accent) 20%, transparent); color: var(--accent); }
    .FAILED, .FAILURE { background: color-mix(in srgb, var(--err) 20%, transparent); color: var(--err); }
    .muted { color: var(--muted); font-size: 0.82rem; }
    a { color: var(--accent); text-decoration: none; font-weight: 600; font-size: 0.8rem; }
    pre { margin: 10px 0 0; padding: 10px; border-radius: 8px; background: #070d19; color: #cbd5e1; color-scheme: dark; font-size: 0.72rem; max-height: 170px; overflow: auto; white-space: pre-wrap; word-break: break-word; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>banana-batch · Live Job Monitor</h1>
      <div class="muted" id="meta">Loading...</div>
    </header>
    <h2>Cloud Run 3D GPU Jobs ($0/hr Idle)</h2>
    <div id="gpu" class="grid"></div>
    <h2>Recent Cloud Builds</h2>
    <div id="builds" class="grid"></div>
    <h2>Local 2D Gemini Batch Jobs</h2>
    <div id="batches" class="grid"></div>
  </div>
  <script>
    const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
    const fmt = s => s == null ? "—" : (s >= 60 ? `${Math.floor(s/60)}m ${Math.round(s%60)}s` : `${Math.round(s)}s`);
    async function tick() {
      const r = await fetch("/api/status", { cache: "no-store" });
      const d = await r.json();
      document.getElementById("meta").textContent = `${d.project} (${d.region}) · Updated ${d.updatedAt} (auto 5s)`;
      document.getElementById("gpu").innerHTML = (d.gpuJobs || []).map(j => {
        const ex = j.executions[0] || {};
        const cost = ex.estCost != null ? `~$${ex.estCost.toFixed(3)}` : "—";
        const logs = (j.logs || []).join("\\n") || "(no recent log lines)";
        return `<div class="card"><div class="row"><strong>${esc(j.job)}</strong><span class="badge ${esc(ex.state)}">${esc(ex.state)}</span></div>` +
          `<div class="muted">${esc(j.engine)} · ${esc(ex.name)} · ${fmt(ex.durationSec)} · ${cost} · <a href="${esc(ex.consoleUrl)}" target="_blank">Logs ↗</a></div>` +
          `<pre>${esc(logs)}</pre></div>`;
      }).join("") || `<div class="muted">No Cloud Run GPU executions found yet.</div>`;
      document.getElementById("builds").innerHTML = (d.builds || []).map(b => {
        const cost = b.estCost != null ? `~$${b.estCost.toFixed(2)}` : "—";
        return `<div class="card"><div class="row"><strong>${esc(b.image)}</strong><span class="badge ${esc(b.status)}">${esc(b.status)}</span></div>` +
          `<div class="muted">${esc(b.id)} · ${fmt(b.durationSec)} · ${cost} ${b.logUrl ? `· <a href="${esc(b.logUrl)}" target="_blank">Cloud Build ↗</a>` : ""}</div></div>`;
      }).join("") || `<div class="muted">No recent Cloud Builds.</div>`;
      document.getElementById("batches").innerHTML = (d.localBatches || []).map(b =>
        `<div class="card"><div class="row"><strong>${esc(b.path)}</strong><span class="muted">${esc(b.model)}</span></div><div class="muted">${esc(b.job)}</div></div>`
      ).join("") || `<div class="muted">No .banana-batch-job.json files found under current directory.</div>`;
    }
    tick();
    setInterval(tick, 5000);
  </script>
</body>
</html>
"""


def cmd_monitor(args: argparse.Namespace) -> None:
    """Start a local live-refreshing web dashboard monitoring Cloud Run 3D GPU jobs, Cloud Builds, and 2D Gemini batches."""
    project = args.project or load_env_value("BANANA_GCP_PROJECT", args.env_file)
    region = args.region or load_env_value("BANANA_GCP_REGION", args.env_file) or DEFAULT_GCP_REGION
    root_dir = Path(args.root or ".").resolve()
    port = int(args.port)

    state = {"payload": collect_monitor_snapshot(project, region, root_dir), "lock": threading.Lock()}

    def poller() -> None:
        while True:
            time.sleep(5)
            snap = collect_monitor_snapshot(project, region, root_dir)
            with state["lock"]:
                state["payload"] = snap

    threading.Thread(target=poller, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_GET(self):
            if self.path.startswith("/api/status"):
                with state["lock"]:
                    body = json.dumps(state["payload"]).encode("utf-8")
                ctype = "application/json; charset=utf-8"
            else:
                body = MONITOR_HTML.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"banana-batch Live Job Monitor running at http://localhost:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="banana-batch", description="Nano Banana 3 Batch API & sprite pipeline CLI")
    parser.add_argument("--env-file", help="Path to .env file containing GEMINI_API_KEY")
    sub = parser.add_subparsers(dest="command", required=True)

    p_st_cfg = sub.add_parser("setup", aliases=["configure"], help="Save or switch GEMINI_API_KEY and GCP defaults in ~/.config/banana-batch/.env (or --env-file)")
    p_st_cfg.add_argument("--api-key", help="Gemini API key to save (or omit to prompt securely)")
    p_st_cfg.add_argument("--project", help="Default GCP project ID")
    p_st_cfg.add_argument("--region", help=f"Default GCP region (e.g. {DEFAULT_GCP_REGION})")
    p_st_cfg.add_argument("--bucket", help="Default GCS bucket name")
    p_st_cfg.set_defaults(func=cmd_setup)

    p_sg = sub.add_parser("setup-gcp", help="Recreate the entire zero-idle GCP Cloud Run 3D server (APIs, AR, GCS, weights, build, job, .env) on any GCP project")
    p_sg.add_argument("--project", required=True, help="Target GCP project ID")
    p_sg.add_argument("--region", default=DEFAULT_GCP_REGION, help=f"GCP region (default: {DEFAULT_GCP_REGION})")
    p_sg.add_argument("--bucket", help="GCS bucket name (default: banana-batch-3d-<project>)")
    p_sg.add_argument("--ar-repo", default="banana-batch-3d", help="Artifact Registry Docker repo name (default: banana-batch-3d)")
    p_sg.add_argument("--engine", choices=list(GCP_ENGINE_SETUP_SPECS), default=DEFAULT_MESH_ENGINE, help=f"3D engine to deploy (default: {DEFAULT_MESH_ENGINE})")
    p_sg.add_argument("--api-key", help="Optional GEMINI_API_KEY to save alongside the new GCP config")
    p_sg.add_argument("--skip-weights", action="store_true", help="Skip downloading/uploading HF model weights to GCS")
    p_sg.add_argument("--skip-build", action="store_true", help="Skip Cloud Build Docker image build")
    p_sg.add_argument("--dry-run", action="store_true", help="Print every exact step & gcloud command without executing")
    p_sg.set_defaults(func=cmd_setup_gcp)

    p_cr = sub.add_parser("credits", aliases=["check"], help="Zero-cost check for API key, model access, and active credits")
    p_cr.add_argument("--model", default=DEFAULT_MODEL, help=f"Model to verify (default: {DEFAULT_MODEL})")
    p_cr.set_defaults(func=cmd_credits)

    p_est = sub.add_parser("estimate", help="Estimate Standard vs Batch API cost")
    p_est.add_argument("manifest", help="Path to assets.json")
    p_est.add_argument("--only", help="Comma-separated subset of asset names")
    p_est.set_defaults(func=cmd_estimate)

    p_sub = sub.add_parser("submit", help="Upload JSONL and submit a 50%%-off Batch API job")
    p_sub.add_argument("manifest", help="Path to assets.json")
    p_sub.add_argument("--only", help="Comma-separated subset of asset names")
    p_sub.add_argument("--name", help="Display name for the batch job")
    p_sub.set_defaults(func=cmd_submit)

    p_st = sub.add_parser("status", help="Check status of a batch job")
    p_st.add_argument("job", help="Path to .banana-batch-job.json or batch job name")
    p_st.set_defaults(func=cmd_status)

    p_ft = sub.add_parser("fetch", help="Download completed batch results and print exact cost")
    p_ft.add_argument("job", help="Path to .banana-batch-job.json or batch job name")
    p_ft.add_argument("--manifest", help="Path to assets.json (optional if recorded in job file)")
    p_ft.add_argument("--export", action="store_true", help="Also run local chroma-key WebP exporter")
    p_ft.set_defaults(func=cmd_fetch)

    p_rn = sub.add_parser("run-now", help="Run synchronously on Standard tier (fast for small sets)")
    p_rn.add_argument("manifest", help="Path to assets.json")
    p_rn.add_argument("--only", help="Comma-separated subset of asset names")
    p_rn.add_argument("--workers", type=int, default=4, help="Parallel worker count (default: 4)")
    p_rn.add_argument("--export", action="store_true", help="Also run local chroma-key WebP exporter")
    p_rn.set_defaults(func=cmd_run_now)

    p_ex = sub.add_parser("export", help="Locally key #FF00FF, despill, slice strips, and export WebP/PNG")
    p_ex.add_argument("manifest", help="Path to assets.json")
    p_ex.add_argument("--pixel-art", action="store_true", help="Use contrast-aware pixel-art downscaling (preserves 1px outlines, binary alpha)")
    p_ex.add_argument("--format", choices=["webp", "png"], help="Override output image format (default: png for pixelArt, webp otherwise)")
    p_ex.set_defaults(func=cmd_export)

    p_mu = sub.add_parser("music", help="Generate music/jingles via Lyria (lyria-4 / lyria-3.5 / lyria-3-pro-preview / lyria-3-clip-preview)")
    p_mu.add_argument("manifest", help="Path to music.json")
    p_mu.add_argument("--only", help="Comma-separated subset of track names")
    p_mu.add_argument("--workers", type=int, default=3, help="Parallel worker count (default: 3)")
    p_mu.add_argument("--estimate", action="store_true", help="Estimate cost without calling the API")
    p_mu.set_defaults(func=cmd_music)

    p_tt = sub.add_parser("tts", help="Generate voice/announcer WAVs via Gemini TTS (auto-wraps PCM to WAV)")
    p_tt.add_argument("manifest", help="Path to tts.json")
    p_tt.add_argument("--only", help="Comma-separated subset of line names")
    p_tt.add_argument("--workers", type=int, default=4, help="Parallel worker count (default: 4)")
    p_tt.add_argument("--estimate", action="store_true", help="Estimate cost without calling the API")
    p_tt.set_defaults(func=cmd_tts)

    p_me = sub.add_parser("mesh", aliases=["glb"], help="Convert reference PNGs to 3D PBR .glb via zero-idle GCP Cloud Run (TRELLIS.2 Blackwell default)")
    p_me.add_argument("manifest", help="Path to meshes.json")
    p_me.add_argument("--only", help="Comma-separated subset of model names")
    p_me.add_argument("--engine", choices=list(MESH_ENGINES), help=f"3D engine (default: {DEFAULT_MESH_ENGINE})")
    p_me.add_argument("--project", help="GCP project ID (or BANANA_GCP_PROJECT)")
    p_me.add_argument("--region", help=f"GCP Cloud Run region (default: {DEFAULT_GCP_REGION})")
    p_me.add_argument("--job", help=f"Cloud Run Job name (default per engine; trellis2={DEFAULT_GCP_JOB})")
    p_me.add_argument("--bucket", help="GCS bucket mounted by the Cloud Run Job")
    p_me.add_argument("--estimate", action="store_true", help="Estimate GCP GPU cost without running a job")
    p_me.add_argument("--preview", action="store_true", help="Render 4-angle + 2x face-zoom PNG previews via local headless Blender")
    p_me.add_argument("--no-jpeg", action="store_true", help="Keep raw uncompressed PNG textures inside exported GLB (skip core-glTF JPEG packing)")
    p_me.add_argument("--retopo", action="store_true", help="Auto-run local Blender QuadriFlow retopo + Cycles High-to-Low PBR bake (saves raw high-poly in <outDir>/raw/)")
    p_me.add_argument("--retopo-faces", type=int, help="Target quad faces for --retopo (default: 3500 or manifest retopoFaces)")
    p_me.add_argument("--retopo-tex", type=int, help="Baked PBR texture size for --retopo (default: 1024 or manifest retopoTexSize)")
    p_me.add_argument("--retopo-symmetry", action="store_true", help="Enable X-axis QuadriFlow symmetry during --retopo (recommended for characters)")
    p_me.add_argument("--no-qa", action="store_true", help="Skip automatic OpenCV visual QA after --retopo")
    p_me.set_defaults(func=cmd_mesh)

    p_rt = sub.add_parser("retopo", help="Local Blender QuadriFlow quad retopo + Cycles High-to-Low Albedo/Normal/Roughness/AO PBR bake ($0)")
    p_rt.add_argument("input", help="Path to a high-poly .glb file or directory of .glb files")
    p_rt.add_argument("-o", "--out", help="Output .glb file or directory (default: <stem>-retopo.glb or <dir>/retopo/)")
    p_rt.add_argument("--in-place", action="store_true", help="Overwrite input .glb file(s) in place")
    p_rt.add_argument("--target-faces", type=int, default=3500, help="Target QuadriFlow face count (default: 3500; ~1400-3000 props, ~6000-8000 rigged chars)")
    p_rt.add_argument("--tex-size", type=int, default=1024, help="Baked PBR map resolution in px (default: 1024)")
    p_rt.add_argument("--symmetry", action="store_true", help="Enable X-axis QuadriFlow symmetry (recommended for characters)")
    p_rt.add_argument("--ao-strength", type=float, default=0.22, help="Crevice AO multiply strength into Base Color (default: 0.22; 0 disables AO bake)")
    p_rt.add_argument("--normal-strength", type=float, default=0.85, help="Tangent Normal Map strength on exported material (default: 0.85; 0 disables normal bake)")
    p_rt.add_argument("--clean-albedo", action="store_true", help="Clean toybox Albedo + uniform Roughness (skips 8-sample AO & tangent normalMap; ideal for smooth snow foliage & Three.js SkinnedMesh)")
    p_rt.add_argument("--lod", type=int, help="Also export a 2-tier LOD pair: <stem>-lod0.glb (--target-faces) + <stem>.glb (--lod faces) for zero-pop-in instanced forests")
    p_rt.add_argument("--samples", type=int, default=8, help="Cycles CPU bake samples (default: 8)")
    p_rt.add_argument("--jpeg-quality", type=int, default=88, help="Exported glTF JPEG texture quality (default: 88)")
    p_rt.add_argument("--no-jpeg", action="store_true", help="Export PNG textures instead of JPEG-packed glTF")
    p_rt.add_argument("--preview", action="store_true", help="Render 4-angle + 2x face-zoom PNG previews of each baked .glb")
    p_rt.add_argument("--qa", action="store_true", default=True, help="Run OpenCV visual QA against high-poly source (enabled by default)")
    p_rt.add_argument("--no-qa", action="store_true", help="Skip automatic OpenCV visual QA")
    p_rt.set_defaults(func=cmd_retopo)

    p_qa = sub.add_parser("qa", help="OpenCV visual QA ruler: 4-angle Silhouette IoU, Diff Heatmap, Auto-Crop Defect Zoom, and Holdout checks")
    p_qa.add_argument("reference", help="Reference high-poly .glb OR 2D reference image (.png/.jpg/.webp)")
    p_qa.add_argument("candidate", help="Candidate .glb model to verify")
    p_qa.add_argument("-o", "--out", help="Output combined diagnostic PNG path (default: <candidate>_qa.png)")
    p_qa.add_argument("--res", type=int, default=384, help="Per-tile render resolution in px (default: 384)")
    p_qa.add_argument("--diff-thresh", type=int, default=38, help="RGB diff threshold (0-255) for flagging defect pixels (default: 38)")
    p_qa.add_argument("--min-iou", type=float, default=0.94, help="Minimum Silhouette IoU for PASS (default: 0.94)")
    p_qa.add_argument("--max-defect", type=float, default=3.5, help="Maximum defect area %% for PASS (default: 3.5)")
    p_qa.add_argument("--holdout", action="store_true", help="Also evaluate 2 holdout camera angles under alternate lighting (prevents overfitting)")
    p_qa.add_argument("--normalize", action="store_true", help="Frame each model independently to its own bbox (useful when comparing scaled/grounded rigged GLBs vs raw sculpts)")
    p_qa.add_argument("--angle", choices=["front", "front34", "side", "back"], default="front34", help="Camera angle when reference is a 2D image (default: front34)")
    p_qa.add_argument("--strict", action="store_true", help="Exit non-zero if verdict is FAIL")
    p_qa.set_defaults(func=cmd_qa)

    p_ms = sub.add_parser("mesh-status", help="Inspect active/recent GCP Cloud Run 3D GPU executions and latest progress logs")
    p_ms.add_argument("--engine", choices=list(MESH_ENGINES), default=DEFAULT_MESH_ENGINE, help=f"3D engine to inspect (default: {DEFAULT_MESH_ENGINE})")
    p_ms.add_argument("--project", help="GCP project ID (or BANANA_GCP_PROJECT)")
    p_ms.add_argument("--region", help=f"GCP Cloud Run region (default: {DEFAULT_GCP_REGION})")
    p_ms.add_argument("--job", help="Override Cloud Run Job name")
    p_ms.add_argument("--limit", type=int, default=5, help="Max recent executions to show (default: 5)")
    p_ms.add_argument("--logs", type=int, default=20, help="Latest log lines to show for the most recent execution (default: 20)")
    p_ms.set_defaults(func=cmd_mesh_status)

    p_mon = sub.add_parser("monitor", help="Launch a live auto-refreshing local web dashboard for 3D GPU jobs, Cloud Builds, and 2D batches")
    p_mon.add_argument("--port", type=int, default=5174, help="Local HTTP port (default: 5174)")
    p_mon.add_argument("--project", help="GCP project ID (or BANANA_GCP_PROJECT)")
    p_mon.add_argument("--region", help=f"GCP region (default: {DEFAULT_GCP_REGION})")
    p_mon.add_argument("--root", default=".", help="Directory to scan for local .banana-batch-job.json files (default: .)")
    p_mon.set_defaults(func=cmd_monitor)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
