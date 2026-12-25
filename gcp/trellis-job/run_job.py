#!/usr/bin/env python3
"""Ephemeral Cloud Run L4 GPU job runner for Microsoft TRELLIS (banana-batch PNGs -> .glb).

Supports single-view, multi-view, and multi-model batch runs mounted from GCS under /mnt/gcs:
  BATCH_JSON_REL   relative path to JSON array of jobs (loads TRELLIS once, processes all models back-to-back!)
  INPUT_REL        single relative path under /mnt/gcs (e.g. in/charles.png)
  INPUT_RELS       comma-separated relative paths for multi-view (e.g. in/front.png,in/back.png,in/side.png)
  MULTIIMAGE_ALGO  "stochastic" (default) or "multidiffusion"
  OUTPUT_REL       relative output .glb path under /mnt/gcs (e.g. out/charles.glb)
  SIMPLIFY         mesh simplification ratio (default 0.95)
  TEX_SIZE         texture resolution (default 1024)
  SEED             RNG seed (default 42)
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
if "/app/TRELLIS" not in sys.path:
    sys.path.insert(0, "/app/TRELLIS")

GCS_ROOT = Path(os.environ.get("GCS_MOUNT", "/mnt/gcs"))
LOCAL_HF = Path("/tmp/hf")
LOCAL_TORCH = Path("/tmp/torch")
LOCAL_EXT = Path("/tmp/torch_ext")
LOCAL_U2NET = Path("/tmp/u2net")

os.environ["HF_HOME"] = str(LOCAL_HF)
os.environ["TORCH_HOME"] = str(LOCAL_TORCH)
os.environ["TORCH_EXTENSIONS_DIR"] = str(LOCAL_EXT)
os.environ["U2NET_HOME"] = str(LOCAL_U2NET)

# Cloud Run L4 non-zonal (~$0.0001867 GPU + 4 vCPU ~$0.000072 + 16Gi ~$0.000032 ≈ $0.00029/s)
EST_COST_PER_SEC = 0.00029


def _stage_caches() -> None:
    """Stage HF weights & optional torch_ext JIT cache sequentially from GCS to fast local /tmp."""
    for d in (LOCAL_HF, LOCAL_TORCH, LOCAL_EXT, LOCAL_U2NET):
        d.mkdir(parents=True, exist_ok=True)

    gcs_model = GCS_ROOT / "cache" / "hf" / "hub" / "models--microsoft--TRELLIS-image-large"
    local_model = LOCAL_HF / "hub" / "models--microsoft--TRELLIS-image-large"
    if gcs_model.exists() and not (local_model / "snapshots").exists():
        t_stage = time.monotonic()
        local_model.mkdir(parents=True, exist_ok=True)
        for sub in ("refs", "snapshots"):
            src = gcs_model / sub
            if src.exists():
                shutil.copytree(src, local_model / sub, dirs_exist_ok=True)
        print(f"[TRELLIS-GCP] Staged HF weights to local /tmp in {time.monotonic() - t_stage:.1f}s")

    ext_tar = GCS_ROOT / "cache" / "torch_ext_sm89.tar.gz"
    if ext_tar.exists():
        t_ext = time.monotonic()
        with tarfile.open(ext_tar, "r:gz") as tf:
            tf.extractall(LOCAL_EXT)
        print(f"[TRELLIS-GCP] Restored cached CUDA JIT extensions in {time.monotonic() - t_ext:.1f}s")

    torch_tar = GCS_ROOT / "cache" / "dinov2_torch.tar.gz"
    if torch_tar.exists():
        t_dino = time.monotonic()
        with tarfile.open(torch_tar, "r:gz") as tf:
            tf.extractall(LOCAL_TORCH)
        print(f"[TRELLIS-GCP] Restored cached DINOv2 weights in {time.monotonic() - t_dino:.1f}s")


def _persist_caches() -> None:
    """Save compiled JIT extensions & DINOv2 back to GCS once so future jobs run 2-3x faster."""
    cache_dir = GCS_ROOT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ext_tar = cache_dir / "torch_ext_sm89.tar.gz"
    if not ext_tar.exists() and any(LOCAL_EXT.rglob("*.so")):
        tmp_tar = Path("/tmp/torch_ext_sm89.tar.gz")
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for item in LOCAL_EXT.iterdir():
                tf.add(item, arcname=item.name)
        ext_tar.write_bytes(tmp_tar.read_bytes())
        print("[TRELLIS-GCP] Cached compiled CUDA JIT extensions to GCS for faster future runs")

    torch_tar = cache_dir / "dinov2_torch.tar.gz"
    if not torch_tar.exists() and (LOCAL_TORCH / "hub").exists():
        tmp_tar = Path("/tmp/dinov2_torch.tar.gz")
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for item in LOCAL_TORCH.iterdir():
                tf.add(item, arcname=item.name)
        torch_tar.write_bytes(tmp_tar.read_bytes())
        print("[TRELLIS-GCP] Cached DINOv2 torch hub to GCS for faster future runs")


def _collect_specs() -> list[dict]:
    """Collect either a multi-model BATCH_JSON_REL list or a single env-var model spec."""
    batch_rel = os.environ.get("BATCH_JSON_REL", "").strip().lstrip("/")
    if batch_rel:
        batch_path = GCS_ROOT / batch_rel
        if not batch_path.exists():
            raise FileNotFoundError(f"Batch JSON not found at {batch_path}")
        raw_items = json.loads(batch_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("BATCH_JSON_REL must contain a non-empty JSON list.")
        specs: list[dict] = []
        for idx, item in enumerate(raw_items):
            inputs = [str(p).strip().lstrip("/") for p in item.get("inputs", []) if str(p).strip()]
            output = str(item.get("output", "")).strip().lstrip("/")
            if not inputs or not output:
                raise ValueError(f"Batch item #{idx} missing 'inputs' or 'output'.")
            specs.append(
                {
                    "name": str(item.get("name") or Path(output).stem),
                    "inputs": inputs,
                    "output": output,
                    "simplify": float(item.get("simplify", 0.95)),
                    "tex_size": int(item.get("tex_size", 1024)),
                    "seed": int(item.get("seed", 42)),
                    "steps": int(item.get("steps", 12)),
                    "mv_algo": str(item.get("multiimage_algo", "stochastic")).strip() or "stochastic",
                }
            )
        return specs

    raw_multi = os.environ.get("INPUT_RELS", "").strip()
    raw_single = os.environ.get("INPUT_REL", "").strip()
    input_rels = [p.strip().lstrip("/") for p in (raw_multi or raw_single).split(",") if p.strip()]
    output_rel = os.environ.get("OUTPUT_REL", "").strip().lstrip("/")
    if not input_rels or not output_rel:
        raise ValueError("INPUT_REL (or INPUT_RELS) and OUTPUT_REL env vars (or BATCH_JSON_REL) are required.")

    return [
        {
            "name": Path(output_rel).stem,
            "inputs": input_rels,
            "output": output_rel,
            "simplify": float(os.environ.get("SIMPLIFY", "0.95")),
            "tex_size": int(os.environ.get("TEX_SIZE", "1024")),
            "seed": int(os.environ.get("SEED", "42")),
            "steps": int(os.environ.get("STEPS", "12")),
            "mv_algo": os.environ.get("MULTIIMAGE_ALGO", "stochastic").strip() or "stochastic",
        }
    ]


def main() -> int:
    t0 = time.monotonic()

    try:
        specs = _collect_specs()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Validate all inputs upfront before paying pipeline load time
    for spec in specs:
        for rel in spec["inputs"]:
            p = GCS_ROOT / rel
            if not p.exists():
                print(f"ERROR: Input image not found at {p} (model: {spec['name']})", file=sys.stderr)
                return 2
        (GCS_ROOT / spec["output"]).parent.mkdir(parents=True, exist_ok=True)

    _stage_caches()

    import torch
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[TRELLIS-GCP] Device: {gpu_name} | Queued models: {len(specs)}")

    t_load0 = time.monotonic()
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    print(f"[TRELLIS-GCP] Pipeline loaded once in {time.monotonic() - t_load0:.1f}s")

    for idx, spec in enumerate(specs, start=1):
        in_paths = [GCS_ROOT / rel for rel in spec["inputs"]]
        out_path = GCS_ROOT / spec["output"]
        mode_label = (
            f"multi-view ({len(in_paths)} views, {spec['mv_algo']})"
            if len(in_paths) > 1
            else "single-view"
        )
        print(
            f"[TRELLIS-GCP] [{idx}/{len(specs)}] {spec['name']} | {mode_label} | "
            f"simplify={spec['simplify']} tex={spec['tex_size']} steps={spec['steps']} seed={spec['seed']}"
        )

        images = [Image.open(p) for p in in_paths]
        t_gen0 = time.monotonic()
        if len(images) == 1:
            outputs = pipeline.run(
                images[0],
                seed=spec["seed"],
                sparse_structure_sampler_params={"steps": spec["steps"], "cfg_strength": 7.5},
                slat_sampler_params={"steps": spec["steps"], "cfg_strength": 3.0},
            )
        else:
            outputs = pipeline.run_multi_image(
                images,
                seed=spec["seed"],
                sparse_structure_sampler_params={"steps": spec["steps"], "cfg_strength": 7.5},
                slat_sampler_params={"steps": spec["steps"], "cfg_strength": 3.0},
                mode=spec["mv_algo"],
            )
        print(f"[TRELLIS-GCP]   Inference finished in {time.monotonic() - t_gen0:.1f}s")

        t_exp0 = time.monotonic()
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=spec["simplify"],
            texture_size=spec["tex_size"],
        )
        tmp_glb = Path(f"/tmp/output_{idx}.glb")
        glb.export(str(tmp_glb))
        out_path.write_bytes(tmp_glb.read_bytes())
        tmp_glb.unlink(missing_ok=True)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[TRELLIS-GCP]   Exported {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t_exp0:.1f}s")

        del outputs, glb, images
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _persist_caches()

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[TRELLIS-GCP] DONE {len(specs)} model(s) in {total_s:.1f}s | Est. Cloud Run L4 cost: ${est_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
