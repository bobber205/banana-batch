#!/usr/bin/env python3
"""Ephemeral Cloud Run L4 GPU job runner for Microsoft TRELLIS (banana-batch PNGs -> .glb).

Supports both single-view and multi-view inputs mounted from GCS under /mnt/gcs:
  INPUT_REL        single relative path under /mnt/gcs (e.g. in/charles.png)
  INPUT_RELS       comma-separated relative paths for multi-view (e.g. in/front.png,in/back.png,in/side.png)
  MULTIIMAGE_ALGO  "stochastic" (default) or "multidiffusion"
  OUTPUT_REL       relative output .glb path under /mnt/gcs (e.g. out/charles.glb)
  SIMPLIFY         mesh simplification ratio (default 0.95)
  TEX_SIZE         texture resolution (default 1024)
  SEED             RNG seed (default 42)
"""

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


def main() -> int:
    t0 = time.monotonic()

    raw_multi = os.environ.get("INPUT_RELS", "").strip()
    raw_single = os.environ.get("INPUT_REL", "").strip()
    input_rels = [p.strip().lstrip("/") for p in (raw_multi or raw_single).split(",") if p.strip()]
    output_rel = os.environ.get("OUTPUT_REL", "").strip().lstrip("/")
    if not input_rels or not output_rel:
        print("ERROR: INPUT_REL (or INPUT_RELS) and OUTPUT_REL env vars are required.", file=sys.stderr)
        return 2

    simplify = float(os.environ.get("SIMPLIFY", "0.95"))
    tex_size = int(os.environ.get("TEX_SIZE", "1024"))
    seed = int(os.environ.get("SEED", "42"))
    mv_algo = os.environ.get("MULTIIMAGE_ALGO", "stochastic").strip() or "stochastic"

    in_paths = [GCS_ROOT / rel for rel in input_rels]
    for p in in_paths:
        if not p.exists():
            print(f"ERROR: Input image not found at {p}", file=sys.stderr)
            return 2

    out_path = GCS_ROOT / output_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _stage_caches()

    import torch
    from PIL import Image
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    mode_label = f"multi-view ({len(in_paths)} views, {mv_algo})" if len(in_paths) > 1 else "single-view"
    print(f"[TRELLIS-GCP] Device: {gpu_name} | Mode: {mode_label} | simplify={simplify} tex={tex_size} seed={seed}")

    t_load0 = time.monotonic()
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    print(f"[TRELLIS-GCP] Pipeline loaded in {time.monotonic() - t_load0:.1f}s")

    images = [Image.open(p) for p in in_paths]
    t_gen0 = time.monotonic()
    if len(images) == 1:
        outputs = pipeline.run(
            images[0],
            seed=seed,
            sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
            slat_sampler_params={"steps": 12, "cfg_strength": 3.0},
        )
    else:
        outputs = pipeline.run_multi_image(
            images,
            seed=seed,
            sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
            slat_sampler_params={"steps": 12, "cfg_strength": 3.0},
            mode=mv_algo,
        )
    print(f"[TRELLIS-GCP] Inference finished in {time.monotonic() - t_gen0:.1f}s")

    t_exp0 = time.monotonic()
    glb = postprocessing_utils.to_glb(
        outputs["gaussian"][0],
        outputs["mesh"][0],
        simplify=simplify,
        texture_size=tex_size,
    )
    tmp_glb = Path("/tmp/output.glb")
    glb.export(str(tmp_glb))
    out_path.write_bytes(tmp_glb.read_bytes())
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[TRELLIS-GCP] Exported {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t_exp0:.1f}s")

    _persist_caches()

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[TRELLIS-GCP] DONE in {total_s:.1f}s | Est. Cloud Run L4 cost: ${est_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
