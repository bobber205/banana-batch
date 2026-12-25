#!/usr/bin/env python3
"""Ephemeral Cloud Run GPU job runner for Tencent Hunyuan3D-2.1 (Shape + Delighted PBR Paint -> .glb).

Runs on NVIDIA RTX PRO 6000 (Blackwell 48GB/96GB).
Supports single-model env vars OR multi-model BATCH_JSON_REL (loads pipelines once!).

Env vars:
  BATCH_JSON_REL   relative path under /mnt/gcs to JSON list of model specs
  INPUT_REL        single relative image path under /mnt/gcs (e.g. in/edward.png)
  OUTPUT_REL       relative output .glb path under /mnt/gcs (e.g. out/edward.glb)
  MAX_NUM_VIEW     number of paint views (default 6; 6..9)
  PAINT_RES        paint view resolution (default 512; 512 or 768)
  TEX_SIZE         baked PBR texture size (default 2048; up to 4096)
  STEPS            shape diffusion steps (default 50)
  SEED             RNG seed (default 42)
"""

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# NOTE: Cloud Run fractional 0.5x RTX PRO 6000 uses NVIDIA MIG (2g.48gb), which
# does NOT support CUDA VMM (expandable_segments:True -> CUDA driver error: operation not supported).
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

REPO_ROOT = Path("/app/Hunyuan3D-2.1")
os.chdir(REPO_ROOT)
for p in (str(REPO_ROOT), str(REPO_ROOT / "hy3dshape"), str(REPO_ROOT / "hy3dpaint")):
    if p not in sys.path:
        sys.path.insert(0, p)

GCS_ROOT = Path(os.environ.get("GCS_MOUNT", "/mnt/gcs"))
LOCAL_HF = Path("/tmp/hf")
os.environ["HF_HOME"] = str(LOCAL_HF)

# Approx active cost/sec for 0.5x RTX PRO 6000 (48GB, 10 vCPU, 40 GiB RAM) non-zonal
EST_COST_PER_SEC = float(os.environ.get("EST_COST_PER_SEC", "0.00045"))


def _stage_hf_repo(repo_dir_name: str) -> bool:
    gcs_model = GCS_ROOT / "cache" / "hf" / "hub" / repo_dir_name
    local_model = LOCAL_HF / "hub" / repo_dir_name
    if not gcs_model.exists():
        return False
    if (local_model / "snapshots").exists():
        return True
    t0 = time.monotonic()
    local_model.mkdir(parents=True, exist_ok=True)
    # Symlink refs & snapshots straight to GCSFuse: 0.01s startup & 0 GB /tmp RAM!
    for sub in ("refs", "snapshots"):
        src = gcs_model / sub
        dst = local_model / sub
        if src.exists() and not dst.exists():
            os.symlink(src, dst)
    print(f"[HY3D-2.1] Linked {repo_dir_name} from GCSFuse in {time.monotonic() - t0:.2f}s")
    return True


def _stage_caches() -> None:
    LOCAL_HF.mkdir(parents=True, exist_ok=True)
    staged_all = True
    for repo in (
        "models--tencent--Hunyuan3D-2.1",
        "models--facebook--dinov2-giant",
    ):
        ok = _stage_hf_repo(repo)
        if not ok:
            print(f"[HY3D-2.1] Note: {repo} not found in GCS cache (will fetch online)")
            staged_all = False
    if staged_all and os.environ.get("FORCE_OFFLINE", "0") == "1":
        os.environ["HF_HUB_OFFLINE"] = "1"
        print("[HY3D-2.1] All model repos staged locally -> HF_HUB_OFFLINE=1")
    elif staged_all:
        print("[HY3D-2.1] All primary repos staged locally (keeping online fallback for small helper configs)")

    # Hunyuan3D-2.1's smart_load_model checks ~/.cache/hy3dgen/tencent/Hunyuan3D-2.1 directly!
    snaps_dir = LOCAL_HF / "hub" / "models--tencent--Hunyuan3D-2.1" / "snapshots"
    if snaps_dir.exists():
        snaps = sorted([p for p in snaps_dir.iterdir() if p.is_dir()])
        if snaps:
            hy_cache_parent = Path.home() / ".cache" / "hy3dgen" / "tencent"
            hy_cache_parent.mkdir(parents=True, exist_ok=True)
            hy_link = hy_cache_parent / "Hunyuan3D-2.1"
            if not hy_link.exists():
                os.symlink(snaps[-1].resolve(), hy_link)
                print(f"[HY3D-2.1] Linked {hy_link} -> GCSFuse snapshot (0s load!)")


def _collect_specs() -> list[dict]:
    batch_rel = os.environ.get("BATCH_JSON_REL", "").strip().lstrip("/")
    if batch_rel:
        batch_path = GCS_ROOT / batch_rel
        if not batch_path.exists():
            raise FileNotFoundError(f"Batch JSON not found at {batch_path}")
        raw_items = json.loads(batch_path.read_text(encoding="utf-8"))
        specs = []
        for idx, item in enumerate(raw_items):
            inputs = [str(p).strip().lstrip("/") for p in item.get("inputs", []) if str(p).strip()]
            output = str(item.get("output", "")).strip().lstrip("/")
            if not inputs or not output:
                raise ValueError(f"Batch item #{idx} missing 'inputs' or 'output'.")
            specs.append(
                {
                    "name": str(item.get("name") or Path(output).stem),
                    "input": inputs[0],
                    "output": output,
                    "max_num_view": int(item.get("max_num_view", 6)),
                    "paint_res": int(item.get("paint_res", 512)),
                    "tex_size": int(item.get("tex_size", 2048)),
                    "steps": int(item.get("steps", 50)),
                    "seed": int(item.get("seed", 42)),
                }
            )
        return specs

    raw_multi = os.environ.get("INPUT_RELS", "").strip()
    raw_single = os.environ.get("INPUT_REL", "").strip()
    inputs = [p.strip().lstrip("/") for p in (raw_multi or raw_single).split(",") if p.strip()]
    output_rel = os.environ.get("OUTPUT_REL", "").strip().lstrip("/")
    if not inputs or not output_rel:
        raise ValueError("INPUT_REL and OUTPUT_REL (or BATCH_JSON_REL) are required.")
    return [
        {
            "name": Path(output_rel).stem,
            "input": inputs[0],
            "output": output_rel,
            "max_num_view": int(os.environ.get("MAX_NUM_VIEW", "6")),
            "paint_res": int(os.environ.get("PAINT_RES", "512")),
            "tex_size": int(os.environ.get("TEX_SIZE", "2048")),
            "steps": int(os.environ.get("STEPS", "50")),
            "seed": int(os.environ.get("SEED", "42")),
        }
    ]


def main() -> int:
    t0 = time.monotonic()
    try:
        specs = _collect_specs()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for spec in specs:
        p = GCS_ROOT / spec["input"]
        if not p.exists():
            print(f"ERROR: Input image not found at {p} (model: {spec['name']})", file=sys.stderr)
            return 2
        (GCS_ROOT / spec["output"]).parent.mkdir(parents=True, exist_ok=True)

    _stage_caches()

    from torchvision_fix import apply_fix
    apply_fix()

    import numpy as np
    import torch
    from PIL import Image
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dshape.rembg import BackgroundRemover
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[HY3D-2.1] Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | Queued models: {len(specs)}")

    t_load0 = time.monotonic()
    shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
    first = specs[0]
    conf = Hunyuan3DPaintConfig(first["max_num_view"], first["paint_res"])
    conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
    conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
    conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
    conf.texture_size = first["tex_size"]
    paint_pipeline = Hunyuan3DPaintPipeline(conf)
    rembg_tool = None
    print(f"[HY3D-2.1] Shape + PBR Paint pipelines loaded in {time.monotonic() - t_load0:.1f}s")

    for idx, spec in enumerate(specs, start=1):
        in_path = GCS_ROOT / spec["input"]
        out_path = GCS_ROOT / spec["output"]
        print(
            f"[HY3D-2.1] [{idx}/{len(specs)}] {spec['name']} | "
            f"views={spec['max_num_view']} res={spec['paint_res']} tex={spec['tex_size']} "
            f"steps={spec['steps']} seed={spec['seed']}"
        )

        with tempfile.TemporaryDirectory(prefix=f"hy3d_{idx}_") as tmpdir:
            tmp_dir = Path(tmpdir)
            img = Image.open(in_path)
            has_alpha = img.mode == "RGBA" and not np.all(np.array(img)[:, :, 3] == 255)
            if not has_alpha:
                if rembg_tool is None:
                    rembg_tool = BackgroundRemover()
                img = rembg_tool(img.convert("RGB"))
            clean_in = tmp_dir / "input.png"
            img.save(clean_in)

            # Stage 1: Shape generation
            t_s0 = time.monotonic()
            gen = torch.Generator(device="cuda").manual_seed(spec["seed"])
            mesh = shape_pipeline(
                image=img,
                num_inference_steps=spec["steps"],
                generator=gen,
            )[0]
            shape_glb = tmp_dir / "shape.glb"
            mesh.export(str(shape_glb))
            print(f"[HY3D-2.1]   Shape finished in {time.monotonic() - t_s0:.1f}s")

            # Stage 2: Delighted PBR Paint -> GLB via bpy
            t_p0 = time.monotonic()
            textured_obj = tmp_dir / "textured.obj"
            paint_pipeline(
                mesh_path=str(shape_glb),
                image_path=str(clean_in),
                output_mesh_path=str(textured_obj),
                save_glb=True,
            )
            textured_glb = textured_obj.with_suffix(".glb")
            if not textured_glb.exists():
                candidates = list(tmp_dir.glob("*.glb"))
                textured_glb = next((c for c in candidates if c.name != "shape.glb"), shape_glb)
            out_path.write_bytes(textured_glb.read_bytes())
            size_mb = out_path.stat().st_size / (1024 * 1024)
            print(f"[HY3D-2.1]   PBR Paint + GLB export finished in {time.monotonic() - t_p0:.1f}s ({size_mb:.2f} MB)")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[HY3D-2.1] DONE {len(specs)} model(s) in {total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
