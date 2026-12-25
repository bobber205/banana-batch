#!/usr/bin/env python3
"""Ephemeral Cloud Run GPU job runner for Tencent Hunyuan3D-2.1 (Shape + Delighted PBR Paint -> .glb).

Runs on NVIDIA RTX PRO 6000 (Blackwell 48GB/96GB).
Supports single-model env vars OR multi-model BATCH_JSON_REL (runs all shapes, then all paints!).

Two-phase local staging avoids GCSFuse random-seek mmap slowdowns (10x faster!) while keeping
peak /tmp RAM usage <= 11.5 GB inside a 40 GiB Cloud Run container:
  Phase A: Parallel-copy Shape weights (8.0 GB) -> generate all shape GLBs -> free GPU & /tmp
  Phase B: Parallel-copy Paint + DINOv2 safetensors (11.4 GB) -> paint & export all PBR GLBs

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

import gc
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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
COPY_BUF_BYTES = 16 * 1024 * 1024  # 16 MB sequential chunks for peak GCSFuse throughput


def _fast_copy_file(pair: tuple[Path, Path]) -> int:
    src, dst = pair
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with src.open("rb") as fin, dst.open("wb") as fout:
        while True:
            buf = fin.read(COPY_BUF_BYTES)
            if not buf:
                break
            fout.write(buf)
            total += len(buf)
    return total


def _parallel_stage_tree(
    src_root: Path,
    dst_root: Path,
    include_prefixes: tuple[str, ...] | None = None,
    skip_names: tuple[str, ...] = (),
    label: str = "weights",
) -> float:
    """Copy selected files from GCSFuse to local /tmp in parallel with 16 MB sequential reads."""
    t0 = time.monotonic()
    jobs: list[tuple[Path, Path]] = []
    for path in src_root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(src_root).as_posix()
        if path.name in skip_names:
            continue
        if include_prefixes is not None and not any(
            rel == pref or rel.startswith(pref + "/") for pref in include_prefixes
        ):
            continue
        dst = dst_root / rel
        if not dst.exists():
            jobs.append((path, dst))

    total_bytes = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for n in pool.map(_fast_copy_file, jobs):
                total_bytes += n
    dt = time.monotonic() - t0
    gb = total_bytes / (1024**3)
    rate = (total_bytes / (1024**2)) / max(0.01, dt)
    print(f"[HY3D-2.1] Staged {label}: {len(jobs)} files ({gb:.2f} GB) in {dt:.1f}s ({rate:.0f} MB/s)", flush=True)
    return dt


def _find_gcs_snapshot(repo_dir_name: str) -> Path:
    snaps_dir = GCS_ROOT / "cache" / "hf" / "hub" / repo_dir_name / "snapshots"
    if not snaps_dir.exists():
        raise FileNotFoundError(f"Cached snapshot not found at {snaps_dir}")
    snaps = sorted([p for p in snaps_dir.iterdir() if p.is_dir()])
    if not snaps:
        raise FileNotFoundError(f"No snapshot folders inside {snaps_dir}")
    return snaps[-1]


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
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    for spec in specs:
        p = GCS_ROOT / spec["input"]
        if not p.exists():
            print(f"ERROR: Input image not found at {p} (model: {spec['name']})", file=sys.stderr, flush=True)
            return 2
        (GCS_ROOT / spec["output"]).parent.mkdir(parents=True, exist_ok=True)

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
    print(f"[HY3D-2.1] Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | Queued models: {len(specs)}", flush=True)

    gcs_hy_snap = _find_gcs_snapshot("models--tencent--Hunyuan3D-2.1")
    gcs_dino_snap = _find_gcs_snapshot("models--facebook--dinov2-giant")
    hy_cache_dir = Path.home() / ".cache" / "hy3dgen" / "tencent" / "Hunyuan3D-2.1"
    if hy_cache_dir.is_symlink() or hy_cache_dir.exists():
        if hy_cache_dir.is_symlink():
            hy_cache_dir.unlink()
        else:
            shutil.rmtree(hy_cache_dir)
    hy_cache_dir.mkdir(parents=True, exist_ok=True)

    work_root = Path(tempfile.mkdtemp(prefix="hy3d_work_"))
    prepared: list[dict] = []

    try:
        # =========================================================================
        # PHASE A: Stage ONLY Shape weights (8.0 GB) -> generate all shape meshes
        # =========================================================================
        _parallel_stage_tree(
            gcs_hy_snap,
            hy_cache_dir,
            include_prefixes=("hunyuan3d-dit-v2-1", "hunyuan3d-vae-v2-1"),
            label="Hunyuan3D-2.1 Shape (DiT + VAE)",
        )

        t_sload = time.monotonic()
        shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
        print(f"[HY3D-2.1] Shape pipeline loaded in {time.monotonic() - t_sload:.1f}s", flush=True)

        rembg_tool = None
        for idx, spec in enumerate(specs, start=1):
            item_dir = work_root / f"item_{idx}"
            item_dir.mkdir(parents=True, exist_ok=True)
            in_path = GCS_ROOT / spec["input"]
            img = Image.open(in_path)
            has_alpha = img.mode == "RGBA" and not np.all(np.array(img)[:, :, 3] == 255)
            if not has_alpha:
                if rembg_tool is None:
                    rembg_tool = BackgroundRemover()
                img = rembg_tool(img.convert("RGB"))
            clean_in = item_dir / "input.png"
            img.save(clean_in)

            print(
                f"[HY3D-2.1] [Phase A {idx}/{len(specs)}] Shape: {spec['name']} | "
                f"steps={spec['steps']} seed={spec['seed']}",
                flush=True,
            )
            t_s0 = time.monotonic()
            gen = torch.Generator(device="cuda").manual_seed(spec["seed"])
            mesh = shape_pipeline(
                image=img,
                num_inference_steps=spec["steps"],
                generator=gen,
            )[0]
            shape_glb = item_dir / "shape.glb"
            mesh.export(str(shape_glb))
            print(f"[HY3D-2.1]   Shape finished in {time.monotonic() - t_s0:.1f}s", flush=True)
            prepared.append({"spec": spec, "item_dir": item_dir, "clean_in": clean_in, "shape_glb": shape_glb})

        # Free Shape pipeline & its 8.0 GB /tmp weights before staging Paint weights!
        del shape_pipeline, rembg_tool
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(hy_cache_dir, ignore_errors=True)
        print("[HY3D-2.1] Freed Shape pipeline & 8.0 GB /tmp weights", flush=True)

        # =========================================================================
        # PHASE B: Stage ONLY Paint (6.9 GB) + DINOv2 safetensors (4.5 GB) -> Paint!
        # =========================================================================
        local_hy_repo = LOCAL_HF / "hub" / "models--tencent--Hunyuan3D-2.1"
        local_hy_snap = local_hy_repo / "snapshots" / gcs_hy_snap.name
        (local_hy_repo / "refs").mkdir(parents=True, exist_ok=True)
        (local_hy_repo / "refs" / "main").write_text(gcs_hy_snap.name, encoding="utf-8")
        _parallel_stage_tree(
            gcs_hy_snap,
            local_hy_snap,
            include_prefixes=("hunyuan3d-paintpbr-v2-1",),
            label="Hunyuan3D-2.1 Paint PBR",
        )

        local_dino_repo = LOCAL_HF / "hub" / "models--facebook--dinov2-giant"
        local_dino_snap = local_dino_repo / "snapshots" / gcs_dino_snap.name
        (local_dino_repo / "refs").mkdir(parents=True, exist_ok=True)
        (local_dino_repo / "refs" / "main").write_text(gcs_dino_snap.name, encoding="utf-8")
        _parallel_stage_tree(
            gcs_dino_snap,
            local_dino_snap,
            skip_names=("pytorch_model.bin",),  # Duplicate of model.safetensors (saves 4.54 GB!)
            label="DINOv2-giant (safetensors only)",
        )

        os.environ["HF_HUB_OFFLINE"] = "1"
        t_pload = time.monotonic()
        first = specs[0]
        conf = Hunyuan3DPaintConfig(first["max_num_view"], first["paint_res"])
        conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
        conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
        conf.dino_ckpt_path = str(local_dino_snap)
        conf.texture_size = first["tex_size"]
        paint_pipeline = Hunyuan3DPaintPipeline(conf)
        print(f"[HY3D-2.1] PBR Paint pipeline loaded in {time.monotonic() - t_pload:.1f}s", flush=True)

        for idx, item in enumerate(prepared, start=1):
            spec = item["spec"]
            out_path = GCS_ROOT / spec["output"]
            print(
                f"[HY3D-2.1] [Phase B {idx}/{len(prepared)}] PBR Paint: {spec['name']} | "
                f"views={spec['max_num_view']} res={spec['paint_res']} tex={spec['tex_size']}",
                flush=True,
            )
            t_p0 = time.monotonic()
            textured_obj = item["item_dir"] / "textured.obj"
            paint_pipeline(
                mesh_path=str(item["shape_glb"]),
                image_path=str(item["clean_in"]),
                output_mesh_path=str(textured_obj),
                save_glb=True,
            )
            textured_glb = textured_obj.with_suffix(".glb")
            if not textured_glb.exists():
                candidates = list(item["item_dir"].glob("*.glb"))
                textured_glb = next((c for c in candidates if c.name != "shape.glb"), item["shape_glb"])
            out_path.write_bytes(textured_glb.read_bytes())
            size_mb = out_path.stat().st_size / (1024 * 1024)
            print(
                f"[HY3D-2.1]   PBR Paint + GLB export finished in {time.monotonic() - t_p0:.1f}s ({size_mb:.2f} MB)",
                flush=True,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[HY3D-2.1] DONE {len(specs)} model(s) in {total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
