#!/usr/bin/env python3
"""Ephemeral Cloud Run GPU job runner for Microsoft TRELLIS.2-4B (O-Voxel PBR .glb).

Runs on NVIDIA RTX PRO 6000 (Blackwell 48GB/96GB).
Supports single-model env vars OR multi-model BATCH_JSON_REL (loads 4B pipeline once!).

Stages ONLY required checkpoints (~16.6 GB) in parallel with 16 MB sequential reads to /tmp
to avoid GCSFuse random-seek mmap slowdowns, then deletes /tmp/hf once moved onto GPU VRAM.

Env vars:
  BATCH_JSON_REL   relative path under /mnt/gcs to JSON list of model specs
  INPUT_REL        single relative image path under /mnt/gcs (e.g. in/edward.png)
  OUTPUT_REL       relative output .glb path under /mnt/gcs (e.g. out/edward.glb)
  PIPELINE_TYPE    "512", "1024_cascade" (default), or "1536_cascade"
  DECIMATION       target triangle count for o_voxel.postprocess.to_glb (default 100000)
  TEX_SIZE         PBR texture resolution (default 2048; supports up to 4096)
  SEED             RNG seed (default 42)
  STEPS            diffusion steps override (default 12)
"""

import gc
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
# NOTE: Cloud Run fractional 0.5x RTX PRO 6000 uses NVIDIA MIG (2g.48gb), which
# does NOT support CUDA VMM (expandable_segments:True -> CUDA driver error: operation not supported).
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")

if "/app/TRELLIS.2" not in sys.path:
    sys.path.insert(0, "/app/TRELLIS.2")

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


def _stage_hf_repo(
    repo_dir_name: str,
    include_substrings: tuple[str, ...] | None = None,
    skip_substrings: tuple[str, ...] = (),
) -> bool:
    """Parallel-copy required files of a cached HF repo from GCSFuse into local /tmp."""
    gcs_model = GCS_ROOT / "cache" / "hf" / "hub" / repo_dir_name
    local_model = LOCAL_HF / "hub" / repo_dir_name
    if not gcs_model.exists():
        return False
    t0 = time.monotonic()
    jobs: list[tuple[Path, Path]] = []
    for sub in ("refs", "snapshots"):
        src_sub = gcs_model / sub
        if not src_sub.exists():
            continue
        for path in src_sub.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(gcs_model).as_posix()
            if sub == "snapshots":
                if any(s in rel for s in skip_substrings):
                    continue
                if include_substrings is not None and not any(s in rel for s in include_substrings):
                    continue
            dst = local_model / rel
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
    print(f"[TRELLIS.2] Staged {repo_dir_name}: {len(jobs)} files ({gb:.2f} GB) in {dt:.1f}s ({rate:.0f} MB/s)", flush=True)
    return True


def _stage_caches() -> None:
    LOCAL_HF.mkdir(parents=True, exist_ok=True)
    staged_all = True
    plan = [
        # Skip unused shape_enc / tex_enc (saves 1.42 GB)
        ("models--microsoft--TRELLIS.2-4B", None, ("shape_enc_", "tex_enc_")),
        # Only need ss_dec_conv3d_16l8_fp16 from TRELLIS-image-large (saves ~4.5 GB!)
        ("models--microsoft--TRELLIS-image-large", ("ss_dec_conv3d_16l8_fp16",), ()),
        ("models--facebook--dinov3-vitl16-pretrain-lvd1689m", None, ()),
        ("models--ZhengPeng7--BiRefNet", None, ()),
    ]
    for repo, inc, skip in plan:
        ok = _stage_hf_repo(repo, include_substrings=inc, skip_substrings=skip)
        if not ok:
            print(f"[TRELLIS.2] Note: {repo} not found in GCS cache (will fetch online if needed)", flush=True)
            staged_all = False

    if staged_all:
        os.environ["HF_HUB_OFFLINE"] = "1"
        print("[TRELLIS.2] All 4 model repos staged locally -> HF_HUB_OFFLINE=1", flush=True)


def _patch_pipeline_json_for_ungated_birefnet() -> str:
    """Use staged microsoft/TRELLIS.2-4B snapshot with ungated ZhengPeng7/BiRefNet rembg."""
    local_repo = LOCAL_HF / "hub" / "models--microsoft--TRELLIS.2-4B" / "snapshots"
    if not local_repo.exists():
        return "microsoft/TRELLIS.2-4B"
    snaps = sorted([p for p in local_repo.iterdir() if p.is_dir()])
    if not snaps:
        return "microsoft/TRELLIS.2-4B"
    snap = snaps[-1]
    cfg_path = snap / "pipeline.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rembg_args = cfg.get("args", {}).get("rembg_model", {}).get("args", {})
        if rembg_args.get("model_name") == "briaai/RMBG-2.0":
            rembg_args["model_name"] = "ZhengPeng7/BiRefNet"
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            print("[TRELLIS.2] Switched rembg_model to ungated ZhengPeng7/BiRefNet", flush=True)
    return str(snap)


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
                    "pipeline_type": str(item.get("pipeline_type", "1024_cascade")),
                    "decimation": int(item.get("decimation", 100000)),
                    "tex_size": int(item.get("tex_size", 2048)),
                    "seed": int(item.get("seed", 42)),
                    "steps": int(item.get("steps", 12)),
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
            "pipeline_type": os.environ.get("PIPELINE_TYPE", "1024_cascade").strip() or "1024_cascade",
            "decimation": int(os.environ.get("DECIMATION", "100000")),
            "tex_size": int(os.environ.get("TEX_SIZE", "2048")),
            "seed": int(os.environ.get("SEED", "42")),
            "steps": int(os.environ.get("STEPS", "12")),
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

    _stage_caches()
    model_source = _patch_pipeline_json_for_ungated_birefnet()

    import torch
    from PIL import Image
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[TRELLIS.2] Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | Queued models: {len(specs)}", flush=True)

    t_load0 = time.monotonic()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_source)
    # On 48GB VRAM (0.5x RTX PRO 6000), 1024_cascade fits resident (low_vram=False),
    # while 1536_cascade's CuMesh decode needs low_vram=True so multi-model batches never OOM!
    needs_1536 = any(s["pipeline_type"] == "1536_cascade" for s in specs)
    pipeline.low_vram = vram_gb < 36.0 or (needs_1536 and vram_gb < 64.0)
    # Always call pipeline.cuda() — when low_vram=True, TRELLIS.2 keeps big models on CPU
    # and swaps them per-stage while ensuring image_cond_model / rembg_model match CUDA tensors.
    pipeline.cuda()
    print(
        f"[TRELLIS.2] Pipeline loaded in {time.monotonic() - t_load0:.1f}s "
        f"(low_vram={pipeline.low_vram})",
        flush=True,
    )

    # Free ~16.6 GB of /tmp RAM now that all weights are resident on GPU VRAM!
    shutil.rmtree(LOCAL_HF, ignore_errors=True)
    gc.collect()
    print("[TRELLIS.2] Freed /tmp/hf cache after GPU load", flush=True)

    for idx, spec in enumerate(specs, start=1):
        in_path = GCS_ROOT / spec["input"]
        out_path = GCS_ROOT / spec["output"]
        print(
            f"[TRELLIS.2] [{idx}/{len(specs)}] {spec['name']} | "
            f"pipeline={spec['pipeline_type']} decimation={spec['decimation']} "
            f"tex={spec['tex_size']} steps={spec['steps']} seed={spec['seed']}",
            flush=True,
        )

        image = Image.open(in_path)
        t_gen0 = time.monotonic()
        mesh = pipeline.run(
            image,
            seed=spec["seed"],
            pipeline_type=spec["pipeline_type"],
            sparse_structure_sampler_params={"steps": spec["steps"]},
            shape_slat_sampler_params={"steps": spec["steps"]},
            tex_slat_sampler_params={"steps": spec["steps"]},
        )[0]
        mesh.simplify(16777216)
        print(f"[TRELLIS.2]   Inference finished in {time.monotonic() - t_gen0:.1f}s", flush=True)

        t_exp0 = time.monotonic()
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=spec["decimation"],
            texture_size=spec["tex_size"],
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=False,
        )
        tmp_glb = Path(f"/tmp/output_v2_{idx}.glb")
        glb.export(str(tmp_glb), extension_webp=False)
        out_path.write_bytes(tmp_glb.read_bytes())
        tmp_glb.unlink(missing_ok=True)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[TRELLIS.2]   Exported {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t_exp0:.1f}s", flush=True)

        del mesh, glb, image
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[TRELLIS.2] DONE {len(specs)} model(s) in {total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
