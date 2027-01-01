#!/usr/bin/env python3
"""Ephemeral Cloud Run GPU job runner for TencentARC/Pixal3D (SIGGRAPH 2026).

Runs on NVIDIA RTX PRO 6000 (Blackwell 48GB/96GB).
Key Cloud Run optimizations:
  1. Never sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (unsupported on MIG 2g.48gb).
  2. Monkey-patches safetensors.torch.load_file to copy 1 file at a time from GCSFuse
     to /tmp via 16 MB sequential reads (~1 GB/s) and immediately delete it after loading.
     Peak /tmp usage <= 5 GB (no 40 GiB OOM) and ~25s total checkpoint load (no mmap stall).
  3. Stages warm GCS caches for BiRefNet + DINOv3 into /tmp/hf and reuses them for all
     image_cond_models (zero redundant HF downloads).
  4. Line-buffered stdout so every stage streams live into Cloud Run logs.

Supports BOTH:
  - Single-view mode: INPUT_REL -> OUTPUT_REL (via Pixal3D inference.py)
  - Multi-view mode:  VIEWS_DIR_REL (dir with transforms.json + view*.png) -> OUTPUT_REL (via inference_mv.py)
"""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
# Cloud Run fractional 0.5x RTX PRO 6000 MIG (2g.48gb) does NOT support CUDA VMM expandable_segments
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")
os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")

GCS_ROOT = Path(os.environ.get("GCS_MOUNT", "/mnt/gcs"))
GCS_PIXAL_CACHE = GCS_ROOT / "cache" / "pixal3d"
LOCAL_HF = Path("/tmp/hf")
LOCAL_TORCH = Path("/tmp/torch")
LOCAL_PIXAL = Path("/tmp/pixal3d_model")

LOCAL_HF.mkdir(parents=True, exist_ok=True)
LOCAL_TORCH.mkdir(parents=True, exist_ok=True)
LOCAL_PIXAL.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(LOCAL_HF)
os.environ["TORCH_HOME"] = str(LOCAL_TORCH)

# Load authenticated HF token from private GCS bucket if present (avoids anonymous Cloud Run IP 429s)
_gcs_hf_token = GCS_ROOT / "cache" / "hf" / "token"
if not os.environ.get("HF_TOKEN") and _gcs_hf_token.exists():
    _tok = _gcs_hf_token.read_text(encoding="utf-8").strip()
    if _tok:
        os.environ["HF_TOKEN"] = _tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = _tok

EST_COST_PER_SEC = float(os.environ.get("EST_COST_PER_SEC", "0.00045"))
PIXAL_DIR = Path("/app/Pixal3D")
COPY_BUF = 16 * 1024 * 1024  # 16 MB sequential chunks for peak GCSFuse throughput

if str(PIXAL_DIR) not in sys.path:
    sys.path.insert(0, str(PIXAL_DIR))


def _copy_file(pair: tuple[Path, Path]) -> int:
    src, dst = pair
    dst.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with src.open("rb") as fin, dst.open("wb") as fout:
        while True:
            buf = fin.read(COPY_BUF)
            if not buf:
                break
            fout.write(buf)
            total += len(buf)
    return total


def _install_fast_gcs_safetensors_loader() -> None:
    """Copy one .safetensors file at a time from /mnt/gcs to /tmp via 16MB sequential reads,
    load it, then immediately unlink the /tmp copy. Avoids both GCSFuse mmap stalls AND /tmp OOM."""
    import safetensors.torch as st_torch

    orig_load_file = st_torch.load_file

    def fast_load_file(filename, device="cpu"):
        fn_str = str(filename)
        if fn_str.startswith(str(GCS_ROOT)):
            src = Path(fn_str)
            tmp = Path(f"/tmp/_st_{os.getpid()}_{src.name}")
            t0 = time.monotonic()
            nbytes = _copy_file((src, tmp))
            dt_cp = time.monotonic() - t0
            gb = nbytes / (1024**3)
            rate = (nbytes / (1024**2)) / max(0.01, dt_cp)
            print(
                f"[Pixal3D] Staged {src.name} ({gb:.2f} GB) in {dt_cp:.1f}s ({rate:.0f} MB/s)",
                flush=True,
            )
            try:
                return orig_load_file(str(tmp), device=device)
            finally:
                tmp.unlink(missing_ok=True)
        return orig_load_file(filename, device=device)

    st_torch.load_file = fast_load_file


def _stage_gcs_repo_to_local_hf(repo_dir_name: str) -> bool:
    """Copy an already-cached HF repo from /mnt/gcs/cache/hf/hub into /tmp/hf/hub."""
    src_root = GCS_ROOT / "cache" / "hf" / "hub" / repo_dir_name
    dst_root = LOCAL_HF / "hub" / repo_dir_name
    if not src_root.exists():
        return False
    jobs = []
    for sub in ("refs", "snapshots"):
        s = src_root / sub
        if not s.exists():
            continue
        for p in s.rglob("*"):
            if p.is_file():
                rel = p.relative_to(src_root)
                dst = dst_root / rel
                if not dst.exists():
                    jobs.append((p, dst))
    if jobs:
        t0 = time.monotonic()
        total = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            for n in pool.map(_copy_file, jobs):
                total += n
        print(
            f"[Pixal3D] Staged {repo_dir_name} ({total / 1024**3:.2f} GB) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )
    return True


def _patch_rembg_in_dir(model_dir: Path) -> None:
    """Switch gated briaai/RMBG-2.0 to ungated ZhengPeng7/BiRefNet in pipeline*.json."""
    for cfg_name in ("pipeline.json", "pipeline_mv.json"):
        cfg_path = model_dir / cfg_name
        if not cfg_path.exists():
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            rembg_args = cfg.get("args", {}).get("rembg_model", {}).get("args", {})
            if rembg_args.get("model_name") == "briaai/RMBG-2.0":
                rembg_args["model_name"] = "ZhengPeng7/BiRefNet"
                cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
                print(f"[Pixal3D] Patched {cfg_name} rembg_model -> ZhengPeng7/BiRefNet", flush=True)
        except Exception as exc:
            print(f"[Pixal3D] Warning patching {cfg_path}: {exc}", flush=True)


def _ensure_pixal3d_weights(mode: str) -> str:
    """Ensure Pixal3D weights are in GCS cache; read via fast 1-file-at-a-time sequential staging."""
    from huggingface_hub import snapshot_download

    if mode == "mv":
        cfg_file = "pipeline_mv.json"
        required_ckpt = "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv.safetensors"
        allow = [
            "pipeline_mv.json",
            "ckpts/*_mv.safetensors",
            "ckpts/*_mv.json",
            "ckpts/*_dec_*.safetensors",
            "ckpts/*_dec_*.json",
        ]
        ignore = []
    else:
        cfg_file = "pipeline.json"
        required_ckpt = "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors"
        allow = [
            "pipeline.json",
            "ckpts/*.safetensors",
            "ckpts/*.json",
        ]
        ignore = ["ckpts/*_mv.*"]

    if (GCS_PIXAL_CACHE / cfg_file).exists() and (GCS_PIXAL_CACHE / required_ckpt).exists():
        print(f"[Pixal3D] Using warm GCS cache at {GCS_PIXAL_CACHE} (fast 1-file sequential loader)", flush=True)
        _patch_rembg_in_dir(GCS_PIXAL_CACHE)
        return str(GCS_PIXAL_CACHE)

    t0 = time.monotonic()
    snapshot_download(
        repo_id="TencentARC/Pixal3D",
        local_dir=str(LOCAL_PIXAL),
        allow_patterns=allow,
        ignore_patterns=ignore,
        max_workers=4,
    )
    print(f"[Pixal3D] Downloaded weights to {LOCAL_PIXAL} in {time.monotonic() - t0:.1f}s", flush=True)

    sync_jobs = []
    for p in LOCAL_PIXAL.rglob("*"):
        if not p.is_file() or ".cache" in p.parts:
            continue
        rel = p.relative_to(LOCAL_PIXAL)
        dst = GCS_PIXAL_CACHE / rel
        if not dst.exists():
            sync_jobs.append((p, dst))
    if sync_jobs:
        t_sy = time.monotonic()
        total = 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            for n in pool.map(_copy_file, sync_jobs):
                total += n
        print(
            f"[Pixal3D] Synced {len(sync_jobs)} file(s) ({total / 1024**3:.2f} GB) to GCS cache in {time.monotonic() - t_sy:.1f}s",
            flush=True,
        )

    shutil.rmtree(LOCAL_PIXAL, ignore_errors=True)
    _patch_rembg_in_dir(GCS_PIXAL_CACHE)
    return str(GCS_PIXAL_CACHE)


def main() -> int:
    t0 = time.monotonic()
    batch_json_rel = os.environ.get("BATCH_JSON_REL", "").strip().lstrip("/")
    input_rel = os.environ.get("INPUT_REL", "").strip().lstrip("/")
    views_dir_rel = os.environ.get("VIEWS_DIR_REL", "").strip().lstrip("/")
    output_rel = os.environ.get("OUTPUT_REL", "").strip().lstrip("/")
    mode = os.environ.get("MODE", "").strip().lower()
    if not mode:
        mode = "mv" if views_dir_rel else "single"

    resolution = int(os.environ.get("RESOLUTION", "1536").strip() or "1536")
    seed = int(os.environ.get("SEED", "42").strip() or "42")
    num_views_str = os.environ.get("NUM_VIEWS", "").strip()
    num_views = int(num_views_str) if num_views_str else None
    low_vram_env = os.environ.get("LOW_VRAM", "auto").strip().lower()
    decimation = int(os.environ.get("DECIMATION", "300000").strip() or "300000")
    tex_size = int(os.environ.get("TEX_SIZE", "2048").strip() or "2048")

    batch_items: list[dict] = []
    if batch_json_rel:
        batch_path = GCS_ROOT / batch_json_rel
        if not batch_path.exists():
            print(f"ERROR: BATCH_JSON_REL not found at {batch_path}", file=sys.stderr, flush=True)
            return 2
        batch_items = json.loads(batch_path.read_text(encoding="utf-8"))
        mode = "single"
    elif not output_rel:
        print("ERROR: OUTPUT_REL or BATCH_JSON_REL is required.", file=sys.stderr, flush=True)
        return 2

    tmp_out = Path("/tmp/pixal3d_out.glb")
    if tmp_out.exists():
        tmp_out.unlink()

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_low_vram = (
        low_vram_env in ("1", "true", "yes")
        if low_vram_env != "auto"
        else (vram_gb < 36.0 or (resolution == 1536 and vram_gb < 64.0))
    )
    print(
        f"[Pixal3D] Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | mode={mode} "
        f"batch={len(batch_items) if batch_items else 1} resolution={resolution} "
        f"low_vram={use_low_vram} seed={seed} decimation={decimation} tex_size={tex_size}",
        flush=True,
    )

    _install_fast_gcs_safetensors_loader()
    _stage_gcs_repo_to_local_hf("models--ZhengPeng7--BiRefNet")
    has_fb_dinov3 = _stage_gcs_repo_to_local_hf("models--facebook--dinov3-vitl16-pretrain-lvd1689m")
    model_path = _ensure_pixal3d_weights(mode)

    t_run = time.monotonic()
    if mode == "mv":
        out_path = GCS_ROOT / output_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not views_dir_rel:
            print("ERROR: VIEWS_DIR_REL is required for mode=mv.", file=sys.stderr, flush=True)
            return 2
        views_dir = GCS_ROOT / views_dir_rel
        if not (views_dir / "transforms.json").exists():
            print(f"ERROR: transforms.json not found in {views_dir}", file=sys.stderr, flush=True)
            return 2

        os.chdir(str(PIXAL_DIR))
        import inference_mv
        # Neutralize inference_mv's unconditional expandable_segments:True (unsupported on MIG 2g.48gb)
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

        if has_fb_dinov3:
            for cfg in inference_mv.IMAGE_COND_CONFIGS.values():
                cfg["model_name"] = "facebook/dinov3-vitl16-pretrain-lvd1689m"
            print("[Pixal3D] Pointed MV IMAGE_COND_CONFIGS -> warm facebook/dinov3 cache", flush=True)

        # Respect DECIMATION / TEX_SIZE overrides on o_voxel.postprocess.to_glb
        import o_voxel
        _orig_to_glb = o_voxel.postprocess.to_glb

        def _patched_to_glb(*args, **kwargs):
            kwargs["decimation_target"] = decimation
            kwargs["texture_size"] = tex_size
            return _orig_to_glb(*args, **kwargs)

        o_voxel.postprocess.to_glb = _patched_to_glb

        inference_mv.run_inference(
            views_dir=str(views_dir),
            output_path=str(tmp_out),
            num_views=num_views,
            seed=seed,
            model_path=model_path,
            config_file="pipeline_mv.json",
            low_vram=use_low_vram,
            resolution=resolution,
        )
        if not tmp_out.exists():
            print(f"ERROR: Expected output GLB not found at {tmp_out}", file=sys.stderr, flush=True)
            return 1
        out_path.write_bytes(tmp_out.read_bytes())
        size_mb = out_path.stat().st_size / (1024 * 1024)
        total_s = time.monotonic() - t0
        est_cost = total_s * EST_COST_PER_SEC
        print(
            f"[Pixal3D] DONE -> {out_path} ({size_mb:.2f} MB) | "
            f"inference={time.monotonic() - t_run:.1f}s total={total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}",
            flush=True,
        )
        return 0

    # Single-view mode (supports 1 model OR batched BATCH_JSON_REL reusing the loaded pipeline!)
    import math
    os.chdir(str(PIXAL_DIR))
    import inference
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    if has_fb_dinov3 and hasattr(inference, "IMAGE_COND_CONFIGS"):
        for cfg in inference.IMAGE_COND_CONFIGS.values():
            cfg["model_name"] = "facebook/dinov3-vitl16-pretrain-lvd1689m"

    import o_voxel
    _orig_to_glb = o_voxel.postprocess.to_glb
    active_cfg = {"decimation": decimation, "tex_size": tex_size}

    def _patched_to_glb(*args, **kwargs):
        kwargs["decimation_target"] = active_cfg["decimation"]
        kwargs["texture_size"] = active_cfg["tex_size"]
        return _orig_to_glb(*args, **kwargs)

    o_voxel.postprocess.to_glb = _patched_to_glb

    # Cache init_pipeline so multi-model batches load the 22 GB checkpoints ONCE
    _cached_pipe = {}
    _orig_init_pipeline = inference.init_pipeline

    def _cached_init_pipeline(mp=inference.MODEL_PATH, device="cuda", low_vram=False):
        if "pipe" not in _cached_pipe:
            _cached_pipe["pipe"] = _orig_init_pipeline(mp, device=device, low_vram=low_vram)
        return _cached_pipe["pipe"]

    inference.init_pipeline = _cached_init_pipeline

    if not batch_items:
        if not input_rel:
            print("ERROR: INPUT_REL is required for mode=single.", file=sys.stderr, flush=True)
            return 2
        batch_items = [
            {
                "name": Path(output_rel).stem,
                "inputs": [input_rel],
                "output": output_rel,
                "resolution": resolution,
                "decimation": decimation,
                "tex_size": tex_size,
                "manual_fov_deg": float(os.environ.get("MANUAL_FOV_DEG", "40.0").strip() or "40.0"),
                "seed": seed,
            }
        ]

    for idx, item in enumerate(batch_items, 1):
        name = item.get("name", f"item_{idx}")
        in_rel = (item.get("inputs") or [item.get("input", "")])[0].lstrip("/")
        out_rel = item["output"].lstrip("/")
        in_path = GCS_ROOT / in_rel
        if not in_path.exists():
            print(f"ERROR: Input image not found at {in_path}", file=sys.stderr, flush=True)
            return 2
        out_path = GCS_ROOT / out_rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if tmp_out.exists():
            tmp_out.unlink()

        item_res = int(item.get("resolution", resolution))
        item_seed = int(item.get("seed", seed))
        item_fov_deg = float(item.get("manual_fov_deg", 40.0))
        item_fov_rad = math.radians(item_fov_deg) if item_fov_deg > 0 else -1.0
        active_cfg["decimation"] = int(item.get("decimation", decimation))
        active_cfg["tex_size"] = int(item.get("tex_size", tex_size))

        t_item = time.monotonic()
        print(f"[{idx}/{len(batch_items)}] Running Pixal3D single-view '{name}' (res={item_res}, fov={item_fov_deg}°)", flush=True)
        inference.run_inference(
            image_path=str(in_path),
            output_path=str(tmp_out),
            seed=item_seed,
            model_path=model_path,
            manual_fov=item_fov_rad,
            low_vram=use_low_vram,
            resolution=item_res,
        )
        if not tmp_out.exists():
            print(f"ERROR: Expected output GLB not found at {tmp_out}", file=sys.stderr, flush=True)
            return 1
        out_path.write_bytes(tmp_out.read_bytes())
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(
            f"[{idx}/{len(batch_items)}] Done '{name}' -> {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t_item:.1f}s",
            flush=True,
        )

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(
        f"[Pixal3D] ALL DONE ({len(batch_items)} model(s)) | "
        f"inference={time.monotonic() - t_run:.1f}s total={total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
