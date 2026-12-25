#!/usr/bin/env python3
"""Ephemeral Cloud Run GPU job runner for Microsoft TRELLIS.2-4B (O-Voxel PBR .glb).

Runs on NVIDIA RTX PRO 6000 (Blackwell 48GB/96GB) or NVIDIA L4 (24GB).
Supports single-model env vars OR multi-model BATCH_JSON_REL (loads 4B pipeline once!).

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

import json
import os
import shutil
import sys
import time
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


def _stage_hf_repo(repo_dir_name: str) -> bool:
    """Symlink cached HF repo refs/snapshots from gcsfuse to /tmp/hf (0.01s, 0 GB /tmp RAM)."""
    gcs_model = GCS_ROOT / "cache" / "hf" / "hub" / repo_dir_name
    local_model = LOCAL_HF / "hub" / repo_dir_name
    if not gcs_model.exists():
        return False
    if (local_model / "snapshots").exists():
        return True
    t0 = time.monotonic()
    local_model.mkdir(parents=True, exist_ok=True)
    for sub in ("refs", "snapshots"):
        src = gcs_model / sub
        dst = local_model / sub
        if src.exists() and not dst.exists():
            os.symlink(src, dst)
    print(f"[TRELLIS.2] Linked {repo_dir_name} from GCSFuse in {time.monotonic() - t0:.2f}s")
    return True


def _stage_caches() -> None:
    LOCAL_HF.mkdir(parents=True, exist_ok=True)
    staged_all = True
    for repo in (
        "models--microsoft--TRELLIS.2-4B",
        "models--microsoft--TRELLIS-image-large",
        "models--facebook--dinov3-vitl16-pretrain-lvd1689m",
        "models--ZhengPeng7--BiRefNet",
    ):
        ok = _stage_hf_repo(repo)
        if not ok:
            print(f"[TRELLIS.2] Note: {repo} not found in GCS cache (will fetch online if needed)")
            staged_all = False

    if staged_all:
        os.environ["HF_HUB_OFFLINE"] = "1"
        print("[TRELLIS.2] All 4 model repos staged locally -> HF_HUB_OFFLINE=1")


def _patch_pipeline_json_for_ungated_birefnet() -> str:
    """Use cached microsoft/TRELLIS.2-4B snapshot with ungated ZhengPeng7/BiRefNet rembg (via local symlink dir)."""
    local_repo = LOCAL_HF / "hub" / "models--microsoft--TRELLIS.2-4B" / "snapshots"
    if not local_repo.exists():
        return "microsoft/TRELLIS.2-4B"
    snaps = sorted([p for p in local_repo.iterdir() if p.is_dir()])
    if not snaps:
        return "microsoft/TRELLIS.2-4B"
    snap = snaps[-1].resolve()
    cfg_path = snap / "pipeline.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rembg_args = cfg.get("args", {}).get("rembg_model", {}).get("args", {})
        if rembg_args.get("model_name") == "briaai/RMBG-2.0":
            local_snap = Path("/tmp/trellis2_patched_snap")
            if local_snap.exists():
                shutil.rmtree(local_snap)
            local_snap.mkdir(parents=True, exist_ok=True)
            for child in snap.iterdir():
                if child.name == "pipeline.json":
                    continue
                os.symlink(child, local_snap / child.name)
            rembg_args["model_name"] = "ZhengPeng7/BiRefNet"
            (local_snap / "pipeline.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            print("[TRELLIS.2] Switched rembg_model to ungated ZhengPeng7/BiRefNet (local patched snap)")
            return str(local_snap)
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
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for spec in specs:
        p = GCS_ROOT / spec["input"]
        if not p.exists():
            print(f"ERROR: Input image not found at {p} (model: {spec['name']})", file=sys.stderr)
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
    print(f"[TRELLIS.2] Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | Queued models: {len(specs)}")

    t_load0 = time.monotonic()
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(model_source)
    # With 48GB+ VRAM (RTX PRO 6000), keep everything resident on GPU for maximum speed!
    pipeline.low_vram = vram_gb < 36.0
    pipeline.cuda()
    print(
        f"[TRELLIS.2] Pipeline loaded in {time.monotonic() - t_load0:.1f}s "
        f"(low_vram={pipeline.low_vram})"
    )

    for idx, spec in enumerate(specs, start=1):
        in_path = GCS_ROOT / spec["input"]
        out_path = GCS_ROOT / spec["output"]
        print(
            f"[TRELLIS.2] [{idx}/{len(specs)}] {spec['name']} | "
            f"pipeline={spec['pipeline_type']} decimation={spec['decimation']} "
            f"tex={spec['tex_size']} steps={spec['steps']} seed={spec['seed']}"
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
        print(f"[TRELLIS.2]   Inference finished in {time.monotonic() - t_gen0:.1f}s")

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
        print(f"[TRELLIS.2]   Exported {out_path} ({size_mb:.2f} MB) in {time.monotonic() - t_exp0:.1f}s")

        del mesh, glb, image
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_s = time.monotonic() - t0
    est_cost = total_s * EST_COST_PER_SEC
    print(f"[TRELLIS.2] DONE {len(specs)} model(s) in {total_s:.1f}s | Est. GPU cost: ${est_cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
