FROM us-central1-docker.pkg.dev/gen-lang-client-0710840293/shougsledding/trellis2-blackwell:latest

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="12.0"
ENV MAX_JOBS=4
ENV OPENCV_IO_ENABLE_OPENEXR=1

WORKDIR /app

# Clone TencentARC/Pixal3D (default branch — built on TRELLIS.2 backbone)
RUN git clone --depth 1 https://github.com/TencentARC/Pixal3D.git /app/Pixal3D

# Install Pixal3D delta dependencies (base image already has torch 2.8 cu128, flash_attn 2.8.3,
# nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o_voxel, transformers >= 4.56)
RUN pip install --no-cache-dir \
    "git+https://github.com/microsoft/MoGe.git" \
    "diffusers==0.37.1" \
    "plyfile==1.1.3" \
    "huggingface-hub>=0.34.0,<1.0" \
    "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl"

# Install official prebuilt NATTEN 0.21.1 wheel for torch 2.8.0 + cu128 + cp311 (5s instead of 90m compile!)
RUN pip install --no-cache-dir \
    https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.1/natten-0.21.1%2Btorch280cu128-cp311-cp311-linux_x86_64.whl

# Strip expandable_segments:True from Pixal3D scripts (unsupported on Cloud Run fractional Blackwell MIG 2g.48gb)
RUN sed -i 's/os.environ\["PYTORCH_CUDA_ALLOC_CONF"\].*/os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)/g' \
    /app/Pixal3D/inference.py /app/Pixal3D/inference_mv.py

# Verify core imports at build time (CPU-only Cloud Build)
RUN PYTHONPATH=/app/Pixal3D python -c "import importlib.util, torch, flash_attn, transformers, diffusers, plyfile; missing = [m for m in ('pixal3d','moge','natten','o_voxel','cumesh','flex_gemm') if importlib.util.find_spec(m) is None]; assert not missing, f'Missing modules: {missing}'; print('PIXAL3D BUILD CHECK OK | torch=', torch.__version__)"

COPY run_job.py /app/run_job.py
ENTRYPOINT ["python", "/app/run_job.py"]
