FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST="8.9" \
    MAX_JOBS=2 \
    ATTN_BACKEND=xformers \
    SPCONV_ALGO=native \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ninja-build \
    libglm-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libegl1 \
    libxrender1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone Microsoft TRELLIS (MIT)
RUN git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.git /app/TRELLIS

WORKDIR /app/TRELLIS

# Keep numpy<2 for PyTorch 2.4.0 / kaolin / spconv compatibility
RUN printf "numpy==1.26.4\n" > /tmp/constraints.txt

# Core Python deps (skip open3d since text-to-3d is unused)
RUN pip install -c /tmp/constraints.txt \
    pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless \
    scipy ninja rembg onnxruntime trimesh xatlas pyvista pymeshfix \
    igraph "transformers==4.46.3" safetensors huggingface_hub einops timm && \
    pip install -c /tmp/constraints.txt git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8 && \
    sed -i 's/from .trellis_text_to_3d import TrellisTextTo3DPipeline/# text_to_3d disabled (open3d not needed)/' /app/TRELLIS/trellis/pipelines/__init__.py

# Exact PyTorch 2.4.0 + CUDA 12.1 prebuilt GPU wheels
RUN pip install -c /tmp/constraints.txt xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -c /tmp/constraints.txt spconv-cu120 && \
    pip install -c /tmp/constraints.txt kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html

# nvdiffrast v0.3.3 (fast install + cached JIT on GCS) + L4-targeted rasterizers with MAX_JOBS=2
RUN git clone --depth 1 --branch v0.3.3 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast && \
    pip install --no-build-isolation /tmp/nvdiffrast && \
    rm -rf /tmp/nvdiffrast

RUN git clone --depth 1 --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git /tmp/diffoctreerast && \
    pip install -v --no-build-isolation /tmp/diffoctreerast && \
    rm -rf /tmp/diffoctreerast

RUN git clone --depth 1 --recurse-submodules https://github.com/autonomousvision/mip-splatting.git /tmp/mip-splatting && \
    pip install -v --no-build-isolation /tmp/mip-splatting/submodules/diff-gaussian-rasterization/ && \
    rm -rf /tmp/mip-splatting

COPY run_job.py /app/TRELLIS/run_job.py

RUN python -c "from trellis.pipelines import TrellisImageTo3DPipeline; from trellis.utils import postprocessing_utils; print('ALL IMPORTS OK')"

ENTRYPOINT ["python", "/app/TRELLIS/run_job.py"]
