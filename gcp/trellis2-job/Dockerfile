FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
# Target Blackwell (RTX PRO 6000 sm_120) cleanly — halves compile time & wheel size
ENV TORCH_CUDA_ARCH_LIST="12.0"
ENV MAX_JOBS=3
ENV OPENCV_IO_ENABLE_OPENEXR=1
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    git \
    curl \
    wget \
    build-essential \
    ninja-build \
    cmake \
    libjpeg-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /app

# PyTorch 2.8.0 + CUDA 12.8 (native Blackwell sm_120 + Ada sm_89 support)
RUN pip install --no-cache-dir \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Official prebuilt FlashAttention 2.8.3 wheel matching torch 2.8 + cu12 + cxx11abiTRUE + cp311
RUN pip install --no-cache-dir \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl

# Core TRELLIS.2 Python dependencies (transformers >= 4.56 for DINOv3ViTModel)
RUN pip install --no-cache-dir \
    "transformers>=4.56.0,<5.0.0" \
    accelerate \
    huggingface-hub \
    safetensors \
    imageio imageio-ffmpeg \
    tqdm easydict \
    opencv-python-headless \
    ninja trimesh \
    pandas lpips zstandard \
    Pillow kornia timm scipy einops \
    rembg onnxruntime

RUN pip install --no-cache-dir \
    git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# Clone TRELLIS.2 and its custom CUDA extensions
RUN git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git /app/TRELLIS.2

RUN mkdir -p /tmp/ext \
    && git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast \
    && git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git /tmp/ext/nvdiffrec \
    && git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/ext/CuMesh \
    && git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/ext/FlexGEMM

RUN pip install --no-cache-dir --no-build-isolation /tmp/ext/nvdiffrast \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/nvdiffrec \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/CuMesh \
    && pip install --no-cache-dir --no-build-isolation /tmp/ext/FlexGEMM \
    && pip install --no-cache-dir --no-build-isolation /app/TRELLIS.2/o-voxel \
    && rm -rf /tmp/ext

# Verify core packages & compiled extension specs (CPU-only Cloud Build has no NVIDIA driver for flex_gemm import)
RUN PYTHONPATH=/app/TRELLIS.2 python -c "import importlib.util, torch, flash_attn, nvdiffrast.torch, transformers; from transformers import DINOv3ViTModel; missing = [m for m in ('cumesh','flex_gemm','o_voxel','trellis2') if importlib.util.find_spec(m) is None]; assert not missing, f'Missing modules: {missing}'; print('TRELLIS.2 BUILD CHECK OK | torch=', torch.__version__, 'abi=', torch._C._GLIBCXX_USE_CXX11_ABI)"

COPY run_job.py /app/run_job.py
ENTRYPOINT ["python", "/app/run_job.py"]
