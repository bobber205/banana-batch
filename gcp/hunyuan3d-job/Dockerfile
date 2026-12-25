FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
# Target both Ada (L4 sm_89) and Blackwell (RTX PRO 6000 sm_120) in one reusable image!
ENV TORCH_CUDA_ARCH_LIST="8.9;12.0"
ENV MAX_JOBS=2
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Ubuntu 22.04 ships with Python 3.10 natively (matches bpy 4.0.0 cp310 wheel!)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    curl \
    wget \
    build-essential \
    ninja-build \
    cmake \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libxrender1 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxkbcommon0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 \
    && pip install --no-cache-dir --upgrade pip setuptools wheel

WORKDIR /app

# PyTorch 2.8.0 + CUDA 12.8 (native Blackwell sm_120 + Ada sm_89 support)
RUN pip install --no-cache-dir \
    torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128

# Core Hunyuan3D-2.1 Python dependencies (lean headless subset, numpy<2 for basicsr/bpy)
RUN pip install --no-cache-dir \
    ninja==1.11.1.1 \
    pybind11==2.13.4 \
    transformers==4.46.0 \
    diffusers==0.30.0 \
    accelerate==1.1.1 \
    pytorch-lightning==1.9.5 \
    huggingface-hub==0.30.2 \
    safetensors==0.4.4 \
    "numpy==1.26.4" \
    scipy==1.14.1 \
    einops==0.8.0 \
    pandas==2.2.2 \
    opencv-python-headless==4.10.0.84 \
    imageio==2.36.0 \
    scikit-image==0.24.0 \
    rembg==2.0.65 \
    realesrgan==0.3.0 \
    basicsr==1.4.2 \
    trimesh==4.4.7 \
    pymeshlab==2022.2.post3 \
    pygltflib==1.16.3 \
    xatlas==0.0.9 \
    open3d==0.18.0 \
    omegaconf==2.3.0 \
    pyyaml==6.0.2 \
    configargparse==1.7 \
    tqdm==4.66.5 \
    psutil==6.0.0 \
    cupy-cuda12x \
    onnxruntime==1.19.2 \
    torchmetrics==1.6.0 \
    pydantic==2.10.6 \
    timm \
    torchdiffeq \
    Pillow

# Official Blender bpy 4.0.0 wheel (cp310) for lossless PBR OBJ -> GLB export
RUN pip install --no-cache-dir \
    https://download.blender.org/pypi/bpy/bpy-4.0.0-cp310-cp310-manylinux_2_28_x86_64.whl

# Clone Hunyuan3D-2.1, compile custom_rasterizer & mesh_inpaint_processor, fetch RealESRGAN
RUN git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /app/Hunyuan3D-2.1

WORKDIR /app/Hunyuan3D-2.1

RUN pip install --no-cache-dir --no-build-isolation ./hy3dpaint/custom_rasterizer \
    && bash hy3dpaint/DifferentiableRenderer/compile_mesh_painter.sh \
    && mkdir -p hy3dpaint/ckpt \
    && wget -q https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -O hy3dpaint/ckpt/RealESRGAN_x4plus.pth

# Verify all core imports & compiled extensions at build time
RUN python -c "import sys; sys.path.insert(0,'./hy3dshape'); sys.path.insert(0,'./hy3dpaint'); from torchvision_fix import apply_fix; apply_fix(); import torch, bpy; from custom_rasterizer import rasterize, interpolate; from hy3dpaint.DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint; from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline; from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig; print('HUNYUAN3D-2.1 ALL IMPORTS OK | torch=', torch.__version__, 'bpy=', bpy.app.version_string)"

COPY run_job.py /app/run_job.py
ENTRYPOINT ["python", "/app/run_job.py"]
