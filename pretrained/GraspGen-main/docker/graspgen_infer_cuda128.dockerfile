FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/code
ENV TORCH_CUDA_ARCH_LIST=12.0

WORKDIR /code

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libgl1 \
    libglib2.0-0 \
    libosmesa6-dev \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel packaging

RUN pip install --no-cache-dir \
    addict \
    diffusers==0.11.1 \
    h5py \
    huggingface-hub==0.25.2 \
    hydra-core \
    imageio \
    matplotlib \
    meshcat \
    msgpack \
    msgpack-numpy \
    numpy==1.26.4 \
    omegaconf \
    pybullet \
    pyyaml \
    pyzmq \
    "qpsolvers[clarabel]" \
    scikit-learn \
    scipy \
    sharedarray \
    tensorboard \
    tensorboardx \
    timm==1.0.15 \
    tqdm \
    trimesh==4.5.3 \
    webdataset \
    yapf==0.40.1 \
    yourdfpy==0.0.56

RUN pip install --no-cache-dir \
    torch-cluster \
    torch-scatter \
    -f https://data.pyg.org/whl/torch-2.8.0+cu128.html

RUN pip install --no-cache-dir \
    spconv-cu120 \
    torch-geometric

COPY pointnet2_ops /code/pointnet2_ops
RUN pip install --no-cache-dir --no-build-isolation /code/pointnet2_ops

COPY . /code

EXPOSE 5556
ENTRYPOINT ["python", "client-server/graspgen_server.py"]
