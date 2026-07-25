FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    python3.11 \
    python3.11-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/arraypull
COPY . /workspace/arraypull

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
ARG TORCH_SPEC=torch==2.11.0+cu128
RUN python3.11 -m venv /opt/arraypull-gpu \
    && /opt/arraypull-gpu/bin/pip install --upgrade pip \
    && /opt/arraypull-gpu/bin/pip install --extra-index-url "${TORCH_INDEX}" "${TORCH_SPEC}" \
    && /opt/arraypull-gpu/bin/pip install -r gpu/requirements.txt

ENV PATH=/opt/arraypull-gpu/bin:$PATH
CMD ["bash", "gpu/scripts/run_gpu_establishment.sh"]
