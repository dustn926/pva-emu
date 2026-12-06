# PVA SDK 2.10 EMU development image (x86_64 Ubuntu 22.04; runs under Rosetta on Apple Silicon)
# Build:  docker build --platform linux/amd64 -t pva-emu:2.10 .
FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git git-lfs ca-certificates wget curl \
        python3 python3-pip python3-venv python3-pyelftools \
    && rm -rf /var/lib/apt/lists/*

# Local apt repo bootstrap package downloaded from NVIDIA (see README.md)
COPY downloads/pva-sdk-2.10-local_2.10.1_all.deb /tmp/
RUN dpkg -i /tmp/pva-sdk-2.10-local_2.10.1_all.deb && rm /tmp/*.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        pva-sdk-2.10 pva-sdk-2.10-dev pva-sdk-2.10-vpu-dev-nvvpu \
        pva-sdk-2.10-emu pva-sdk-2.10-emu-dev \
    && rm -rf /var/lib/apt/lists/*

# Minimal x86 CUDA toolkit (nvcc + cudart headers) — PVA Solutions' CMake requires it even for EMU
RUN wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends cuda-nvcc-12-6 cuda-cudart-dev-12-6 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda-12.6/bin:$PATH

# DLInference samples: LLVM/Clang >= 16 (llc) + Python packages for INT8 quantization of ONNX models
RUN wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key > /etc/apt/trusted.gpg.d/apt.llvm.org.asc \
    && echo "deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-17 main" > /etc/apt/sources.list.d/llvm.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends llvm-17 clang-17 \
    && ln -sf /usr/bin/llc-17 /usr/local/bin/llc \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir \
        nvidia-modelopt==0.31.0 nvidia-modelopt-core==0.31.0 onnx==1.18.0 onnx_graphsurgeon==0.5.8 \
        onnxconverter-common==1.13.0 onnxruntime==1.22.0 onnxsim==0.4.36 pillow polygraphy==0.49.26

ENV PVA_GEN=GEN2
WORKDIR /work
