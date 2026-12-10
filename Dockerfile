# PVA SDK 2.10 build image for the real Jetson PVA (x86_64 Ubuntu 22.04; runs under Rosetta on Apple Silicon).
# The NVVPU compiler is x86_64-only and the Jetson ships only the cuPVA runtime, so VPU apps are cross-built
# here (PVA_BUILD_MODE=L4T) and run on the Orin. No EMU.
# Build:  docker build --platform linux/amd64 -t pva-sdk:2.10 .
# The ONNX-path tools (CUDA, LLVM, quantization packages for work/dit) are in Dockerfile.onnx.
FROM --platform=linux/amd64 ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git git-lfs ca-certificates wget curl \
        python3 python3-pip python3-venv python3-pyelftools \
        gcc-aarch64-linux-gnu g++-aarch64-linux-gnu \
    && rm -rf /var/lib/apt/lists/*

# Local apt repo bootstrap package downloaded from NVIDIA (see README.md).
# Not the pva-sdk-2.10 meta package: it pulls in the EMU.
COPY downloads/pva-sdk-2.10-local_2.10.1_all.deb /tmp/
RUN dpkg -i /tmp/pva-sdk-2.10-local_2.10.1_all.deb && rm /tmp/*.deb \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        pva-sdk-2.10-dev pva-sdk-2.10-vpu-dev-nvvpu pva-sdk-2.10-l4t-dev pva-sdk-2.10-l4t-cross \
    && rm -rf /var/lib/apt/lists/*

ENV PVA_GEN=GEN2
WORKDIR /work
