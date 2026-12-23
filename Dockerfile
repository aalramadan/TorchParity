# The default image runs PyTorch on the CPU. For an NVIDIA GPU, build with
# --build-arg TORCH_INDEX=https://pypi.org/simple and run with --gpus all.
FROM python:3.13-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# Inductor compiles its CPU code with g++.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --index-url "${TORCH_INDEX}" "torch>=2.14"
COPY . /opt/torchparity
RUN pip install --no-cache-dir /opt/torchparity

WORKDIR /work
ENTRYPOINT ["torchparity"]
CMD ["--help"]
