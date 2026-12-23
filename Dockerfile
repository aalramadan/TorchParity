# The default image runs PyTorch on the CPU. For an NVIDIA GPU, build with
# --build-arg TORCH_INDEX=https://pypi.org/simple and run with --gpus all.
FROM python:3.14-slim

# Inductor compiles its CPU code with g++.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX}" "torch>=2.14"
COPY . /opt/torchparity
RUN pip install --no-cache-dir /opt/torchparity

# The user of the image owns what it writes to /work. Give it the IDs of the host user with
# --build-arg USER_ID="$(id -u)" --build-arg GROUP_ID="$(id -g)" when these are not 1000.
ARG USER_ID=1000
ARG GROUP_ID=1000
RUN (getent group "${GROUP_ID}" || groupadd --gid "${GROUP_ID}" torchparity) \
    && useradd --non-unique --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home torchparity \
    && mkdir /work /cache \
    && chown "${USER_ID}:${GROUP_ID}" /work /cache

# The caches of ~/.cache, such as that of torch.hub, kept across runs in a named volume.
# Inductor keeps its cache apart, since each run of TorchParity gives it a fresh one.
ENV XDG_CACHE_HOME=/cache
VOLUME /cache

USER torchparity
WORKDIR /work
ENTRYPOINT ["torchparity"]
CMD ["--help"]
