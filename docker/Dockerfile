FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PIXI_VERSION=0.80.0
# TensorRT plugins for sparse-convolution graphs (see docker/tensorrt_plugins/README.md).
# Off by default because the spconv C++ build takes hours. Without the plugins the image
# cannot build engines for graphs carrying autoware:: custom ops; build it with
# --build-arg BUILD_TENSORRT_PLUGINS=true for that.
ARG BUILD_TENSORRT_PLUGINS="false"
ARG USERNAME=autoware-ml
ARG USER_UID=1000
ARG USER_GID=1000

# Core environment variables
ENV CUDA_HOME="/usr/local/cuda" \
  FORCE_CUDA="1" \
  LC_ALL=C.UTF-8 \
  PIXI_HOME="/opt/pixi" \
  POLARS_MAX_THREADS="1" \
  PYTHONPATH=/workspace \
  SHELL=/bin/bash \
  PATH="/opt/pixi/bin:${PATH}" \
  TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 12.0+PTX" \
  TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

# Prompt customization
ENV GIT_PS1_DESCRIBE_STYLE=contains \
  GIT_PS1_SHOWCOLORHINTS=1 \
  GIT_PS1_SHOWDIRTYSTATE=1 \
  GIT_PS1_SHOWSTASHSTATE=1 \
  GIT_PS1_SHOWUNTRACKEDFILES=1 \
  GIT_PS1_SHOWUPSTREAM=verbose \
  PROMPT_COMMAND="__git_ps1 '"'${VIRTUAL_ENV:+($(basename "$VIRTUAL_ENV")) }'"\[\033[01;33m\](container) \[\033[01;32m\]\u@\h\[\033[00m\]:\[\033[01;34m\]\w\[\033[00m\]' '$ '"

# Install APT dependencies
# hadolint ignore=DL3008
RUN apt-get update && \
  apt-get install -y --no-install-recommends \
  cmake \
  bash-completion \
  build-essential \
  ca-certificates \
  curl \
  git \
  gosu \
  sudo \
  vim \
  && rm -rf /var/lib/apt/lists/* \
  && gosu nobody true

# Drop the inherited Ubuntu user/group from the base image so the default
# host UID/GID (1000:1000) remains available for autoware-ml remapping, then
# create the fixed container user. The entrypoint remaps this existing user to
# the host UID/GID at runtime for bind-mounted workspaces.
RUN if id -u ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
  && if getent group ubuntu >/dev/null 2>&1; then groupdel ubuntu; fi \
  && groupadd --gid "${USER_GID}" "${USERNAME}" \
  && useradd --uid "${USER_UID}" --gid "${USER_GID}" -m -s /bin/bash "${USERNAME}" \
  && echo "${USERNAME} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
  && chmod 0440 /etc/sudoers.d/${USERNAME} \
  && mkdir -p /tmp/xdg \
  && chown "${USERNAME}:${USERNAME}" /tmp/xdg \
  && chmod 700 /tmp/xdg

# Create workspace, cache, and pixi directories, then install a pinned pixi
# release artifact with checksum verification. Project environments live
# outside the bind-mounted workspace.
RUN mkdir -p /workspace /ccache /etc/pixi /opt/pixi/bin /opt/pixi/envs \
  && if [ "$(dpkg --print-architecture)" != "amd64" ]; then echo "Unsupported architecture: $(dpkg --print-architecture)" >&2; exit 1; fi \
  && PIXI_ARCHIVE="pixi-x86_64-unknown-linux-musl.tar.gz" \
  && PIXI_BASE_URL="https://github.com/prefix-dev/pixi/releases/download/v${PIXI_VERSION}" \
  && curl -fsSLo "/tmp/${PIXI_ARCHIVE}" "${PIXI_BASE_URL}/${PIXI_ARCHIVE}" \
  && curl -fsSLo "/tmp/${PIXI_ARCHIVE}.sha256" "${PIXI_BASE_URL}/${PIXI_ARCHIVE}.sha256" \
  && PIXI_SHA256="$(awk '{print $1}' "/tmp/${PIXI_ARCHIVE}.sha256")" \
  && echo "${PIXI_SHA256}  /tmp/${PIXI_ARCHIVE}" | sha256sum -c - \
  && tar -xzf "/tmp/${PIXI_ARCHIVE}" -C /opt/pixi/bin pixi \
  && chmod +x /opt/pixi/bin/pixi \
  && rm -f "/tmp/${PIXI_ARCHIVE}" "/tmp/${PIXI_ARCHIVE}.sha256" \
  && printf 'detached-environments = "/opt/pixi/envs"\n[shell]\nchange-ps1 = false\n' > /etc/pixi/config.toml

# Resolve and install the locked environment first for better layer
# reuse. Docker build stages do not expose the host NVIDIA driver, so pixi
# cannot detect the `__cuda` virtual package there. Override it to match the
# repository's pinned CUDA stack during image build.
COPY LICENSE README.md pyproject.toml setup.py pixi.lock /workspace/
WORKDIR /workspace
RUN CONDA_OVERRIDE_CUDA=12.8 /opt/pixi/bin/pixi install --locked --environment dev && \
    PIXI_HOME=/opt/pixi PIXI_BIN_DIR=/opt/pixi/bin /opt/pixi/bin/pixi shell-hook --manifest-path /workspace --environment dev --change-ps1 false > /etc/profile.d/autoware-ml.sh

# Install the project itself in editable mode inside the environment, and link the environment
# to a stable path for editors
COPY . /workspace/
RUN /opt/pixi/bin/pixi run --environment dev install-project \
  && DEV_ENV="$(echo /opt/pixi/envs/*/envs/dev)" \
  && test -d "${DEV_ENV}" \
  && ln -s "${DEV_ENV}" /opt/pixi/dev \
  && mkdir -p /usr/share/bash-completion/completions \
  && /opt/pixi/bin/pixi run --environment dev autoware-ml --show-completion bash \
      > /usr/share/bash-completion/completions/autoware-ml \
  && chown -R "${USERNAME}:${USERNAME}" /workspace /ccache

# TensorRT plugins for the sparse-convolution custom ops the deployed graphs bind against
# (autoware::ImplicitGemm and friends). Two native builds, each in its own layer: the
# spconv/cumm C++ packages the plugin links against, then the plugin itself into
# /opt/plugins. Both use the system toolchain: cumm installs headers into
# /usr/local/include, which the pixi compilers do not search.
RUN if [ "${BUILD_TENSORRT_PLUGINS}" = "true" ]; then \
      bash /workspace/docker/tensorrt_plugins/build_spconv_cpp.sh \
      && rm -rf /opt/spconv_cpp /var/lib/apt/lists/*; \
    fi
RUN if [ "${BUILD_TENSORRT_PLUGINS}" = "true" ]; then \
      PYTHON_BIN="$(/opt/pixi/bin/pixi run --environment dev which python)" \
        bash /workspace/docker/tensorrt_plugins/build_plugin.sh \
      && rm -rf /tmp/autoware_trt_plugins_build /tmp/autoware_trt_plugins_src \
                /tmp/tensorrt_oss_headers; \
    fi

# Copy and set up entrypoint
COPY docker/entrypoint.sh /entrypoint.sh

# Metadata
LABEL maintainer="TIER IV, Inc." \
  description="Autoware-ML - Machine learning framework for Autoware." \
  version="0.0.0" \
  org.opencontainers.image.source="https://github.com/tier4/autoware-ml" \
  org.opencontainers.image.vendor="TIER IV, Inc."

ENTRYPOINT ["/entrypoint.sh"]
CMD ["/bin/bash"]
