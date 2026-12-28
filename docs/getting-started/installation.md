---
icon: lucide/download
---

# Installation

Autoware-ML runs well in a Docker container with GPU support. We encourage you to use Docker for the smoothest experience during Early Alpha.

---

## Prerequisites

- **Autoware-ML**

  ```bash
  cd
  git clone https://github.com/tier4/autoware-ml.git
  cd autoware-ml
  ```

- **NVIDIA GPU** with CUDA support (Compute Capability 8.0+)

- **NVIDIA Driver** version 580 or higher

    === "With Docker"
        - **Docker Engine** version 20.10 or higher
        - **NVIDIA Container Toolkit** for GPU support in Docker

    === "Without Docker"
        - **NVIDIA CUDA Toolkit** for local development and building CUDA-backed native dependencies and ops
        - **Pixi** for managing locked development environments and dependencies
        - **Bash Completion** for autoware-ml CLI command completion on the host

---

## Host Setup

=== "Automated Setup with Ansible"

    We provide separate Ansible playbooks for Docker-based and local
    development:

    ```bash

    # Remove apt-installed Ansible (In Ubuntu 22.04, the Ansible version is old)
    sudo apt purge ansible

    # Install pip
    sudo apt -y update
    sudo apt -y install python3-pip

    # Install Ansible (if not already installed)
    sudo python3 -m pip install ansible==10.7.0

    # Install required Ansible collections
    cd ~/autoware-ml
    ansible-galaxy collection install -f -r ansible-galaxy-requirements.yaml

    # Pick one of the two playbooks below depending on your workflow:
    # Docker-based development host
    ansible-playbook ansible/playbooks/setup_docker_host.yaml -K

    # Local pixi development host
    ansible-playbook ansible/playbooks/setup_local_host.yaml -K
    ```

=== "Manual Setup"

    If you prefer to install components individually, see the tabs below.
    Follow only the tabs that match your workflow.

    === "NVIDIA Drivers"
        **Scope:** `Docker` and `Local`

        Check if you have a compatible NVIDIA driver installed:
        ```bash
        nvidia-smi
        ```

        If not installed or outdated:

        ```bash
        # Install prerequisites
        sudo apt-get install -y software-properties-common build-essential dkms

        # Add NVIDIA driver repository
        sudo add-apt-repository ppa:graphics-drivers/ppa
        sudo apt-get update

        # Install NVIDIA driver (version 580 recommended)
        sudo apt-get install -y nvidia-driver-580

        # Reboot required
        sudo reboot
        ```

        After rebooting, verify with `nvidia-smi`.

    === "Docker Engine"
        **Scope:** `Docker`

        Remove any old Docker installations:

        ```bash
        sudo apt-get remove docker docker-engine docker.io containerd runc
        ```

        Install Docker from the official repository:

        ```bash
        # Install dependencies
        sudo apt-get update
        sudo apt-get install -y ca-certificates curl gnupg lsb-release

        # Create keyrings directory
        sudo mkdir -p /etc/apt/keyrings

        # Add Docker's GPG key
        sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
        sudo chmod 644 /etc/apt/keyrings/docker.asc

        # Add the repository
        echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
            https://download.docker.com/linux/ubuntu $(lsb_release -cs) stable" | \
            sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

        # Install Docker
        sudo apt-get update
        sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

        # Verify installation
        sudo docker run hello-world
        ```

        Post-Installation steps for running Docker without sudo:

        ```bash
        # Create docker group
        sudo groupadd docker

        # Add your user to the group
        sudo usermod -aG docker $USER

        # Log out and back in, then verify
        docker run hello-world
        ```

    === "NVIDIA Container Toolkit"
        **Scope:** `Docker`

        This enables Docker to access your GPU:

        ```bash
        # Add NVIDIA GPG key
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
            sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

        # Add repository
        echo "deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] \
            https://nvidia.github.io/libnvidia-container/stable/deb/$(dpkg --print-architecture) /" | \
            sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

        # Install
        sudo apt-get update
        sudo apt-get install -y nvidia-container-toolkit

        # Configure Docker runtime
        sudo nvidia-ctk runtime configure --runtime=docker
        sudo systemctl restart docker
        ```

        Verify GPU access in Docker:

        ```bash
        docker run --rm --gpus all nvidia/cuda:13.0.3-base-ubuntu22.04 nvidia-smi
        ```

        You should see your GPU information printed.

    === "NVIDIA CUDA Toolkit"
        **Scope:** `Local`

        This gives you `nvcc` and CUDA libraries for local development and building CUDA-backed packages from source:

        ```bash
        UBUNTU_MAJOR_VERSION="$(. /etc/os-release && echo "${VERSION_ID%%.*}")"

        if [ "$(uname -m)" != "x86_64" ]; then
          echo "Unsupported architecture: $(uname -m)" >&2
          exit 1
        fi

        sudo apt-get update
        sudo apt-get install -y wget
        wget "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${UBUNTU_MAJOR_VERSION}04/x86_64/cuda-keyring_1.1-1_all.deb"
        sudo dpkg -i cuda-keyring_1.1-1_all.deb
        sudo apt-get update

        # NVIDIA's guide uses `cuda-toolkit`; Autoware-ML pins the 13.0 series
        # to match the repository's current CUDA stack.
        sudo apt-get install -y cuda-toolkit-13-0

        cat <<'EOF' | sudo tee /etc/profile.d/cuda-toolkit.sh >/dev/null
        export CUDA_HOME=/usr/local/cuda
        export PATH=/usr/local/cuda/bin${PATH:+:${PATH}}
        EOF

        sudo reboot

        # After reboot, open a new shell
        nvcc --version
        ```

    === "Bash Completion"
        **Scope:** `Local`

        Install Bash completion support on the host:

        ```bash
        sudo apt-get update
        sudo apt-get install -y bash-completion
        ```

    === "Pixi"
        **Scope:** `Local`

        Install `pixi` for local development:

        ```bash
        if [ "$(uname -m)" != "x86_64" ]; then
          echo "Unsupported architecture: $(uname -m)" >&2
          exit 1
        fi

        PIXI_VERSION="0.80.0"
        PIXI_ARCHIVE="pixi-x86_64-unknown-linux-musl.tar.gz"
        PIXI_BASE_URL="https://github.com/prefix-dev/pixi/releases/download/v${PIXI_VERSION}"

        mkdir -p "$HOME/.pixi/bin"
        curl -fsSLo "/tmp/${PIXI_ARCHIVE}" "${PIXI_BASE_URL}/${PIXI_ARCHIVE}"
        curl -fsSLo "/tmp/${PIXI_ARCHIVE}.sha256" "${PIXI_BASE_URL}/${PIXI_ARCHIVE}.sha256"
        (cd /tmp && sha256sum -c "${PIXI_ARCHIVE}.sha256")
        tar -xzf "/tmp/${PIXI_ARCHIVE}" -C "$HOME/.pixi/bin" pixi
        chmod +x "$HOME/.pixi/bin/pixi"
        rm -f "/tmp/${PIXI_ARCHIVE}" "/tmp/${PIXI_ARCHIVE}.sha256"
        export PATH="$HOME/.pixi/bin:$PATH"
        ```

        Or if you want to use latest `pixi` version, just run:
        ```bash
        curl -fsSL https://pixi.sh/install.sh | sh
        ```

        After `install.sh` you can start a new shell instead of exporting `PATH`
        manually in the current session.

---

## Project Setup

Create the settings of the checkout from the template, then set the dataset root in it, see
[Settings](#settings):

```bash
cd ~/autoware-ml
cp .env.example .env
```

=== "With Docker"

    Pull the latest Docker image from our registry:

    ```bash
    docker pull ghcr.io/tier4/autoware-ml:latest
    ```

    If you need to modify the Docker image or can't pull from our registry:

    ```bash
    cd ~/autoware-ml
    ./docker/build.sh
    ```

    Then run with:

    ```bash
    ./docker/container.sh --run
    ```

    The container image builds the full locked contributor `pixi`
    environment (`dev`) on top of an Ubuntu 24.04 CUDA/cuDNN development
    base. PyTorch and the rest of the ML stack come from the lockfile rather
    than from a preloaded PyTorch image.

=== "Without Docker"

    !!! warning "Not Recommended for Alpha"
        We recommend Docker for the smoothest experience during Early Alpha.

    Local installation uses the same locked `pixi` environments as Docker.
    Before running `pixi`, make sure the machine-level GPU prerequisites are
    already installed:

    - NVIDIA driver 580 or newer, compatible with CUDA 13.0
    - CUDA toolkit 13.0 with `nvcc` available on `PATH`

    The local `dev` environment can still build CUDA-backed native
    dependencies and Autoware-ML ops, so the CUDA toolkit is a required local
    prerequisite even though Docker keeps that system layer inside the image.

    Then choose the environment that matches your workflow:

    ```bash
    cd ~/autoware-ml
    ```

    Then choose **one** of the environments below:

    === "Runtime / use only"

        ```bash
        pixi install --locked --environment default
        pixi run --environment default setup-project
        pixi shell --environment default
        ```

    === "Contributor (recommended)"

        Includes the full runtime stack plus tmux, compilers, docs tooling, and
        build utilities.

        ```bash
        pixi install --locked --environment dev
        pixi run --environment dev setup-project
        pixi shell --environment dev
        ```

    === "Contributor (with t4sparse)"

        The `dev` environment plus `t4sparse` (see
        [PointTransformerV3](../models/ptv3.md#mixed-precision)). Currently only available to TIER IV members.

        ```bash
        pixi install --locked --environment t4sparse
        pixi run --environment t4sparse setup-project
        pixi shell --environment t4sparse
        ```

    The separate `docs` environment is reserved for documentation-only
    workflows and CI - you do not need to install it manually.

    The `setup-project` task installs Bash completion automatically. Open a
    new shell after it finishes so the completion file is loaded.

---

## Dataset Setup

We assume all datasets are stored in the same directory. You can organize paths as you prefer, but you will need to update our configuration files to match your dataset paths. The recommended structure is:

```text
/path/to/your/datasets
                  ├── nuscenes
                  ├── t4dataset
                  ├── ...
```

## Settings

The settings of a checkout live in `.env` at the repository root. Docker and `pixi` runs read
the same file, and it is the only place autoware-ml reads them from. Git ignores it, so every
checkout and worktree holds its own copy, created from `.env.example` in
[Project Setup](#project-setup). Set the dataset root there:

```bash
# Required, read only.
AUTOWARE_ML_DATA_PATH=/path/to/your/datasets
```

| Setting                      | Meaning                                                                                                   | When empty                                 |
| ---------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| `AUTOWARE_ML_DATA_PATH`      | Root of the datasets                                                                                      | Commands that read data stop with an error |
| `AUTOWARE_ML_CONFIGS_PATH`   | External configs, see [Configuration](../user-guide/configuration.md#external-configs-and-scenario-lists) | Only the bundled configs                   |
| `AUTOWARE_ML_SCENARIOS_PATH` | Root of the scenario lists, the T4Dataset configs read `t4dataset/` below it                              | T4Dataset configs stop with an error       |
| `AUTOWARE_ML_CACHE_PATH`     | Root of the cached record tables                                                                          | `.cache` of the repository root            |
| `AUTOWARE_ML_WORKING_DIR`    | Root of the outputs of a run without the MLflow logger                                                    | The repository root                        |

Every setting is an absolute host path. `./docker/container.sh --run` and the
[dev container](devcontainer.md) mount each setting that is set at the same path inside the
container, the dataset root read only.

Record tables are cached below `AUTOWARE_ML_CACHE_PATH`, so the dataset root stays read only.
Users who share the datasets can point it at a shared directory, so every table is built once.

## Next Steps

Navigate to [Quick Start](quickstart.md) to start training your first model.

!!! tip "Dev Containers"
    For the best development experience, see [Dev Containers](devcontainer.md) first.
