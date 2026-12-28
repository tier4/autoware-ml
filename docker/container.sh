#!/usr/bin/env bash

# Copyright 2025 TIER IV, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# shellcheck disable=SC2086,SC2124

set -e

# Define terminal colors
RED='\033[0;31m'
GREEN='\033[0;32m'
ORANGE='\033[0;33m'
NC='\033[0m' # No Color

SCRIPT_DIR=$(readlink -f "$(dirname "$0")")
WORKSPACE_ROOT="$SCRIPT_DIR/.."

# Default values
option_headless=false
option_detached=false
option_pull_latest_image=false
option_run=false
option_exec=false
option_stop=false
GPU_SPEC="all"
SETTINGS_MOUNTS=()
WORKSPACE=""
MEMORY_CONFIG=""
MODE=""
CONTAINER=""
CONTAINER_NAME=""
USER_ENV=""
LOCALTIME_MOUNT=""
CMD="bash"
DOCKER_TTY="-it"
RUN_CMD=("bash")
RUN_TAIL=()

# Function to print help message
print_help() {
    echo -e "\n------------------------------------------------------------"
    echo -e "${RED}Usage:${NC} container.sh (--run | --exec | --stop) [OPTIONS]"
    echo -e "Options:"
    echo -e "  ${GREEN}--help/-h${NC}            Display this help message"
    echo -e "  ${GREEN}--headless${NC}           Run Autoware-ML in headless mode (default: false)"
    echo -e "  ${GREEN}--detached${NC}           Start the container in detached mode, then enter it automatically"
    echo -e "  ${GREEN}--gpus${NC}               Specify GPU devices for Docker (default: all, e.g. all or device=0,1)"
    echo -e "  ${GREEN}--pull-latest-image${NC}  Pull the latest image before starting the container"
    echo -e "  ${GREEN}--run${NC}                Create and start a new container"
    echo -e "  ${GREEN}--exec${NC}               Enter an existing running container"
    echo -e "  ${GREEN}--stop${NC}               Stop a running container"
    echo -e "  ${GREEN}--cmd${NC}                Command to run inside the container (default: bash, an interactive shell). Example: --cmd \"pytest autoware_ml/tests\""
    echo ""
    echo -e "Every path of .env is mounted at the same path inside the container."
    echo ""
}

# Parse arguments
parse_arguments() {
    while [ "$1" != "" ]; do
        case "$1" in
        --help | -h)
            print_help
            exit 0
            ;;
        --headless)
            option_headless=true
            ;;
        --detached)
            option_detached=true
            ;;
        --gpus)
            validate_option_value "--gpus" "$2"
            GPU_SPEC="$2"
            shift
            ;;
        --pull-latest-image)
            option_pull_latest_image=true
            ;;
        --run)
            option_run=true
            ;;
        --exec)
            option_exec=true
            ;;
        --stop)
            option_stop=true
            ;;
        --cmd)
            validate_option_value "--cmd" "$2"
            CMD="$2"
            shift
            ;;
        --*)
            echo "Unknown option: $1"
            print_help
            exit 1
            ;;
        -*)
            echo "Unknown option: $1"
            print_help
            exit 1
            ;;
        esac
        shift
    done
}

validate_option_value() {
    local option_name="$1"
    local option_value="$2"

    if [ -z "$option_value" ] || [[ $option_value == -* ]]; then
        echo -e "${RED}Error: ${option_name} requires a value.${NC}"
        print_help
        exit 1
    fi
}

validate_actions() {
    local action_count=0

    [ "$option_run" = "true" ] && action_count=$((action_count + 1))
    [ "$option_exec" = "true" ] && action_count=$((action_count + 1))
    [ "$option_stop" = "true" ] && action_count=$((action_count + 1))

    if [ "$action_count" -eq 0 ]; then
        echo -e "${RED}Error: One action is required: --run, --exec, or --stop.${NC}"
        print_help
        exit 1
    fi

    if [ "$action_count" -gt 1 ]; then
        echo -e "${RED}Error: Specify only one action: --run, --exec, or --stop.${NC}"
        print_help
        exit 1
    fi
}

container_is_running() {
    docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"
}

# Set the docker image and workspace variables
set_variables() {
    if [ -f /etc/localtime ]; then
        LOCALTIME_MOUNT="--mount type=bind,source=/etc/localtime,target=/etc/localtime,readonly"
    fi

    IMAGE="ghcr.io/tier4/autoware-ml:latest"
    WORKSPACE="--mount type=bind,source=${WORKSPACE_ROOT},target=/workspace"
    MEMORY_CONFIG="--ipc=host --ulimit memlock=-1 --ulimit stack=67108864" # 64MB

    # Set container name based on USER environment variable
    if [ -n "$USER" ]; then
        CONTAINER_NAME="autoware-ml-${USER}"
    else
        CONTAINER_NAME="autoware-ml"
    fi
    CONTAINER="--name ${CONTAINER_NAME}"
}

# Mount the path of a .env setting at the same path inside the container, nothing when it is not
# set. Shared propagation lets automounted network shares mount again inside the container after
# they expire on the host.
add_same_path_mount() {
    local name="$1"
    local options="$2"
    local path="${!name}"

    if [ -z "$path" ]; then
        return
    fi
    if [[ $path != /* ]]; then
        echo -e "${RED}Error: ${name} in .env must be an absolute path, got ${path}.${NC}"
        exit 1
    fi
    SETTINGS_MOUNTS+=(--mount "type=bind,source=${path},target=${path},bind-propagation=rshared${options}")
}

# Mount the paths of the .env settings, the dataset root read only
set_settings_mounts() {
    local settings_file="${WORKSPACE_ROOT}/.env"

    if [ ! -f "$settings_file" ]; then
        echo -e "${RED}Error: ${settings_file} is missing. Copy ${WORKSPACE_ROOT}/.env.example to it and set the paths.${NC}"
        exit 1
    fi
    # shellcheck disable=SC1090
    source "$settings_file"

    add_same_path_mount AUTOWARE_ML_DATA_PATH ",readonly"
    add_same_path_mount AUTOWARE_ML_CACHE_PATH ""
    add_same_path_mount AUTOWARE_ML_CONFIGS_PATH ""
    add_same_path_mount AUTOWARE_ML_SCENARIOS_PATH ""
    add_same_path_mount AUTOWARE_ML_WORKING_DIR ""
}

# Set X display variables
set_x_display() {
    MOUNT_X=""
    if [ "$option_headless" = "false" ]; then
        MOUNT_X="-e DISPLAY=$DISPLAY --mount type=bind,source=/tmp/.X11-unix,target=/tmp/.X11-unix"
        if [ -d /dev/dri ]; then
            MOUNT_X="${MOUNT_X} --mount type=bind,source=/dev/dri,target=/dev/dri,readonly"
        fi
        xhost + >/dev/null
    fi
}

set_detached_mode() {
    if [ "$option_detached" = "true" ]; then
        MODE="-d"
    fi
}

# Set user configuration to match host user
set_user_config() {
    HOST_UID=$(id -u)
    HOST_GID=$(id -g)
    USER_ENV="-e HOST_UID=${HOST_UID} -e HOST_GID=${HOST_GID} -e XDG_RUNTIME_DIR=/tmp/xdg"
}

# Resolve the in-container command and TTY flags from --cmd
set_command() {
    # Use an interactive TTY only when stdin is a terminal, so non-interactive
    # invocations (CI, piped runs) work without "the input device is not a TTY".
    if [ -t 0 ]; then
        DOCKER_TTY="-it"
    else
        DOCKER_TTY="-i"
    fi

    if [ "$CMD" = "bash" ]; then
        # Default: an interactive shell, matching the previous behavior.
        RUN_CMD=("bash")
        RUN_TAIL=()
    else
        # Run the requested command through a login shell so PATH/env are set up.
        RUN_CMD=("bash" "-lc" "$CMD")
        if [ "$option_detached" = "true" ]; then
            RUN_TAIL=()
        else
            RUN_TAIL=("bash" "-lc" "$CMD")
        fi
    fi
}

# Execute into an existing running container
exec_container() {
    # Check if container exists and is running
    if ! container_is_running; then
        echo -e "${RED}Error: Container '${CONTAINER_NAME}' is not running.${NC}"
        echo -e "${ORANGE}For usage instructions, run:${NC}"
        echo -e "  ${ORANGE}./docker/container.sh --help${NC}"
        exit 1
    fi

    echo -e "${GREEN}-----------------------------------------------------------------${NC}"
    echo -e "${GREEN}Entering Autoware-ML container${NC}"
    echo -e "${GREEN}CONTAINER:${NC} ${CONTAINER_NAME}"
    echo -e "${GREEN}COMMAND:${NC} ${CMD}"
    echo -e "${GREEN}-----------------------------------------------------------------${NC}"

    # Use the mounted workspace entrypoint so container execution stays in sync
    # with the checked-out repository without requiring an image rebuild.
    docker exec ${DOCKER_TTY} -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" "${CONTAINER_NAME}" /workspace/docker/entrypoint.sh "${RUN_CMD[@]}"
}

wait_for_container() {
    local retries=10

    while [ "$retries" -gt 0 ]; do
        if container_is_running; then
            return 0
        fi
        sleep 1
        retries=$((retries - 1))
    done

    echo -e "${RED}Error: Container '${CONTAINER_NAME}' did not become ready in time.${NC}"
    exit 1
}

# Stop a running container
stop_container() {
    # Check if container exists and is running
    if ! container_is_running; then
        echo -e "${RED}Error: Container '${CONTAINER_NAME}' is not running.${NC}"
        exit 1
    fi

    echo -e "${GREEN}-----------------------------------------------------------------${NC}"
    echo -e "${GREEN}Stopping Autoware-ML container${NC}"
    echo -e "${GREEN}CONTAINER:${NC} ${CONTAINER_NAME}"
    echo -e "${GREEN}-----------------------------------------------------------------${NC}"

    docker stop "${CONTAINER_NAME}"
    echo -e "${GREEN}Container stopped successfully.${NC}"
}

print_run_command() {
    echo docker run ${DOCKER_TTY} --rm --net=host --gpus "${GPU_SPEC}" ${MODE} ${MEMORY_CONFIG} ${MOUNT_X} \
        -e XAUTHORITY="${XAUTHORITY}" -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e TZ="$(cat /etc/timezone)" \
        ${USER_ENV} \
        ${LOCALTIME_MOUNT} ${WORKSPACE} "${SETTINGS_MOUNTS[@]}" ${CONTAINER} ${IMAGE} "${RUN_TAIL[@]}"
}

# Run a new container
run() {
    set_settings_mounts
    set_x_display
    set_detached_mode
    set_user_config

    echo -e "${GREEN}-----------------------------------------------------------------${NC}"
    echo -e "${GREEN}Launching Autoware-ML${NC}"
    echo -e "${GREEN}IMAGE:${NC} ${IMAGE}"
    echo -e "${GREEN}-----------------------------------------------------------------${NC}"

    if [ "$option_pull_latest_image" = "true" ]; then
        docker pull "${IMAGE}"
    fi

    # Launch the container
    print_run_command
    docker run ${DOCKER_TTY} --rm --net=host --gpus "${GPU_SPEC}" ${MODE} ${MEMORY_CONFIG} ${MOUNT_X} \
        -e XAUTHORITY=${XAUTHORITY} -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e TZ="$(cat /etc/timezone)" \
        ${USER_ENV} \
        ${LOCALTIME_MOUNT} ${WORKSPACE} "${SETTINGS_MOUNTS[@]}" ${CONTAINER} ${IMAGE} "${RUN_TAIL[@]}"

    if [ "$option_detached" = "true" ]; then
        wait_for_container
        exec_container
    fi
}

# Main script execution
main() {
    parse_arguments "$@"
    validate_actions
    set_variables
    set_command

    if [ "$option_stop" = "true" ]; then
        stop_container
    elif [ "$option_exec" = "true" ]; then
        exec_container
    elif [ "$option_run" = "true" ]; then
        run
    fi
}

# Execute the main script
main "$@"
