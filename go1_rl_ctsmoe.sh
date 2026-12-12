#!/usr/bin/env bash
#
# Copyright (c) 2026 Tianyang Wu
# SPDX-License-Identifier: MIT

set -euo pipefail

GO1_RL_CTSMOE_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_exe="${PYTHON_EXE:-python}"
rsl_rl_path="${GO1_RL_CTSMOE_PATH}/source/rsl_rl"
go1_rl_ctsmoe_path="${GO1_RL_CTSMOE_PATH}/source/go1_rl_ctsmoe"
locomotion_rl_lab_path="${GO1_RL_CTSMOE_PATH}/source/locomotion_rl_lab"
export PYTHONPATH="${rsl_rl_path}:${locomotion_rl_lab_path}:${go1_rl_ctsmoe_path}${PYTHONPATH:+:${PYTHONPATH}}"

configure_cuda_library_path() {
    local cuda_lib_path
    cuda_lib_path="$(
        "${python_exe}" -c '
import importlib.util
from pathlib import Path

for module_name in ("nvidia.cu13", "nvidia.cuda_nvrtc"):
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.submodule_search_locations is None:
        continue
    for location in spec.submodule_search_locations:
        lib_path = Path(location) / "lib"
        if any(lib_path.glob("libnvrtc-builtins.so*")):
            print(lib_path)
            raise SystemExit
'
    )"
    if [[ -n "${cuda_lib_path}" && ":${LD_LIBRARY_PATH:-}:" != *":${cuda_lib_path}:"* ]]; then
        export LD_LIBRARY_PATH="${cuda_lib_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
}

ensure_optional_dependencies() {
    "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/ensure_dependencies.py" "$1"
}

usage() {
    echo "Usage: ./go1_rl_ctsmoe.sh {--install|--fetch-go1-assets|--generate-vscode-settings|--list|--train|--train-distributed|--play} [arguments]"
    echo "       ./go1_rl_ctsmoe.sh --deploy-mujoco [arguments]"
    echo "       MuJoCo runs until you close the viewer or press Ctrl+C. Use --duration SECONDS for a time limit."
    echo "       MuJoCo uses a fixed command by default. Use --interactive for sliders or --joystick for a gamepad."
}

case "${1:-}" in
    -i|--install)
        "${python_exe}" -m pip install -e "${rsl_rl_path}"
        "${python_exe}" -m pip install --no-deps -e "${locomotion_rl_lab_path}"
        "${python_exe}" -m pip install --no-deps -e "${go1_rl_ctsmoe_path}"
        ensure_optional_dependencies video
        "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/fetch_go1_assets.py"
        "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/generate_vscode_settings.py"
        ;;
    --fetch-go1-assets)
        shift
        exec "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/fetch_go1_assets.py" "$@"
        ;;
    -g|--generate-vscode-settings)
        shift
        "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/generate_vscode_settings.py" "$@"
        ;;
    -l|--list)
        shift
        "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/utils/list_envs.py" "$@"
        ;;
    -t|--train)
        shift
        configure_cuda_library_path
        # Let the trainer own the process and its exit status for the full run.
        exec "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/rsl_rl/train.py" "$@"
        ;;
    --train-distributed)
        shift
        if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
            echo "--train-distributed requires CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=4,5 ./go1_rl_ctsmoe.sh --train-distributed ..." >&2
            exit 2
        fi
        configure_cuda_library_path
        nproc_per_node="$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")"
        exec "${python_exe}" -m torch.distributed.run \
            --standalone --nnodes 1 --nproc_per_node "${nproc_per_node}" --max-restarts 0 \
            "${GO1_RL_CTSMOE_PATH}/scripts/rsl_rl/train.py" --distributed "$@"
        ;;
    -p|--play)
        shift
        configure_cuda_library_path
        "${python_exe}" "${GO1_RL_CTSMOE_PATH}/scripts/rsl_rl/play.py" "$@"
        ;;
    --deploy-mujoco)
        shift
        ensure_optional_dependencies mujoco
        exec "${python_exe}" -X faulthandler "${GO1_RL_CTSMOE_PATH}/deploy/deploy_mujoco/deploy.py" "$@"
        ;;
    -h|--help|"")
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
