#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${UWM_LATENCY_VENV:-${REPO_DIR}/.venv-latency}"
ENV_STAMP="${VENV_DIR}/.uwm-latency-env-v1"
TOOLS_DIR="${REPO_DIR}/.latency-tools"
LOCAL_UV="${TOOLS_DIR}/uv"
PYTHON_BIN=""

export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

python_is_compatible() {
  "$1" -c 'import sys; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 11)))' \
    >/dev/null 2>&1
}

find_compatible_python() {
  local candidate
  if [[ -n "${UWM_LATENCY_PYTHON:-}" ]]; then
    if python_is_compatible "${UWM_LATENCY_PYTHON}"; then
      printf '%s\n' "${UWM_LATENCY_PYTHON}"
      return 0
    fi
    printf 'UWM_LATENCY_PYTHON is not Python 3.10 or 3.11: %s\n' \
      "${UWM_LATENCY_PYTHON}" >&2
    return 1
  fi

  for candidate in python3.10 python3.11 python3; do
    if command -v "${candidate}" >/dev/null 2>&1 \
      && python_is_compatible "$(command -v "${candidate}")"; then
      command -v "${candidate}"
      return 0
    fi
  done
  return 1
}

bootstrap_uv() {
  if [[ "${UWM_LATENCY_AUTO_BOOTSTRAP_UV:-1}" != "1" ]]; then
    return 1
  fi

  local installer
  installer="$(mktemp)"
  mkdir -p "${TOOLS_DIR}"
  printf 'Downloading the official uv installer because Python 3.10/3.11 is unavailable.\n'
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --silent --show-error \
      "https://astral.sh/uv/install.sh" --output "${installer}"
  elif command -v wget >/dev/null 2>&1; then
    wget --quiet "https://astral.sh/uv/install.sh" --output-document="${installer}"
  else
    printf 'Neither curl nor wget is available; cannot bootstrap uv.\n' >&2
    rm -f "${installer}"
    return 1
  fi
  UV_INSTALL_DIR="${TOOLS_DIR}" UV_NO_MODIFY_PATH=1 sh "${installer}"
  rm -f "${installer}"
  [[ -x "${LOCAL_UV}" ]]
}

create_environment() {
  local base_python
  if base_python="$(find_compatible_python)"; then
    printf 'Creating latency environment with %s\n' "${base_python}"
    "${base_python}" -m venv "${VENV_DIR}"
    return
  fi

  if command -v uv >/dev/null 2>&1; then
    printf 'No compatible system Python found; asking uv for Python 3.10.\n'
    uv venv --python 3.10 --seed "${VENV_DIR}"
    return
  fi

  if [[ -x "${LOCAL_UV}" ]] || bootstrap_uv; then
    printf 'Asking the project-local uv for Python 3.10.\n'
    "${LOCAL_UV}" venv --python 3.10 --seed "${VENV_DIR}"
    return
  fi

  if command -v conda >/dev/null 2>&1; then
    printf 'No compatible system Python found; creating a conda Python 3.10 environment.\n'
    conda create --yes --prefix "${VENV_DIR}" python=3.10 pip
    return
  fi

  cat >&2 <<'EOF'
No compatible Python was found and uv could not be bootstrapped.

Install Python 3.10/3.11 (recommended: 3.10), uv, conda, or curl, then rerun:
  ./run_latency.sh

You can also select an interpreter explicitly:
  UWM_LATENCY_PYTHON=/path/to/python3.10 ./run_latency.sh

Set UWM_LATENCY_AUTO_BOOTSTRAP_UV=0 to disable the default project-local uv
bootstrap from https://astral.sh/uv/install.sh.
EOF
  exit 2
}

environment_is_ready() {
  [[ -x "${VENV_DIR}/bin/python" ]] || return 1
  [[ -f "${ENV_STAMP}" ]] || return 1
  "${VENV_DIR}/bin/python" - <<'PY' >/dev/null 2>&1
from importlib.metadata import version

expected = {
    "torch": "2.2.2",
    "torchvision": "0.17.2",
    "diffusers": "0.30.0",
    "einops": "0.7.0",
    "numpy": "1.26.4",
    "timm": "1.0.9",
    "transformers": "4.44.0",
}
raise SystemExit(any(version(name).split("+", 1)[0] != wanted for name, wanted in expected.items()))
PY
}

install_environment() {
  PYTHON_BIN="${VENV_DIR}/bin/python"
  "${PYTHON_BIN}" -m pip install --upgrade \
    "pip==24.3.1" "setuptools==75.1.0" wheel

  local torch_index
  if [[ "$(uname -s)" == "Linux" ]]; then
    torch_index="${UWM_LATENCY_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
    printf 'Installing PyTorch 2.2.2 from %s\n' "${torch_index}"
    "${PYTHON_BIN}" -m pip install \
      --index-url "${torch_index}" \
      "torch==2.2.2" "torchvision==0.17.2"
  else
    printf 'Installing CPU/MPS PyTorch 2.2.2 wheels for local smoke tests.\n'
    "${PYTHON_BIN}" -m pip install "torch==2.2.2" "torchvision==0.17.2"
  fi

  "${PYTHON_BIN}" -m pip install \
    --index-url "https://pypi.org/simple" \
    --requirement "${REPO_DIR}/requirements-latency.txt"
  touch "${ENV_STAMP}"
}

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  create_environment
fi

if [[ "${UWM_LATENCY_REINSTALL:-0}" == "1" ]] || ! environment_is_ready; then
  install_environment
fi

PYTHON_BIN="${VENV_DIR}/bin/python"
printf 'Latency environment ready: %s\n' "${VENV_DIR}"

export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" "${REPO_DIR}/scripts/benchmark_latency.py" "$@"
