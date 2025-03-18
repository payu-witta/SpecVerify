#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
SV_ENV_ROOT="${SV_ENV_ROOT:-$HOME/specverify-env}"
SV_CACHE_ROOT="${SV_CACHE_ROOT:-$HOME/.cache/specverify}"

mkdir -p "$SV_ENV_ROOT" "$SV_CACHE_ROOT/uv" "$SV_CACHE_ROOT/hf" "$SV_CACHE_ROOT/pip" "$SV_CACHE_ROOT/micromamba"
export UV_CACHE_DIR="$SV_CACHE_ROOT/uv"
export UV_LINK_MODE="copy"
export PIP_CACHE_DIR="$SV_CACHE_ROOT/pip"
export HF_HOME="$SV_CACHE_ROOT/hf"
export MAMBA_PKGS_DIRS="$SV_CACHE_ROOT/micromamba/pkgs"
export PATH="$HOME/.local/bin:$PATH"

MM_BIN="$SV_ENV_ROOT/bin/micromamba"
if [ ! -x "$MM_BIN" ]; then
    mkdir -p "$SV_ENV_ROOT/bin"
    curl -fsSL "https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64" -o "$MM_BIN"
    chmod +x "$MM_BIN"
fi

CUDA_PREFIX="$SV_ENV_ROOT/cuda124"
if [ ! -f "$CUDA_PREFIX/lib/libcudart_static.a" ] && [ ! -f "$CUDA_PREFIX/targets/x86_64-linux/lib/libcudart_static.a" ]; then
    rm -rf "$CUDA_PREFIX"
    "$MM_BIN" create -y -p "$CUDA_PREFIX" \
        -c nvidia/label/cuda-12.4.1 --override-channels \
        cuda-nvcc=12.4.131 cuda-cudart=12.4.127 cuda-cudart-dev=12.4.127 \
        cuda-cudart-static=12.4.127 cuda-cccl=12.4.127 cuda-nvtx=12.4.127
fi

VENV_DIR="$SV_ENV_ROOT/venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    uv venv --python /usr/bin/python3.12 "$VENV_DIR"
fi

PYDEV_INC=""
PYDEV_MULTIARCH_INC=""
if [ ! -f /usr/include/python3.12/Python.h ]; then
    PYDEV_DIR="$SV_ENV_ROOT/py312-dev"
    if [ ! -f "$PYDEV_DIR/usr/include/python3.12/Python.h" ]; then
        mkdir -p "$PYDEV_DIR"
        TMP_DEB="$(mktemp -d)"
        (cd "$TMP_DEB" && apt-get download libpython3.12-dev=3.12.3-1 && dpkg-deb -x libpython3.12-dev_3.12.3-1_*.deb "$PYDEV_DIR")
        rm -rf "$TMP_DEB"
    fi
    PYDEV_INC="$PYDEV_DIR/usr/include/python3.12"
    PYDEV_MULTIARCH_INC="$PYDEV_DIR/usr/include"
fi

uv pip install --python "$VENV_DIR/bin/python" \
    --index-url https://download.pytorch.org/whl/cu124 \
    --extra-index-url https://pypi.org/simple \
    --exclude-newer "2025-02-28T23:59:59Z" \
    --index-strategy unsafe-best-match \
    "torch==2.6.0+cu124"

uv pip install --python "$VENV_DIR/bin/python" \
    --exclude-newer "2025-02-28T23:59:59Z" \
    -r "$REPO_ROOT/env/requirements-pinned.txt"

uv pip install --python "$VENV_DIR/bin/python" \
    --no-deps \
    --find-links https://flashinfer.ai/whl/cu124/torch2.6/flashinfer-python/ \
    "flashinfer-python==0.2.2.post1" || true

uv pip freeze --python "$VENV_DIR/bin/python" > "$SV_ENV_ROOT/freeze.txt"

cat > "$SV_ENV_ROOT/activate.sh" <<EOF
export CUDA_HOME="$CUDA_PREFIX"
export CUDA_PATH="$CUDA_PREFIX"
export CUDACXX="$CUDA_PREFIX/bin/nvcc"
export CUDAHOSTCXX="/usr/bin/g++"
export PATH="$CUDA_PREFIX/bin:$VENV_DIR/bin:\$PATH"
export LD_LIBRARY_PATH="$CUDA_PREFIX/lib:$CUDA_PREFIX/targets/x86_64-linux/lib:\${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_PREFIX/lib:$CUDA_PREFIX/targets/x86_64-linux/lib:\${LIBRARY_PATH:-}"
export CPATH="$CUDA_PREFIX/include:$CUDA_PREFIX/targets/x86_64-linux/include:${PYDEV_MULTIARCH_INC:+$PYDEV_MULTIARCH_INC:}\${CPATH:-}"
${PYDEV_INC:+export PYTHON3_INCLUDE_DIR="$PYDEV_INC"}
${PYDEV_MULTIARCH_INC:+export PYTHON3_MULTIARCH_INCLUDE_DIR="$PYDEV_MULTIARCH_INC"}
export HF_HOME="$SV_CACHE_ROOT/hf"
export UV_CACHE_DIR="$SV_CACHE_ROOT/uv"
export UV_LINK_MODE="copy"
export PYTHONPATH="$REPO_ROOT/python:\${PYTHONPATH:-}"
EOF

source "$SV_ENV_ROOT/activate.sh"
nvcc --version
python -c "import torch, transformers, numpy, scipy, pybind11; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
python -c "import flashinfer; print('flashinfer:', flashinfer.__version__)" || echo "flashinfer not available"
du -sh "$SV_ENV_ROOT"
