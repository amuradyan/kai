#!/usr/bin/env bash
# Setup of the training machine (Ubuntu 24.04, one NVIDIA B200) for the minimal
# ELF fine-tuning run. Safe to run again and on a machine that was already set
# up by hand: it only adds what is missing and never reinstalls, upgrades or
# downgrades a torch that already sees the GPU.
#
#   bash scripts/minelf/setup_gpu.sh
#
# What it does:
#   1. apt: python3-venv python3-pip qemu-user tmux rsync (only the missing ones)
#   2. a venv at ~/kai-venv (kept if present)
#   3. pip: torch, transformers, safetensors, accelerate, huggingface_hub
#      (each only if it cannot be imported)
#   4. HF_HOME=/dev/shm/hf (RAM-backed: fast, costs no disk, LOST ON REBOOT)
#   5. writes the installed versions to scripts/minelf/requirements-gpu.lock
#   6. self-check: torch, CUDA, GPU, a small GPU computation, qemu-riscv64
#
# Overrides: KAI_VENV (venv path), TORCH_INDEX_URL (wheel index used only when
# torch has to be installed, e.g. https://download.pytorch.org/whl/cu130).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${KAI_VENV:-$HOME/kai-venv}"
HF_CACHE="/dev/shm/hf"
APT_PACKAGES=(python3-venv python3-pip qemu-user tmux rsync)
PIP_PACKAGES=(transformers safetensors accelerate huggingface_hub)   # torch is handled apart
LOCK="$HERE/requirements-gpu.lock"
T0=$SECONDS

step() { printf '\n[setup %4ds] %s\n' "$((SECONDS - T0))" "$*"; }

# ---- 1. system packages ----------------------------------------------------
step "1/6 system packages: ${APT_PACKAGES[*]}"
missing=()
for pkg in "${APT_PACKAGES[@]}"; do
    dpkg -s "$pkg" >/dev/null 2>&1 || missing+=("$pkg")
done
if ((${#missing[@]})); then
    echo "installing: ${missing[*]}"
    sudo apt-get update
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${missing[@]}"
else
    echo "all present"
fi

# ---- 2. virtual environment ------------------------------------------------
step "2/6 virtual environment at $VENV"
if [[ -x "$VENV/bin/python" ]]; then
    echo "exists, kept"
else
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
fi
PY="$VENV/bin/python"
"$PY" --version

# ---- 3. Python packages ----------------------------------------------------
step "3/6 Python packages"
importable() { "$PY" -c "import $1" >/dev/null 2>&1; }

if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    echo "torch $("$PY" -c 'import torch; print(torch.__version__)') already sees the GPU: kept as it is"
elif importable torch; then
    echo "WARNING: torch $("$PY" -c 'import torch; print(torch.__version__)') is installed but does not see the GPU."
    echo "         Not touching it. The self-check below will fail; to replace it by hand:"
    echo "         $PY -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu130"
else
    echo "installing torch (large download, pip shows its own progress)"
    if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
        "$PY" -m pip install torch --index-url "$TORCH_INDEX_URL"
    else
        "$PY" -m pip install torch
    fi
fi
for pkg in "${PIP_PACKAGES[@]}"; do
    if importable "$pkg"; then
        echo "$pkg present, kept"
    else
        echo "installing $pkg"
        "$PY" -m pip install "$pkg"
    fi
done

# ---- 4. Hugging Face cache in RAM -------------------------------------------
step "4/6 Hugging Face cache"
mkdir -p "$HF_CACHE"
export HF_HOME="$HF_CACHE"
if ! grep -q "^export HF_HOME=" "$VENV/bin/activate"; then
    printf '\n# added by setup_gpu.sh\nexport HF_HOME=%s\n' "$HF_CACHE" >>"$VENV/bin/activate"
    echo "added 'export HF_HOME=$HF_CACHE' to $VENV/bin/activate"
fi
echo "HF_HOME=$HF_CACHE"
echo "NOTE: /dev/shm is RAM-backed. Downloaded models there cost RAM, not disk, and are"
echo "      LOST ON REBOOT (they are simply downloaded again, about 16.4 GB for Qwen3-8B)."
df -h /dev/shm "$HOME" | sed 's/^/      /'
if [[ -d "$HF_CACHE/hub" ]]; then
    echo "      models in the cache now:"
    find "$HF_CACHE/hub" -maxdepth 1 -name 'models--*' -exec du -sh {} + | sed 's/^/        /'
fi

# ---- 5. record what is installed ---------------------------------------------
step "5/6 installed versions -> $LOCK"
"$PY" -m pip freeze >"$LOCK"
grep -iE '^(torch|transformers|safetensors|accelerate|huggingface[-_]hub|tokenizers|numpy)==' "$LOCK" || true

# ---- 6. self-check -----------------------------------------------------------
step "6/6 self-check"
"$PY" - "$HERE" <<'PYCHECK'
import shutil
import sys

sys.path.insert(0, sys.argv[1])
problems = []


def version_tuple(text):
    digits = [part for part in text.split("+")[0].split(".")[:3] if part.isdigit()]
    return tuple(int(part) for part in digits)


import torch
import transformers
import safetensors

print(f"python        {sys.version.split()[0]}")
print(f"torch         {torch.__version__} (built for CUDA {torch.version.cuda})")
print(f"transformers  {transformers.__version__}")
print(f"safetensors   {safetensors.__version__}")
for name, have, need in (("torch", torch.__version__, (2, 7)),
                         ("transformers", transformers.__version__, (4, 51)),
                         ("safetensors", safetensors.__version__, (0, 4, 3))):
    if version_tuple(have) < need:
        problems.append(f"{name} {have} is older than the minimum {'.'.join(map(str, need))}")

print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    major, minor = torch.cuda.get_device_capability(0)
    built = [(int(a[3:-1]), int(a[-1])) for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    print(f"GPU           {props.name}, {props.total_memory / 2**20:,.0f} MiB, sm_{major}{minor}")
    print(f"architectures compiled into this torch: {torch.cuda.get_arch_list()}")
    if not any(m == major and n <= minor for m, n in built):     # same generation, not newer
        problems.append(f"this torch build has no kernels for sm_{major}{minor}")
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.ones(512, 512, device="cuda")
            total = float((x @ x).float().sum())
        ok = total == 512.0 ** 3
        print(f"small bf16 matrix product on the GPU: {'ok' if ok else 'WRONG RESULT'}")
        if not ok:
            problems.append("GPU computation returned a wrong result")
    except Exception as e:  # noqa: BLE001
        problems.append(f"GPU computation failed: {e}")
else:
    problems.append("torch does not see the GPU")

import elf

print(f"qemu-riscv64  {shutil.which(elf.QEMU)}")
if elf.qemu_available():
    result = elf.run(elf.build(bytes.fromhex("9308d0051305a00273000000")))
    print(f"minimal ELF 'returns 42' under qemu-riscv64: exit value {result.exit_value}, {result.ms:.0f} ms")
    if result.exit_value != 42:
        problems.append(f"the test program returned {result.exit_value}, not 42")
else:
    problems.append("qemu-riscv64 is not on PATH (apt package qemu-user)")

if problems:
    print("\nSELF-CHECK FAILED:")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
print("\nSELF-CHECK PASSED")
PYCHECK

step "done. Next:  source $VENV/bin/activate  &&  python scripts/minelf/train.py --dry-run"
