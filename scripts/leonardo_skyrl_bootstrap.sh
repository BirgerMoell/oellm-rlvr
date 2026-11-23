#!/usr/bin/env bash
# Install SkyRL (FSDP backend, vLLM) + the Harbor apptainer fork into one venv on Leonardo. Needs internet and ~1 h: submit
# leonardo_skyrl_bootstrap.sbatch (lrd_all_serial); login nodes kill the install.
# The venv is plain files; jobs run it inside the CUDA container (see leonardo_laion_skyrl_train.sbatch).
#   bash scripts/leonardo_skyrl_bootstrap.sh            # logs to $RLVR_ROOT/logs/skyrl-bootstrap.log if run with nohup
set -euo pipefail
source "${OELLM_ENV_SH:-$SCRATCH/oellm-rl/env.sh}"
: "${SKYRL_ROOT:=$RLVR_ROOT/src/SkyRL}"
: "${HARBOR_ROOT:=$RLVR_ROOT/src/harbor-laion}"
: "${VENV:=$RLVR_ROOT/venvs/skyrl-harbor}"
SKYRL_URL=https://github.com/NovaSky-AI/SkyRL.git
SKYRL_COMMIT="${SKYRL_COMMIT:-f5bc3b78dfddfb352870d5d7430cd226e5785838}"   # the pin the LUMI training scripts were qualified on

if [[ ! -d "$SKYRL_ROOT/.git" ]]; then git clone --filter=blob:none "$SKYRL_URL" "$SKYRL_ROOT"; fi
git -C "$SKYRL_ROOT" fetch --depth 1 origin "$SKYRL_COMMIT" || true
git -C "$SKYRL_ROOT" checkout --detach "$SKYRL_COMMIT"
test -d "$HARBOR_ROOT/src/harbor"

[[ -x "$VENV/bin/python" ]] || uv venv --python 3.12 "$VENV"
export UV_LINK_MODE=copy
# Megatron is not installed: FSDP backend first.
# flash-attn and vllm-router are dropped from the resolved set (their pinned wheels are manylinux_2_35; Leonardo glibc is 2.28) and installed
# separately below: a prebuilt flash-attn wheel for torch 2.11/cp312, and vllm-router from PyPI.
uv pip compile "$SKYRL_ROOT/pyproject.toml" --extra fsdp --python "$VENV/bin/python" -o "$VENV/fsdp-requirements.txt" 2>&1 | tail -5
grep -v -i -E '^(vllm-router|flash-attn)' "$VENV/fsdp-requirements.txt" > "$VENV/fsdp-requirements.nofa.txt"
# the flashinfer cu128 wheels (+cu128 local versions) are not on PyPI
uv pip install --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://flashinfer.ai/whl/cu128 --extra-index-url https://wheels.vllm.ai/0.23.0/cu129 --index-strategy unsafe-best-match -r "$VENV/fsdp-requirements.nofa.txt" 2>&1 | tail -20
PY="$VENV/bin/python"
FLASH_ATTN_WHEEL="${FLASH_ATTN_WHEEL:-https://github.com/erictang000/flash-attention/releases/download/v2.8.3-torch2.11-clean/flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl}"
# SkyRL imports flash_attn and vllm_router unconditionally, even with flash_attn=false
uv pip install --python "$PY" --no-deps "$FLASH_ATTN_WHEEL"
uv pip install --python "$PY" --no-deps "vllm-router==${VLLM_ROUTER_VERSION:-0.1.14}"
uv pip install --python "$PY" --no-deps -e "$SKYRL_ROOT"
# Harbor and oellm-rlvr bring litellm and friends. Pin everything already installed (so torch/vllm do not move), except websockets:
# supabase (a Harbor dependency) conflicts with the websockets pin in the SkyRL set.
uv pip freeze --python "$PY" | grep -v -i -E '^(websockets|-e |flash.attn|vllm.router|skyrl)' > "$VENV/constraints.txt"
uv pip install --python "$PY" -c "$VENV/constraints.txt" -e "$HARBOR_ROOT"
uv pip install --python "$PY" -c "$VENV/constraints.txt" -e "${CONTROL_ROOT:-$PWD}[data,math]"
"$VENV/bin/python" - <<'PY'
import importlib
for m in ["torch", "vllm", "ray", "transformers", "skyrl", "harbor", "litellm", "flash_attn", "vllm_router"]:
    try:
        x = importlib.import_module(m); print(m, getattr(x, "__version__", "ok"))
    except Exception as e:
        print(m, "FAILED", type(e).__name__, str(e)[:120])
PY
