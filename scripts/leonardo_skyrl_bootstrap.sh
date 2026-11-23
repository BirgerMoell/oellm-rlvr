#!/usr/bin/env bash
# Install SkyRL (FSDP backend, vLLM) + the Harbor apptainer fork into one venv on Leonardo. Run on a LOGIN node (internet).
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
# flash-attn is skipped (no wheel for this torch; the training job sets flash_attn=false). Megatron is not installed: FSDP backend first.
# vllm-router ships only a manylinux_2_35 wheel; Leonardo login/compute glibc is 2.28, so resolve the extra, drop the router, install the rest.
uv pip compile "$SKYRL_ROOT/pyproject.toml" --extra fsdp --python "$VENV/bin/python" -o "$VENV/fsdp-requirements.txt" 2>&1 | tail -5
grep -v -i -E '^(vllm-router|flash-attn)' "$VENV/fsdp-requirements.txt" > "$VENV/fsdp-requirements.nofa.txt"
# the flashinfer cu128 wheels (+cu128 local versions) are not on PyPI
uv pip install --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://flashinfer.ai/whl/cu128 --extra-index-url https://wheels.vllm.ai/0.23.0/cu129 --index-strategy unsafe-best-match -r "$VENV/fsdp-requirements.nofa.txt" 2>&1 | tail -20
uv pip install --python "$VENV/bin/python" --no-deps -e "$SKYRL_ROOT"
uv pip install --python "$VENV/bin/python" --no-deps -e "$HARBOR_ROOT"
uv pip install --python "$VENV/bin/python" -e "${CONTROL_ROOT:-$PWD}[data,math]" --no-deps
"$VENV/bin/python" - <<'PY'
import importlib
for m in ["torch", "vllm", "ray", "transformers", "skyrl", "harbor", "litellm"]:
    try:
        x = importlib.import_module(m); print(m, getattr(x, "__version__", "ok"))
    except Exception as e:
        print(m, "FAILED", type(e).__name__, str(e)[:120])
PY
