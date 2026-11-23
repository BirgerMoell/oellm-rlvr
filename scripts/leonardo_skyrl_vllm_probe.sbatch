#!/bin/bash
# Does the skyrl-harbor venv's vLLM start on a Leonardo A100 (inside the CUDA container)? Prints the engine's own log.
#   source leonardo.env; MODEL=<dir> sbatch --qos=boost_qos_dbg scripts/leonardo_skyrl_vllm_probe.sbatch
#SBATCH --job-name=skyrl-vllm-probe
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%j.%x.out
set -uo pipefail
: "${OELLM_SCRATCH:?}" "${MODEL:?}"
ROOT=$OELLM_SCRATCH/oellm-rl; TPY=$ROOT/venvs/skyrl-harbor/bin/python
C=/leonardo_work/OELLM_prod2026/container_images/post-training-25.10-transformers-olmo3-patch.sif
singularity exec --nv -B /leonardo_work,/leonardo_scratch "$C" env HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=DEBUG \
  "$TPY" -c "
import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())
from vllm import LLM, SamplingParams
llm=LLM('$MODEL',max_model_len=4096,gpu_memory_utilization=0.5)
print(llm.generate(['Hello'],SamplingParams(max_tokens=16))[0].outputs[0].text)
" 2>&1 | tail -80
