#!/usr/bin/env python3
"""Serve a learned reward model for RLAIF (oellm_rlvr.reward_model) with vLLM's pooling runner.

  HIP_VISIBLE_DEVICES=0,1 python scripts/reward_model_server.py --rm /path/to/served-rm --tp 2 --port 8100 \
      --registry $RUN/reward_servers --token-file $RUN/secrets/rm_token

Runs in a container with vLLM >= 0.26 (LUMI: the LAIFS lumi-multitorch image of 2026-10-28 or newer), not in the
training venv. The rendered Slurm job starts one server per tensor-parallel group on the reward-model nodes; the
reward_model verifier finds them through --registry (see docs/rlaif.md).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")   # before vLLM is imported (oellm_rlvr.reward_model)
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rm", required=True, help="served RM directory (config, renamed weights, reward_model.json)")
    ap.add_argument("--tp", type=int, default=2, help="tensor-parallel size (GPUs per server)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--registry", default=None, help="directory where the server announces itself when ready")
    ap.add_argument("--token-file", default=None, help="require this bearer token on /score")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched-tokens", type=int, default=32768)
    ap.add_argument("--item-timeout", type=float, default=900.0)
    ap.add_argument("--eager", action="store_true")
    args = ap.parse_args()

    import uvicorn

    from oellm_rlvr.reward_model import create_app

    app = create_app(args.rm, tensor_parallel_size=args.tp, port=args.port, registry=args.registry,
                     token_file=args.token_file, gpu_memory_utilization=args.gpu_memory_utilization,
                     max_num_seqs=args.max_num_seqs, max_batched_tokens=args.max_batched_tokens,
                     enforce_eager=args.eager, item_timeout=args.item_timeout)
    try:   # uvicorn handles SIGINT/SIGTERM; the app's lifespan exit withdraws the registry file
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_keep_alive=600)
    finally:
        app.state.withdraw()


if __name__ == "__main__":
    main()
