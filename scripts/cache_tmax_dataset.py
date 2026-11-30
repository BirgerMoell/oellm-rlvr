#!/usr/bin/env python3
"""Build TMAX's tokenized-dataset cache for a run config on a login node, so the GPU job does not have to.

TMAX tokenizes and filters the whole training pool before it starts any engine, and caches the result under
``<backend repo>/local_dataset_cache/<hash>``. The hash covers the dataset arguments and the tokenizer config. A
GPU job that finds the entry loads it in seconds; otherwise all of its GPUs wait. For the 126,859-prompt RLAIF
pool that wait was 27 minutes (job 24015478). This script runs the job's own TMAX command line
(``build_backend_argv``, so the hash is the same) with ``--cache_dataset_only``. TMAX then returns right after
``setup_datasets``. Run it in the image the job uses, from the control repository, after ``source lumi.env``:

  singularity exec -B /pfs,/scratch,/project,/flash $SIF env PYTHONNOUSERSITE=1 PYTHONPATH=$PWD/src \\
      /opt/venv/bin/python scripts/cache_tmax_dataset.py --config CONFIG [--cpus 24]

Differences from the job: the model and tokenizer are read from ``model.local_path`` (the job reads its node-local
copy of it; the tokenizer path, which is part of the hash, is ``model.local_path`` in both), there is no
tracking, and ``--cpus`` caps the tokenizer processes (TMAX otherwise starts one per hardware thread). TMAX
starts a local Ray instance on the way (``ray.init()``), which ends with the process. This script makes it small:
- 2 CPUs: with the 256 it detects, Ray starts a worker per CPU, which overran the login node's per-user limit
  of 4,096 threads;
- no dashboard, and the loopback address;
- a 2 GB object store: the default, up to 200 GB, exceeds the login node's per-process virtual memory limit, and
  the raylet then fails to start;
- temporary files in a short directory under ``$XDG_RUNTIME_DIR``, for Ray's socket-path limit, removed at the
  end.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from oellm_rlvr.backend import build_backend_argv
from oellm_rlvr.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--cpus", type=int, default=24, help="tokenizer processes (default 24)")
    args = ap.parse_args()
    config = load_config(args.config)
    if config.backend.kind != "tmax" or not config.model.local_path:
        raise SystemExit("needs a tmax backend and model.local_path")
    argv = [a for a in build_backend_argv(config) if a != "--with_tracking"] + ["--cache_dataset_only", "true"]
    launcher = ["-u", "-m", "oellm_rlvr.tmax_launcher"]
    if argv[1:4] != launcher:
        raise SystemExit(f"unexpected backend command {argv[:5]}")
    # the job's own launcher, with TMAX's ray.init() made small (see above)
    small_ray = (
        "import functools, runpy, ray\n"
        "ray.init = functools.partial(ray.init, num_cpus=2, include_dashboard=False, _node_ip_address='127.0.0.1',"
        " object_store_memory=2 * 10**9)\n"
        "runpy.run_module('oellm_rlvr.tmax_launcher', run_name='__main__', alter_sys=True)\n"
    )
    argv = [argv[0], "-u", "-c", small_ray, *argv[4:]]
    control = Path(__file__).resolve().parents[1]
    backend = Path(config.backend.repo_path)
    site = "/opt/venv/lib/python3.12/site-packages"
    runtime = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    ray_tmp = tempfile.mkdtemp(prefix="rt", dir=runtime)
    env = dict(os.environ)
    env.update({key: str(value) for key, value in config.environment.items()})
    env.update({
        "PYTHONPATH": ":".join([str(control / "src"), str(backend), *config.platform.python_path, site]),
        "OELLM_MODEL_ID": config.model.name_or_path,
        "OELLM_MODEL_PATH": config.model.local_path,
        "OELLM_WEIGHT_TRANSFER": config.rollout.weight_transfer,
        "BEAKER_ASSIGNED_CPU_COUNT": str(args.cpus),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
        "RAY_USAGE_STATS_ENABLED": "0",
        "RAY_TMPDIR": ray_tmp,
        "RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES": str(2 * 10**9),
        "WANDB_MODE": "disabled",
    })
    print("cache directory:", backend / "local_dataset_cache", file=sys.stderr, flush=True)
    try:
        # TMAX's default cache directory is relative to its checkout, as in run-backend
        return subprocess.run(argv, env=env, cwd=backend, check=False).returncode
    finally:
        shutil.rmtree(ray_tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
