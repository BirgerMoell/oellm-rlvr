#!/usr/bin/env bash
# Ray's command-line interface for a path-only Ray (unpacked on PYTHONPATH, so there is no `ray` console script):
# runs the `ray` entry point (ray.scripts.scripts:main) with $PYTHON_BIN. Use as backend.ray_bin.
exec "${PYTHON_BIN:?PYTHON_BIN must be set}" -c \
  'import sys; from ray.scripts.scripts import main; sys.argv[0] = "ray"; sys.exit(main())' "$@"
