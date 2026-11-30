#!/usr/bin/env bash
# Path-only TMAX runtime for LUMI (docs/lumi.md, section 2): the packages TMAX needs beyond the LAIFS image, unpacked
# (not installed: no pip, venv or site-packages change) for the image's own python, and the TMAX and OLMo-core
# sources at their pins. Run once on a login node (it downloads); compute nodes are offline.
#
#   source lumi.env && bash scripts/build_lumi_runtime.sh
#
# Creates, under RUNTIME (default $OELLM_SCRATCH/oellm-rl/runtime):
#   tmax-overlay/   16 packages from PyPI, every file checked against its sha256; Ray 2.54.0 (the version qualified
#                   on LUMI in Phase A) and lingua 2.2.0 (multilingual_math) are compiled cp312 wheels, the rest
#                   pure Python. The set is the import closure of open_instruct.grpo_fast with every Stage-5 and
#                   RLAIF patch flag, found empirically in the 2026-08-07/11-23 images (docs/lumi.md).
#   olmo-core/      allenai/OLMo-core at TMAX's uv.lock pin, used from src/
#   nltk_data/      punkt and punkt_tab (ifeval verifiers; set NLTK_DATA to it)
# and, at TMAX_ROOT (default $OELLM_SCRATCH/oellm-rl/tmax-reproduction), OpenEuroLLM/tmax-reproduction at 3f80d37.
# Then scripts/check_lumi_runtime.py proves the closure in the image. Configs point at the result with
#   platform.python_path: ["${OELLM_SCRATCH}/oellm-rl/runtime/tmax-overlay", "${OELLM_SCRATCH}/oellm-rl/runtime/olmo-core/src"]
#   backend.python: /opt/venv/bin/python   backend.ray_bin: scripts/ray_module.sh
# The image's own packages (torch, vLLM, DeepSpeed with the prebuilt cpu_adam op, transformers, mcp, NLTK data,
# fastapi, ...) are used as they are. Not needed: liger-kernel, flash-linear-attention, hf-transfer, nvitop.
set -euo pipefail
: "${OELLM_SCRATCH:?source lumi.env first}"
CONTROL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
RUNTIME=${RUNTIME:-$OELLM_SCRATCH/oellm-rl/runtime}
TMAX_ROOT=${TMAX_ROOT:-$OELLM_SCRATCH/oellm-rl/tmax-reproduction}
SIF=${SIF:-/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20261123_101228/lumi-multitorch-full-u24r70f21m50t210-20261123_101228.sif}
TMAX_COMMIT=3f80d37042402b8363f39c9535723b0d4cb8de54
OLMO_COMMIT=002958a8f15afe5c729affdb12f4c4b12c2f26ad
PYPI=https://files.pythonhosted.org/packages
FILES=(  # <path under $PYPI> <sha256>
  "9e/b9/cc5ea8460c3dc602e6b7198277a7c59ba2b8929374ab22efa8df9f3deac8/ray-2.54.0-cp312-cp312-manylinux2014_x86_64.whl a972afd5aa3dda99d0b2f369b5f62e5dd95865ab7d37bf2e0a0e0d2cfbd9b325"
  "44/a0/7322a0c50db8f82836ef40b14986dfcfad17bd837bfa5782562fec143bf0/lingua_language_detector-2.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl 63d99c7570ba09525f1702e4e4b2362f8f1f7e0a0fba93a3a53d3f322e00659d"
  "7b/db/ccb08109c7056b0670384fc5042be5eacd1391eb12485188e92ca97ced21/cached_path-1.8.10-py3-none-any.whl a7a80c4a77859e40080ed3450bc1ca5434a74fc51566361677a75fd2f5b8fea8"
  "e3/23/be6c3fbb6426a4c16aebf138e6ac5aeefe997fef052fb4448c7771c5f1fd/dataclass_extensions-0.5.0-py3-none-any.whl 68779b60aff8a3c3ab3d556b00b41e5b6ce19241e7b4d29a779494d4686d1d82"
  "a1/8d/84c67a7245e018111d1bcd0e253b37df813ac5d4404716dff43d76dd923e/bettermap-1.3.1-py3-none-any.whl eaf5190cb3f1eadafdbbfef30f0379f9a80a2be93085c5acdfb55e37344305a6"
  "04/31/b2c7077837404c694c47ee955ff6436917b0693e9741339e057d8e83dd48/beaker_py-2.7.2-py3-none-any.whl 5c07799f208c68cf7c880d670fbfa69c794eca1c34f01b9c7f61289cce592c1b"
  "df/73/b6e24bd22e6720ca8ee9a85a0c4a2971af8497d8f3193fa05390cbd46e09/backoff-2.2.1-py3-none-any.whl 63579f9a0628e06278f7e47b7d7d5b6ce20dc65c5e96a6f3ca99a6adca0396e8"
  "d0/68/f436601dd9e6990703a61f016af20b9cab153f16eef57414c35159a13c4f/immutabledict-1.2.0-py3-none-any.whl 9ba015dc189af8aac5921248af18a06d76a1d026e362f917a8e9ee29e8de5133"
  "0e/72/a3add0e4eec4eb9e2569554f7c70f4a3c27712f40e3284d483e88094cc0e/langdetect-1.0.9.tar.gz cbc1fef89f8d062739774bd51eda3da3274006b3661d199c2655f6b3f6d605a0"
  "db/43/e10905870d42e927de3b095a9248f2764156c7eb45ec172d72be35cd2bb4/litellm-1.75.0-py3-none-any.whl 1657472f37d291b366050dd2035e3640eebd96142d6fa0f935ceb290a0e1d5ad"
  "f8/f5/aafa43138589bfd5d369a8d02ea365aae9d6fe55ac0b3894368d6d69bd03/openenv_core-0.3.0-py3-none-any.whl 859e875c9d5211b157c30fb9abc681606fcf0bf1b6ffcdf404678992823a1df0"
  "5d/9d/0d02a91cc908e70c18d210ab7cb6ddd213506cb97b1a17ceb55d8e2ad16b/fastmcp_slim-4.0.8-py3-none-any.whl 1411cec585b2024309d5e01780c91a16ff4e2e070a5c0a8ede653af90d3ac3fb"
  "9a/46/12871550fb0613d149144bb9d41f22680d5f46717bc45a76eb5798c20c3f/py_key_value_aio-0.4.6-py3-none-any.whl 820b30c7959fc738ea3d00160cdb10cd258f51e38737b2add530defeea1ded77"
  "71/cc/18245721fa7747065ab478316c7fea7c74777d07f37ae60db2e84f8172e8/beartype-0.22.9-py3-none-any.whl d16c9bbc61ea14637596c5f6fbff2ee99cbe3573e46a716401734ef50c3060c2"
  "8a/0e/97c33bf5009bdbac74fd2beace167cab3f978feb69cc36f1ef79360d6c4e/exceptiongroup-1.3.1-py3-none-any.whl a7a39a3bd276781e98394987d3a5701d0c4edffb633bb7a5144577f82c773598"
  "37/f3/2cab1ffe441ffcc4605bf638f524fed86db6699a25d04bbecb5bfdde372b/antlr4_python3_runtime-4.11.0-py3-none-any.whl f523f91387283045f129c343b363a8dda3a07eea62721b8eda95f2d8b817b656"
)
overlay=$RUNTIME/tmax-overlay
test -r "$SIF"
if [[ -e "$overlay" ]]; then echo "$overlay exists; remove it to rebuild" >&2; exit 1; fi
mkdir -p "$RUNTIME/downloads" "$overlay"
for entry in "${FILES[@]}"; do
  read -r path sha <<< "$entry"
  file=$RUNTIME/downloads/$(basename "$path")
  [[ -s "$file" ]] || curl -sSfL -o "$file" "$PYPI/$path"
  echo "$sha  $file" | sha256sum -c --quiet
  case "$file" in
    *.whl) unzip -q -o "$file" -d "$overlay" ;;          # unzip keeps the exec bits of Ray's binaries
    */langdetect-1.0.9.tar.gz)                            # sdist only; pure Python
      tar -xzf "$file" -C "$RUNTIME/downloads"
      cp -r "$RUNTIME/downloads/langdetect-1.0.9/langdetect" "$overlay/" ;;
    *) echo "unexpected file $file" >&2; exit 1 ;;
  esac
done
for binary in ray/core/src/ray/raylet/raylet ray/core/src/ray/gcs/gcs_server; do
  [[ -x "$overlay/$binary" ]] || { echo "missing or not executable: $binary" >&2; exit 1; }
done
# A sitecustomize.py here would shadow the control plane's (which installs every OELLM_PATCH_* hook).
if [[ -e "$overlay/sitecustomize.py" ]]; then echo "$overlay/sitecustomize.py must not exist" >&2; exit 1; fi

if [[ ! -d "$RUNTIME/olmo-core/.git" ]]; then git clone -q https://github.com/allenai/OLMo-core.git "$RUNTIME/olmo-core"; fi
git -C "$RUNTIME/olmo-core" checkout -q "$OLMO_COMMIT"
if [[ ! -d "$TMAX_ROOT/.git" ]]; then git clone -q https://github.com/OpenEuroLLM/tmax-reproduction.git "$TMAX_ROOT"; fi
git -C "$TMAX_ROOT" checkout -q "$TMAX_COMMIT"
[[ "$(git -C "$TMAX_ROOT" rev-parse HEAD)" == "$TMAX_COMMIT" ]] || { echo "TMAX is not at $TMAX_COMMIT" >&2; exit 2; }

# NLTK sentence data for the ifeval verifiers (the image has none): NLTK's own downloader, which checks each
# archive against its index. Configs with ifeval rows set NLTK_DATA to this directory. NLTK >= 3.10 writes only
# inside its data paths (nltk/pathsec.py), so the download runs with NLTK_DATA set to the target; the downloader
# exits 0 when a download fails, so the result is checked.
nltk_dir=$RUNTIME/nltk_data
singularity exec -B /pfs,/scratch,/project,/flash "$SIF" env NLTK_DATA="$nltk_dir" \
  python -m nltk.downloader -q -d "$nltk_dir" punkt punkt_tab
for package in punkt punkt_tab; do
  [[ -d "$nltk_dir/tokenizers/$package" ]] || { echo "NLTK $package was not downloaded to $nltk_dir" >&2; exit 1; }
done

# Byte-compile once: otherwise the first job's many processes all write __pycache__ onto Lustre.
singularity exec -B /pfs,/scratch,/project,/flash "$SIF" python -m compileall -q -j 8 \
  "$overlay" "$RUNTIME/olmo-core/src" "$TMAX_ROOT/open_instruct" >/dev/null
chmod -R go-w "$RUNTIME" "$TMAX_ROOT"
singularity exec -B /pfs,/scratch,/project,/flash "$SIF" env PYTHONNOUSERSITE=1 NLTK_DATA="$RUNTIME/nltk_data" \
  PYTHONPATH="$CONTROL_ROOT/src:$TMAX_ROOT:$overlay:$RUNTIME/olmo-core/src" \
  /opt/venv/bin/python "$CONTROL_ROOT/scripts/check_lumi_runtime.py"
echo "runtime ready: $overlay and $RUNTIME/olmo-core/src (TMAX at $TMAX_ROOT)"
