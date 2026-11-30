#!/usr/bin/env python3
"""Check a path-only TMAX runtime in the LUMI image (CPU only; a login node is enough).

  singularity exec -B /pfs,/scratch $SIF env PYTHONPATH=$CONTROL/src:$TMAX:$OVERLAY:$OLMO/src \\
      /opt/venv/bin/python scripts/check_lumi_runtime.py

With every Stage-5 and RLAIF patch flag set (the script re-executes itself with them), it imports TMAX's entry
point ``open_instruct.grpo_fast`` and checks: the control plane's sitecustomize is the one loaded; Ray and its
binaries; the hooks (hierarchical transfer and ROCm visibility on LLMRayActor, CPU Adam in deepspeed, every
oellm-rlvr verifier registered as a direct VerifierFunction subclass, so build_all_verifiers instantiates it);
the verifiers' runtime needs (lingua, antlr4 4.11 for sympy's LaTeX parser, NLTK punkt_tab). Exits 1 on any failure.
"""
from __future__ import annotations

import json
import os
import sys

FLAGS = {
    "OELLM_PATCH_MCP_STREAMABLE_HTTP": "1", "OELLM_PATCH_VLLM_WEIGHT_UPDATE": "1",
    "OELLM_PATCH_RAY_ROCM_VISIBILITY": "1", "OELLM_WEIGHT_TRANSFER": "hierarchical",
    "OELLM_PATCH_MATH_EQUIV_THREADS": "1", "OELLM_PATCH_POLICY_CPU_ADAM": "1",
    "OELLM_PATCH_TMAX_MULTILINGUAL_MATH": "1", "OELLM_PATCH_REQUIRE_THINK_CLOSE": "1",
    "OELLM_PATCH_DIRECT_MODE_VERIFIERS": "1", "OELLM_PATCH_TOOL_CALL_VERIFIER": "1",
    "OELLM_PATCH_EU_TASK_VERIFIERS": "1", "OELLM_PATCH_WIKI_SEARCH_TOOL": "1",
    "OELLM_PATCH_OELLM_HERMES_PARSER": "1", "OELLM_PATCH_REWARD_MODEL_VERIFIER": "1",
    "OELLM_MAX_RESULT_AGE_STEPS": "32", "OELLM_PATCH_CHUNKED_LOGPROBS": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True", "VLLM_NO_USAGE_STATS": "1", "HF_HUB_OFFLINE": "1",
}
VERIFIERS = ["MultilingualMathVerifier", "DirectMathVerifier", "DirectLetterVerifier", "DirectMathShapedVerifier",
             "DirectIFEvalVerifier", "ThinkIFEvalVerifier", "ToolCallVerifier", "EUQAVerifier", "EUDocVerifier",
             "RewardModelVerifier"]


def main() -> int:
    if os.environ.get("_OELLM_RUNTIME_CHECK") != "1":     # sitecustomize reads the flags at interpreter start
        os.environ.update(FLAGS, _OELLM_RUNTIME_CHECK="1")
        os.execv(sys.executable, [sys.executable, *sys.argv])
    results: dict[str, object] = {}
    failures: list[str] = []

    def check(name, fn):
        try:
            value = fn()
            results[name] = value if value is not None else "ok"
        except Exception as error:   # report every failure, not just the first
            results[name] = f"FAILED: {error!r}"
            failures.append(name)

    import sitecustomize

    check("sitecustomize", lambda: sitecustomize.__file__ if sitecustomize.__file__.endswith(
        os.path.join("src", "sitecustomize.py")) else (_ for _ in ()).throw(RuntimeError(sitecustomize.__file__)))

    def ray_check():
        import ray

        root = os.path.dirname(ray.__file__)
        for binary in ("core/src/ray/raylet/raylet", "core/src/ray/gcs/gcs_server"):
            if not os.access(os.path.join(root, binary), os.X_OK):
                raise RuntimeError(f"{binary} is not executable")
        from ray.scripts.scripts import main as _  # noqa: F401  (scripts/ray_module.sh)
        return ray.__version__

    check("ray", ray_check)
    check("grpo_fast", lambda: __import__("open_instruct.grpo_fast", fromlist=["main"]).__file__)

    def hooks():
        import deepspeed
        from open_instruct import data_loader, ground_truth_utils, grpo_utils, vllm_utils

        actor = vllm_utils.LLMRayActor
        assert getattr(actor, "_oellm_hierarchical_endpoints", False), "hierarchical endpoints hook"
        assert getattr(data_loader, "_oellm_result_age_limit", None) == 32, "stale-result limit hook"
        assert getattr(grpo_utils, "_oellm_chunked_logprobs", False), "chunked log-probability hook"
        assert getattr(actor._setup_gpu_visibility, "_oellm_rocm_visibility", False), "ROCm visibility hook"
        assert getattr(deepspeed, "_oellm_cpu_adam_offload", False), "CPU Adam hook"
        direct = {cls.__name__ for cls in ground_truth_utils.VerifierFunction.__subclasses__()}
        missing = [name for name in VERIFIERS if name not in direct]
        assert not missing, f"verifiers not registered: {missing}"
        return sorted(direct & set(VERIFIERS))

    check("hooks", hooks)
    check("lingua", lambda: __import__("lingua").__name__)

    def latex():
        from sympy.parsing.latex import parse_latex

        return str(parse_latex(r"\frac{1}{2}"))

    check("antlr4_latex", latex)

    def punkt():
        import nltk

        found = nltk.data.find("tokenizers/punkt_tab").path
        # NLTK also searches ~/nltk_data: a copy there must not stand in for the runtime's own
        wanted = [os.path.realpath(p) for p in os.environ.get("NLTK_DATA", "").split(os.pathsep) if p]
        if wanted and not any(os.path.realpath(found).startswith(p + os.sep) for p in wanted):
            raise RuntimeError(f"punkt_tab found at {found}, outside NLTK_DATA")
        return found

    check("nltk_punkt_tab", punkt)
    print(json.dumps(results, indent=1, default=str))
    if failures:
        print(f"runtime check failed: {', '.join(failures)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
