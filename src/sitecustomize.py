from __future__ import annotations

import os

from oellm_rlvr.compat import install_post_import_patch

if os.environ.get("OELLM_PATCH_MCP_STREAMABLE_HTTP") == "1":
    from oellm_rlvr.compat import patch_mcp_streamable_http_module

    install_post_import_patch(
        "mcp.client.streamable_http",
        patch_mcp_streamable_http_module,
    )

if os.environ.get("OELLM_PATCH_VLLM_MAMBA_ENUM") == "1":
    from oellm_rlvr.compat import patch_vllm_mamba_module

    install_post_import_patch(
        "vllm.v1.attention.backends.registry",
        patch_vllm_mamba_module,
    )

if os.environ.get("OELLM_PATCH_VLLM_QWEN35_TEXT") == "1":
    from oellm_rlvr.compat import patch_vllm_qwen35_text_registry

    install_post_import_patch(
        "vllm.model_executor.models.registry",
        patch_vllm_qwen35_text_registry,
    )

if os.environ.get("OELLM_PATCH_VLLM_WEIGHT_UPDATE") == "1":
    from oellm_rlvr.compat import patch_vllm_weight_module

    install_post_import_patch(
        "vllm.v1.engine.async_llm",
        patch_vllm_weight_module,
    )

if os.environ.get("OELLM_PATCH_MATH_EQUIV_THREADS") == "1":
    from oellm_rlvr.compat import patch_math_equivalence_module

    install_post_import_patch(
        "open_instruct.math_utils",
        patch_math_equivalence_module,
    )

if os.environ.get("OELLM_PATCH_TMAX_MULTILINGUAL_MATH") == "1":
    from oellm_rlvr.compat import patch_tmax_multilingual_math_verifier

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_tmax_multilingual_math_verifier,
    )

if os.environ.get("OELLM_PATCH_POLICY_CPU_ADAM") == "1":
    from oellm_rlvr.compat import patch_deepspeed_cpu_adam_offload

    install_post_import_patch(
        "deepspeed",
        patch_deepspeed_cpu_adam_offload,
    )

if os.environ.get("OELLM_PATCH_REQUIRE_THINK_CLOSE") == "1":
    from oellm_rlvr.compat import patch_require_closed_think

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_require_closed_think,
    )

if os.environ.get("OELLM_PATCH_HARBOR_VLLM_TOKENS") == "1":
    from oellm_rlvr.compat import patch_harbor_litellm_module

    install_post_import_patch(
        "harbor.llms.lite_llm",
        patch_harbor_litellm_module,
    )

if os.environ.get("OELLM_HARBOR_DIRECT_SINGLE_ENGINE") == "1":
    from oellm_rlvr.compat import patch_skyrl_harbor_generator_module

    install_post_import_patch(
        "examples.train_integrations.harbor.harbor_generator",
        patch_skyrl_harbor_generator_module,
    )

if os.environ.get("OELLM_PATCH_SWERL_APPTAINER_KWARGS") == "1":
    from oellm_rlvr.compat import wrap_swerl_create_backend

    install_post_import_patch(
        "open_instruct.environments.swerl_vanillux_sandbox",
        wrap_swerl_create_backend,
    )

if (
    os.environ.get("OELLM_PATCH_RAY_ROCM_VISIBILITY") == "1"
    or os.environ.get("OELLM_WEIGHT_TRANSFER") == "hierarchical"
    or os.environ.get("OELLM_PATCH_PACKED_WEIGHT_SYNC") == "1"
    or os.environ.get("OELLM_VLLM_INFERENCE_BATCH_SIZE")
):
    from oellm_rlvr.compat import (
        patch_open_instruct_vllm_module,
        patch_packed_weight_sync,
        wrap_open_instruct_rocm_visibility,
        wrap_vllm_inference_batch_size,
    )

    def patch_open_instruct_vllm_compat(module):
        if os.environ.get("OELLM_PATCH_RAY_ROCM_VISIBILITY") == "1":
            wrap_open_instruct_rocm_visibility(module)
        if os.environ.get("OELLM_WEIGHT_TRANSFER") == "hierarchical":
            patch_open_instruct_vllm_module(module)
        if os.environ.get("OELLM_PATCH_PACKED_WEIGHT_SYNC") == "1":
            patch_packed_weight_sync(module)
        if os.environ.get("OELLM_VLLM_INFERENCE_BATCH_SIZE"):
            wrap_vllm_inference_batch_size(module)

    install_post_import_patch("open_instruct.vllm_utils", patch_open_instruct_vllm_compat)

if os.environ.get("OELLM_WEIGHT_TRANSFER") == "hierarchical":
    from oellm_rlvr.compat import (
        patch_open_instruct_grpo_module,
        patch_vllm_weight_transfer_factory,
    )

    install_post_import_patch(
        "vllm.distributed.weight_transfer.factory",
        patch_vllm_weight_transfer_factory,
    )
    install_post_import_patch(
        "open_instruct.grpo_fast",
        patch_open_instruct_grpo_module,
    )

if os.environ.get("OELLM_PATCH_DIRECT_MODE_VERIFIERS") == "1":
    from oellm_rlvr.compat import patch_direct_mode_verifiers

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_direct_mode_verifiers,
    )

if os.environ.get("OELLM_PATCH_TOOL_CALL_VERIFIER") == "1":
    from oellm_rlvr.compat import patch_tool_call_verifier

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_tool_call_verifier,
    )

if os.environ.get("OELLM_PATCH_EU_TASK_VERIFIERS") == "1":
    from oellm_rlvr.compat import patch_eu_task_verifiers

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_eu_task_verifiers,
    )

if os.environ.get("OELLM_PATCH_WIKI_SEARCH_TOOL") == "1":
    from oellm_rlvr.compat import patch_wiki_search_tool

    install_post_import_patch(
        "open_instruct.environments.tools.tools",
        patch_wiki_search_tool,
    )

if os.environ.get("OELLM_PATCH_OELLM_HERMES_PARSER") == "1":
    from oellm_rlvr.compat import patch_oellm_hermes_parser

    install_post_import_patch(
        "open_instruct.environments.tools.parsers",
        patch_oellm_hermes_parser,
    )

if os.environ.get("OELLM_PATCH_EURL_VERIFIER") == "1":
    from oellm_rlvr.compat import patch_eurl_verifier

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_eurl_verifier,
    )

if os.environ.get("OELLM_MAX_RESULT_AGE_STEPS"):
    from oellm_rlvr.compat import patch_result_age_limit

    install_post_import_patch(
        "open_instruct.data_loader",
        patch_result_age_limit,
    )

if os.environ.get("OELLM_PATCH_CHUNKED_LOGPROBS") == "1":
    from oellm_rlvr.compat import patch_chunked_logprobs

    install_post_import_patch(
        "open_instruct.grpo_utils",
        patch_chunked_logprobs,
    )

if os.environ.get("OELLM_PATCH_REWARD_MODEL_VERIFIER") == "1":
    from oellm_rlvr.compat import patch_reward_model_verifier

    install_post_import_patch(
        "open_instruct.ground_truth_utils",
        patch_reward_model_verifier,
    )

if os.environ.get("OELLM_PATCH_BALANCED_PACKING") == "1":
    from oellm_rlvr.compat import patch_balanced_packing

    install_post_import_patch("open_instruct.rl_utils", patch_balanced_packing)
    install_post_import_patch("open_instruct.data_loader", patch_balanced_packing)

if os.environ.get("OELLM_PATCH_FAST_TILED_GRPO") == "1":
    from oellm_rlvr.compat import patch_fast_tiled_grpo_trainer, patch_fast_tiled_grpo_utils

    install_post_import_patch("open_instruct.grpo_utils", patch_fast_tiled_grpo_utils)
    install_post_import_patch("open_instruct.grpo_fast", patch_fast_tiled_grpo_trainer)

if os.environ.get("OELLM_PATCH_ZERO3_REF_CHECKPOINT") == "1":
    from oellm_rlvr.compat import patch_zero3_ref_policy_load, patch_zero3_ref_policy_save_module

    install_post_import_patch("open_instruct.grpo_fast", patch_zero3_ref_policy_save_module)
    install_post_import_patch("open_instruct.model_utils", patch_zero3_ref_policy_load)
