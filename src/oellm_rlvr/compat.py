from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib.abc
import importlib.machinery
import json
import math
import os
import re
import socket
import sys
import threading
import time
from collections.abc import Callable, Sequence
from enum import Enum
from functools import wraps
from operator import index
from types import ModuleType
from typing import Any

ModulePatch = Callable[[ModuleType], object]
PREPARED_ONLY_BACKEND_KWARGS = {
    "prepared_root",
    "prepared_cache_dir",
    "prepared_state_cache_key",
    "prepared_scratch_root",
    "prepared_copy_method",
}


class _PostImportLoader(importlib.abc.Loader):
    def __init__(
        self,
        original: importlib.abc.Loader,
        finder: _PostImportFinder,
    ) -> None:
        self.original = original
        self.finder = finder

    def create_module(self, spec: Any) -> ModuleType | None:
        create_module = getattr(self.original, "create_module", None)
        return create_module(spec) if create_module is not None else None

    def exec_module(self, module: ModuleType) -> None:
        try:
            self.original.exec_module(module)
            for callback in self.finder.callbacks:
                callback(module)
        finally:
            if self.finder in sys.meta_path:
                sys.meta_path.remove(self.finder)
            _PENDING_FINDERS.pop(self.finder.module_name, None)

    def get_code(self, fullname: str) -> Any:
        """Preserve loaders used by ``python -m`` and vLLM inspectors."""
        get_code = getattr(self.original, "get_code", None)
        if get_code is None:
            raise ImportError(f"loader for {fullname} does not provide get_code")
        return get_code(fullname)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """One finder per module carrying every registered callback (in registration order).

    One finder per *callback* was wrong: the first finder on ``sys.meta_path`` loads the module and runs only its own
    callback, so with several patches on one module (the verifier patches on ``open_instruct.ground_truth_utils``)
    only the last-registered patch took effect.
    """

    def __init__(self, module_name: str) -> None:
        self.module_name = module_name
        self.callbacks: list[ModulePatch] = []

    def find_spec(self, fullname: str, path: object = None, target: ModuleType | None = None) -> Any:
        if fullname != self.module_name:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PostImportLoader(spec.loader, self)
        return spec


_PENDING_FINDERS: dict[str, _PostImportFinder] = {}


def install_post_import_patch(module_name: str, callback: ModulePatch) -> bool:
    """Patch an imported module, or register a one-shot hook without importing it.

    Several patches may target the same module; all of them run, in registration order, once it is imported.
    """
    module = sys.modules.get(module_name)
    if module is not None:
        callback(module)
        return False
    finder = _PENDING_FINDERS.get(module_name)
    if finder is None or finder not in sys.meta_path:
        finder = _PostImportFinder(module_name)
        _PENDING_FINDERS[module_name] = finder
        sys.meta_path.insert(0, finder)
    finder.callbacks.append(callback)
    return True


def patch_mcp_streamable_http_module(module: ModuleType) -> bool:
    """Restore the MCP 1.x spelling expected by the pinned TMAX backend."""
    if hasattr(module, "streamablehttp_client"):
        return False
    module.streamablehttp_client = module.streamable_http_client
    return True


def replace_none_enum_value(enum_type: type[Enum], member_name: str, replacement: str) -> bool:
    member = enum_type.__members__[member_name]
    if member.value is not None:
        return False
    enum_type._value2member_map_.pop(None, None)
    member._value_ = replacement
    enum_type._value2member_map_[replacement] = member
    return True


def patch_vllm_mamba_module(module: ModuleType) -> bool:
    return replace_none_enum_value(module.MambaAttentionBackendEnum, "CUSTOM", "")


def patch_vllm_mamba_enum() -> bool:
    from vllm.v1.attention.backends import registry

    # vLLM 0.22.1 defines five string values and CUSTOM=None. msgspec refuses
    # to decode any value of an enum with mixed string/None member types.
    return patch_vllm_mamba_module(registry)


def patch_vllm_qwen35_text_registry(module: ModuleType) -> bool:
    """Register vLLM's native text-only Qwen3.5 implementation.

    The LUMI vLLM 0.22.1 build ships ``Qwen3_5ForCausalLM`` but omits it from
    the model registry and omits its hybrid-cache and M-RoPE interfaces. Its
    architecture fallback selects the multimodal conditional-generation class,
    which expects ``vision_config``; registering the unmarked text class alone
    then leaves ``mamba_block_size`` unset during KV-cache construction.
    """
    registry = module.ModelRegistry
    qwen_module = importlib.import_module("vllm.model_executor.models.qwen3_5")
    model_type = qwen_module.Qwen3_5ForCausalLM
    conditional_type = qwen_module.Qwen3_5ForConditionalGeneration

    # vLLM 0.22.1 also omits the IsHybrid marker and GDN state helpers from
    # its text-only class.  Without them VllmConfig skips
    # HybridAttentionMambaModelConfig, leaving mamba_block_size unset and
    # aborting KV-cache construction after all weights have loaded.  The
    # conditional class implements the same text backbone and already carries
    # the correct helpers, so copy only that interface onto the native text
    # class while preserving its class name and text-only weight loader.
    model_type.is_hybrid = True
    for method_name in (
        "get_mamba_state_dtype_from_config",
        "get_mamba_state_shape_from_config",
        "get_mamba_state_copy_func",
    ):
        if method_name not in model_type.__dict__:
            setattr(model_type, method_name, conditional_type.__dict__[method_name])

    # The Qwen3.5 text config still uses M-RoPE.  Text tokens do not require
    # the multimodal class' image/video grid logic: upstream vLLM implements
    # the text-only path by broadcasting the ordinary positions over T/H/W.
    # Backport that exact behavior instead of copying a method that expects
    # ``vision_config`` from the conditional-generation class.
    model_type.supports_mrope = True
    if "get_mrope_input_positions" not in model_type.__dict__:

        def get_mrope_input_positions(
            self: Any,
            input_tokens: list[int],
            mm_features: list[object],
        ) -> tuple[Any, int]:
            del self, mm_features
            import torch

            positions = torch.arange(len(input_tokens), dtype=torch.long)
            return positions.unsqueeze(0).expand(3, -1), 0

        model_type.get_mrope_input_positions = get_mrope_input_positions

    existing = registry.models.get("Qwen3_5ForCausalLM")
    if existing is not None and getattr(existing, "model_cls", None) is model_type:
        return False
    # Register the concrete class so vLLM does not invoke its lazy model-info
    # inspector in a subprocess before the compute actor has initialized.
    registry.register_model("Qwen3_5ForCausalLM", model_type)
    return True


def wrap_async_weight_update(async_llm_type: type[Any]) -> bool:
    original = async_llm_type.update_weights
    if getattr(original, "_oellm_transactional_update", False):
        return False

    @wraps(original)
    async def transactional_update(self: Any, request: Any) -> Any:
        await self.start_weight_update(is_checkpoint_format=True)
        try:
            return await original(self, request)
        finally:
            await self.finish_weight_update()

    transactional_update._oellm_transactional_update = True
    async_llm_type.update_weights = transactional_update
    return True


def patch_vllm_weight_module(module: ModuleType) -> bool:
    return wrap_async_weight_update(module.AsyncLLM)


def patch_vllm_weight_update() -> bool:
    from vllm.v1.engine import async_llm

    # Pinned TMAX sends one packed update per broadcast. vLLM 0.22.1 made the
    # surrounding start/finish transaction mandatory after that TMAX revision.
    return patch_vllm_weight_module(async_llm)


def patch_vllm_weight_transfer_factory(module: ModuleType) -> bool:
    """Replace vLLM's NCCL receiver with the hierarchical receiver."""
    factory = module.WeightTransferEngineFactory
    if getattr(factory, "_oellm_hierarchical_nccl", False):
        return False
    from oellm_rlvr.hierarchical_weight_transfer import HierarchicalNCCLWeightTransferEngine

    factory._registry["nccl"] = lambda: HierarchicalNCCLWeightTransferEngine
    factory._oellm_hierarchical_nccl = True
    return True


def _reserve_local_ports(count: int) -> list[int]:
    """Select distinct local TCP ports while holding every socket open."""
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.bind(("", 0))
            sockets.append(listener)
        return [int(listener.getsockname()[1]) for listener in sockets]
    finally:
        for listener in sockets:
            listener.close()


def patch_open_instruct_vllm_module(module: ModuleType) -> bool:
    """Expose rollout-node endpoint discovery before Ray wraps LLMRayActor."""
    actor_type = module.LLMRayActor
    if getattr(actor_type, "_oellm_hierarchical_endpoints", False):
        return False

    def oellm_node_ip(self: Any) -> str:
        return module.ray._private.services.get_node_ip_address().strip("[]")

    def oellm_hierarchical_endpoint(self: Any, leaf_count: int) -> dict[str, object]:
        return {"address": oellm_node_ip(self), "ports": _reserve_local_ports(leaf_count)}

    actor_type.oellm_node_ip = oellm_node_ip
    actor_type.oellm_hierarchical_endpoint = oellm_hierarchical_endpoint
    actor_type._oellm_hierarchical_endpoints = True
    return True


def wrap_open_instruct_rocm_visibility(module: ModuleType) -> bool:
    """Keep vLLM's CUDA alias aligned with Ray's per-actor HIP mask.

    Ray 2.54 assigns AMD GPUs through ``HIP_VISIBLE_DEVICES``. vLLM 0.22.1
    aliases that value to ``CUDA_VISIBLE_DEVICES`` when its ROCm platform is
    imported, which happens before Ray applies an actor-specific mask. Without
    resynchronizing the alias, an EngineCore child can inherit a stale mask and
    report zero visible devices.
    """
    actor_type = module.LLMRayActor
    original = actor_type._setup_gpu_visibility
    if getattr(original, "_oellm_rocm_visibility", False):
        return False

    @wraps(original)
    def compatible_visibility(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original(self, *args, **kwargs)
        if getattr(module.torch.version, "hip", None):
            hip_devices = os.environ.get("HIP_VISIBLE_DEVICES")
            if hip_devices is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = hip_devices
            os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            module.logger.info(
                "Synchronized vLLM ROCm visibility: HIP_VISIBLE_DEVICES=%s CUDA_VISIBLE_DEVICES=%s",
                hip_devices,
                os.environ.get("CUDA_VISIBLE_DEVICES"),
            )
        return result

    compatible_visibility._oellm_rocm_visibility = True
    actor_type._setup_gpu_visibility = compatible_visibility
    return True


def _ray_actor_target(actor_type: Any) -> Any:
    metadata = getattr(actor_type, "__ray_metadata__", None)
    # Ray 2.54 derives this internal subclass from the user class. The function
    # descriptor is named from ``__ray_actor_class__``, but ``ActorClass._remote``
    # serializes ``metadata.modified_class`` in ``export_actor_class``. Patch the
    # serialized class, not merely the original class used for its descriptor.
    return getattr(metadata, "modified_class", actor_type)


def wrap_open_instruct_streaming_config(actor_type: Any) -> bool:
    """Restore the script global expected by the pinned trainer actor.

    The pinned ``grpo_fast.py`` footer assigns ``streaming_config`` at module
    scope before calling ``main``.  Importing that file canonically is required
    for the hierarchical Ray patch, but then the parsed config is only a local
    ``main`` argument.  Two actor methods still read the old module global.
    Seed it inside each Ray worker from the config already stored on the actor.
    """
    original = actor_type.from_pretrained
    if getattr(original, "_oellm_streaming_config_global", False):
        return False

    @wraps(original)
    def compatible_from_pretrained(self: Any, *args: Any, **kwargs: Any) -> Any:
        original.__globals__["streaming_config"] = self.streaming_config
        rank = int(getattr(self, "rank", -1))
        started = time.monotonic()
        timeout = int(os.environ.get("OELLM_LEARNER_INIT_TIMEOUT_SECONDS", "900"))
        logger = original.__globals__.get("logger")
        if logger is not None:
            logger.info(
                "OELLM learner initialization started: rank=%d model=%s timeout=%ds",
                rank,
                getattr(args[1] if len(args) > 1 else None, "model_name_or_path", "unknown"),
                timeout,
            )

        def report_stall() -> None:
            message = (
                f"OELLM learner initialization has not completed after {timeout}s: "
                f"rank={rank}; the driver will fail this startup instead of waiting for Slurm walltime"
            )
            if logger is not None:
                logger.error(message)
            else:
                print(message, file=sys.stderr, flush=True)

        watchdog = threading.Timer(timeout, report_stall)
        watchdog.daemon = True
        watchdog.start()
        try:
            result = original(self, *args, **kwargs)
        finally:
            watchdog.cancel()
        if logger is not None:
            logger.info(
                "OELLM learner initialization completed: rank=%d elapsed=%.1fs",
                rank,
                time.monotonic() - started,
            )
        return result

    compatible_from_pretrained._oellm_streaming_config_global = True
    actor_type.from_pretrained = compatible_from_pretrained
    return True


def _hierarchical_init_infos(
    trainer_link: dict[str, Any],
    relay_address: str,
    leaf_ports: list[int],
    tree_mode: str = "star",
) -> list[dict[str, Any]]:
    """Build per-engine ``HierarchicalWeightTransferInitInfo`` dicts for ``N = len(leaf_ports) + 1`` engines.

    - ``star`` (default): engine 0 relays directly to engines ``1..N-1`` (``N - 1`` sequential local hops).
    - ``binomial``: binomial broadcast tree over 2-rank communicators (depth ``ceil(log2(N))`` = 3 hops for
      6-8 engines instead of 5-7, overlapping local xGMI fanout across already-updated relays).
    """
    n_engines = len(leaf_ports) + 1
    if tree_mode != "binomial" or n_engines <= 2:
        downstream = [{"master_address": relay_address, "master_port": port} for port in leaf_ports]
        return [
            {"role": "relay", "upstream": trainer_link, "downstream": downstream},
            *({"role": "leaf", "upstream": link, "downstream": []} for link in downstream),
        ]

    upstreams: list[dict[str, Any]] = [trainer_link]
    downstreams: list[list[dict[str, Any]]] = [[] for _ in range(n_engines)]
    for child in range(1, n_engines):
        # Standard binomial tree parent: clear the highest set bit of child.
        parent = child - (1 << (child.bit_length() - 1))
        link = {"master_address": relay_address, "master_port": leaf_ports[child - 1]}
        upstreams.append(link)
        downstreams[parent].append(link)
    return [
        {
            "role": "relay" if downstreams[idx] else "leaf",
            "upstream": upstreams[idx],
            "downstream": downstreams[idx],
        }
        for idx in range(n_engines)
    ]


def _hierarchical_init_infos_multi_node(
    trainer_link: dict[str, Any],
    node_groups: list[tuple[str, list[int], list[int]]],
    tree_mode: str = "star",
) -> list[dict[str, Any]]:
    """Build per-engine ``HierarchicalWeightTransferInitInfo`` dicts across one or more rollout nodes.

    ``node_groups`` is a list of ``(node_address, engine_indices, reserved_ports)`` in first-seen node order.
    - Inter-node (across rollout nodes): pipelined chain ``trainer -> root[0] -> root[1] -> ... -> root[K-1]``
      so each node relay performs at most one cross-node receive and one cross-node send per packed chunk,
      overlapping Slingshot hops across chunks and forwarding inter-node *before* local xGMI fanout.
    - Intra-node (within each rollout node): ``_hierarchical_init_infos`` (``star`` or ``binomial``) using the
      remaining local ports on that node, running in parallel across all rollout nodes.
    """
    total_engines = sum(len(indices) for _, indices, _ in node_groups)
    init_infos: list[dict[str, Any] | None] = [None] * total_engines
    n_nodes = len(node_groups)

    inter_upstream: dict[str, Any] = trainer_link
    for node_idx, (address, indices, ports) in enumerate(node_groups):
        has_next_node = node_idx + 1 < n_nodes
        expected_ports = (1 if has_next_node else 0) + max(0, len(indices) - 1)
        if len(ports) != expected_ports:
            raise ValueError(
                f"rollout node {address} expected {expected_ports} ports, got {len(ports)}"
            )
        next_node_link: dict[str, Any] | None = None
        if has_next_node:
            next_node_link = {"master_address": address, "master_port": ports[0]}
            local_ports = ports[1:]
        else:
            local_ports = ports

        if len(indices) == 1:
            local_infos = [
                {
                    "role": "relay" if next_node_link is not None else "leaf",
                    "upstream": inter_upstream,
                    "downstream": [next_node_link] if next_node_link is not None else [],
                }
            ]
        else:
            local_infos = _hierarchical_init_infos(
                inter_upstream, address, local_ports, tree_mode=tree_mode
            )
            if next_node_link is not None:
                # Forward inter-node first so downstream rollout nodes begin Slingshot + xGMI fanout in parallel.
                local_infos[0] = {
                    "role": "relay",
                    "upstream": local_infos[0]["upstream"],
                    "downstream": [next_node_link, *local_infos[0]["downstream"]],
                }

        for engine_idx, info in zip(indices, local_infos):
            init_infos[engine_idx] = info

        if next_node_link is not None:
            inter_upstream = next_node_link

    return [info for info in init_infos if info is not None]


def patch_open_instruct_grpo_module(module: ModuleType) -> bool:
    """Use a trainer→relay→leaf topology for native vLLM weight sync (single- or multi-node rollouts)."""
    actor_type = _ray_actor_target(module.PolicyTrainerRayProcess)
    streaming_config_patched = wrap_open_instruct_streaming_config(actor_type)
    progress_patched = wrap_open_instruct_learner_initialization_timeout(module)
    original = actor_type.setup_model_update_group
    if getattr(original, "_oellm_hierarchical_setup", False):
        return streaming_config_patched or progress_patched

    @wraps(original)
    def hierarchical_setup(self: Any, vllm_engines: list[Any]) -> None:
        if self.args.single_gpu_mode or len(vllm_engines) < 2:
            return original(self, vllm_engines)
        if self.vllm_config.vllm_tensor_parallel_size != 1:
            raise ValueError("hierarchical weight transfer currently requires tensor_parallel_size=1")

        self.vllm_engines = vllm_engines
        self.model_update_group = None
        if self.rank == 0:
            engine_addresses = [
                str(addr) for addr in module.ray.get([engine.oellm_node_ip.remote() for engine in vllm_engines])
            ]
            grouped: dict[str, list[int]] = {}
            for idx, addr in enumerate(engine_addresses):
                grouped.setdefault(addr, []).append(idx)
            node_order = list(grouped.items())
            n_nodes = len(node_order)

            # Reserve only the ports needed on each rollout node: 1 inter-node link (except last node) + (m - 1) local.
            endpoint_refs: list[tuple[int, Any]] = []
            node_ports: list[list[int]] = [[] for _ in range(n_nodes)]
            node_addrs: list[str] = [addr for addr, _ in node_order]
            for node_idx, (_addr, indices) in enumerate(node_order):
                port_count = (1 if node_idx + 1 < n_nodes else 0) + max(0, len(indices) - 1)
                if port_count > 0:
                    endpoint_refs.append(
                        (node_idx, vllm_engines[indices[0]].oellm_hierarchical_endpoint.remote(port_count))
                    )
            if endpoint_refs:
                endpoints = module.ray.get([ref for _, ref in endpoint_refs])
                for (node_idx, _ref), endpoint in zip(endpoint_refs, endpoints):
                    node_addrs[node_idx] = str(endpoint["address"])
                    node_ports[node_idx] = [int(port) for port in endpoint["ports"]]

            trainer_address = self.get_current_node_ip()
            trainer_port = module.utils.find_free_port()
            tree_mode = os.environ.get("OELLM_HIERARCHICAL_TREE", "star").strip().lower()
            module.logger.info(
                "Hierarchical weight transfer (%s): trainer=%s:%d rollout_nodes=%d engines=%d relays=%s",
                tree_mode,
                trainer_address,
                trainer_port,
                n_nodes,
                len(vllm_engines),
                ",".join(node_addrs),
            )
            trainer_link = {"master_address": trainer_address, "master_port": trainer_port}
            node_groups = [
                (node_addrs[i], node_order[i][1], node_ports[i]) for i in range(n_nodes)
            ]
            init_infos = _hierarchical_init_infos_multi_node(
                trainer_link, node_groups, tree_mode=tree_mode
            )
            refs = [
                engine.init_weight_transfer_engine.remote(
                    module.WeightTransferInitRequest(init_info=init_info)
                )
                for engine, init_info in zip(vllm_engines, init_infos)
            ]
            module.torch.cuda.set_device(self.local_rank)
            self.model_update_group = module.NCCLWeightTransferEngine.trainer_init(
                {
                    "master_address": trainer_address,
                    "master_port": trainer_port,
                    "world_size": 2,
                }
            )
            module.ray_get_with_progress(
                refs,
                desc="Initializing hierarchical vLLM weight transfer engines",
                timeout=600,
            )
        module.torch.distributed.barrier()

    hierarchical_setup._oellm_hierarchical_setup = True
    actor_type.setup_model_update_group = hierarchical_setup
    return True


def wrap_open_instruct_learner_initialization_timeout(module: ModuleType) -> bool:
    """Fail a wedged learner startup before the Slurm allocation expires."""
    original = getattr(module, "ray_get_with_progress", None)
    if original is None:
        return False
    if getattr(original, "_oellm_learner_initialization_timeout", False):
        return False

    @wraps(original)
    def bounded_progress(
        ray_refs: list[Any],
        desc: str = "Processing",
        enable: bool = True,
        timeout: float | None = None,
    ) -> Any:
        if desc == "Initializing models" and timeout is None:
            timeout = float(os.environ.get("OELLM_LEARNER_INIT_TIMEOUT_SECONDS", "900"))
        return original(ray_refs, desc=desc, enable=enable, timeout=timeout)

    bounded_progress._oellm_learner_initialization_timeout = True
    module.ray_get_with_progress = bounded_progress
    return True


def patch_math_equivalence_module(module: ModuleType) -> bool:
    """Keep the pinned math verifier's signal timeout out of executor threads."""
    original_is_equiv = module.is_equiv
    if getattr(original_is_equiv, "_oellm_thread_safe_math_equiv", False):
        return False
    original_timeout = module.timeout

    class ThreadAwareTimeout(original_timeout):
        def __enter__(self: Any) -> Any:
            self._oellm_timeout_active = threading.current_thread() is threading.main_thread()
            if self._oellm_timeout_active:
                return super().__enter__()
            return self

        def __exit__(self: Any, *args: object) -> Any:
            if self._oellm_timeout_active:
                return super().__exit__(*args)
            return None

    @wraps(original_is_equiv)
    def bounded_is_equiv(x1: str, x2: str) -> bool:
        # Executor threads cannot install SIGALRM handlers. Keep symbolic work
        # bounded by rejecting implausibly large extracted answers before the
        # thread-aware timeout delegates to the pinned implementation.
        if not isinstance(x1, str) or not isinstance(x2, str) or max(len(x1), len(x2)) > 512:
            return False
        return bool(original_is_equiv(x1, x2))

    bounded_is_equiv._oellm_thread_safe_math_equiv = True
    module.timeout = ThreadAwareTimeout
    module.is_equiv = bounded_is_equiv
    return True


def patch_require_closed_think(module: ModuleType) -> bool:
    """Make every Open-Instruct verifier score an unclosed reasoning trace as empty.

    Upstream ``remove_thinking_section`` returns ``prediction.split("</think>")[-1]``: when a
    thinking-mode response never closes its trace (a loop or a runaway), the *whole* trace is
    graded, so a ``\\boxed{}`` inside an unfinished trace can still earn reward. With templates that
    pre-fill ``<think>`` in the generation prompt, the generated text must contain exactly one
    ``</think>``; otherwise the answer is empty and every verifier returns zero.
    """
    if getattr(module, "_oellm_require_closed_think", False):
        return False
    original = module.remove_thinking_section

    def remove_thinking_section(prediction: str) -> str:
        if prediction.count("</think>") != 1 or "<think>" in prediction.split("</think>", 1)[1]:
            return ""
        return original(prediction)

    module.remove_thinking_section = remove_thinking_section
    # CodeVerifier extracts the last ``` block from the *whole* output, so code written inside an
    # unfinished trace would still be executed and rewarded. Apply the same contract: only the text
    # after exactly one closing tag counts, and an unclosed trace submits an empty program.
    code_verifier = getattr(module, "CodeVerifier", None)
    if code_verifier is not None:
        original_extract = code_verifier.extract_python_code

        def extract_python_code(self, model_output: str) -> str:
            answer = remove_thinking_section(model_output)
            return original_extract(self, answer) if answer else ""

        code_verifier.extract_python_code = extract_python_code
    module._oellm_require_closed_think = True
    return True


def patch_direct_mode_verifiers(module: ModuleType) -> bool:
    """Register default-mode (no reasoning) verifiers for mixed-mode RL rows.

    Rows rendered without a thinking block (template `rl_mode: default`) must answer in exactly the requested form:
    - ``math_direct``: the whole reply is ``\\boxed{answer}`` (or the bare answer), equivalent to the label;
    - ``mcq_letter_direct``: the whole reply is the label letter (``C``, ``C.``, ``(C)`` or ``C)``);
    - ``math_direct_shaped``: as ``math_direct`` but correct replies with working get graded partial credit (W2);
    - ``ifeval_direct``: verifiable instruction-following constraints on the whole default-mode reply (W2);
    - ``ifeval_think``: the same constraints on the answer after one closed trace (thinking-mode rows, W2).
    Any think tag, extra text or wrong answer scores 0. They never call ``remove_thinking_section``, so the
    closed-trace contract of thinking rows does not apply to them.
    """
    if getattr(module, "_oellm_direct_mode_verifiers", False):
        return False

    def bare(prediction: str) -> str | None:
        if "<think>" in prediction or "</think>" in prediction:
            return None
        return prediction.strip()

    class DirectMathVerifier(module.VerifierFunction):
        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("math_direct", verifier_config=verifier_config, weight=1.0)
            self.math_verifier = module.MathVerifier(verifier_config)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            text = bare(prediction)
            if not text:
                return module.VerificationResult(score=0.0, reasoning="think tag or empty")
            text = text.rstrip(".").strip()
            inner = re.fullmatch(r"\\boxed\{(.+)\}", text, flags=re.DOTALL)
            answer = inner.group(1).strip() if inner else text
            if "\n" in answer or len(answer) > 64 or " " in answer.replace(", ", ","):
                return module.VerificationResult(score=0.0, reasoning="not a bare answer")
            result = self.math_verifier(tokenized_prediction, "\\boxed{%s}" % answer, str(label))
            return module.VerificationResult(score=float(result.score), reasoning="bare answer")

    class DirectLetterVerifier(module.VerifierFunction):
        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("mcq_letter_direct", verifier_config=verifier_config, weight=1.0)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            text = bare(prediction)
            letter = str(label).strip().upper()
            ok = bool(text) and text.upper() in {letter, letter + ".", f"({letter})", letter + ")"}
            return module.VerificationResult(score=float(ok))

    class DirectMathShapedVerifier(module.VerifierFunction):
        """``math_direct_shaped``: graded credit so RL can move a model that never answers bare.

        A bare correct answer (the whole reply is ``\\boxed{x}`` or ``x``) scores 1. A correct last ``\\boxed{}``
        after shown working scores 0.2 + 0.4 * max(0, 1 - len(reply) / 800), so shorter correct replies earn more but
        never reach the bare-answer score. Wrong, missing or think-tagged answers score 0.
        """

        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("math_direct_shaped", verifier_config=verifier_config, weight=1.0)
            self.math_verifier = module.MathVerifier(verifier_config)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            text = bare(prediction)
            if not text:
                return module.VerificationResult(score=0.0, reasoning="think tag or empty")
            stripped = text.rstrip(".").strip()
            inner = re.fullmatch(r"\\boxed\{(.+)\}", stripped, flags=re.DOTALL)
            candidate = inner.group(1).strip() if inner else stripped
            if "\n" not in candidate and len(candidate) <= 64 and " " not in candidate.replace(", ", ","):
                result = self.math_verifier(tokenized_prediction, "\\boxed{%s}" % candidate, str(label))
                if float(result.score) == 1.0:
                    return module.VerificationResult(score=1.0, reasoning="bare correct")
            if "\\boxed" not in text:
                return module.VerificationResult(score=0.0, reasoning="no boxed answer")
            result = self.math_verifier(tokenized_prediction, text, str(label))  # last \boxed{} in the reply
            if float(result.score) != 1.0:
                return module.VerificationResult(score=0.0, reasoning="incorrect")
            score = 0.2 + 0.4 * max(0.0, 1.0 - len(text) / 800.0)
            return module.VerificationResult(score=round(score, 4), reasoning="correct with working")

    class DirectIFEvalVerifier(module.VerifierFunction):
        """``ifeval_direct``: TMAX's ``ifeval`` check for default-mode rows (W2).

        The upstream verifier strips the reasoning section first, which under the closed-trace contract empties every
        default-mode reply. This variant checks the whole reply (no think tags allowed) against each constraint and
        returns the fraction satisfied, like upstream. Label: {"instruction_id": [...], "kwargs": [...]} as JSON, or
        the list-wrapped form upstream accepts.
        """

        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("ifeval_direct", verifier_config=verifier_config, weight=1.0)

        def answer_text(self, prediction: str) -> str | None:
            return bare(prediction)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            text = self.answer_text(prediction)
            if not text:
                return module.VerificationResult(score=0.0, reasoning="think tag, unclosed trace or empty")
            constraint = label
            if isinstance(constraint, str):
                try:
                    constraint = json.loads(constraint)
                except json.JSONDecodeError:
                    constraint = ast.literal_eval(constraint)
            if isinstance(constraint, list):
                constraint = constraint[0]
            if isinstance(constraint, str):
                constraint = json.loads(constraint)
            registry = module.instructions_registry.INSTRUCTION_DICT
            scores = []
            for key, kwargs in zip(constraint["instruction_id"], constraint["kwargs"]):
                instruction = registry[key](key)
                instruction.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
                scores.append(1.0 if instruction.check_following(text) else 0.0)
            if not scores:
                return module.VerificationResult(score=0.0, reasoning="no constraints")
            return module.VerificationResult(score=sum(scores) / len(scores), reasoning=f"{sum(scores):.0f}/{len(scores)}")

    class ThinkIFEvalVerifier(module.VerifierFunction):
        """``ifeval_think``: the same constraints on the answer after exactly one closed trace (thinking-mode rows).

        Used instead of upstream ``ifeval``, whose ``ast.literal_eval`` label parsing rejects JSON ``null``.
        A direct ``VerifierFunction`` subclass on purpose: ``build_all_verifiers`` only instantiates direct
        subclasses, so subclassing ``DirectIFEvalVerifier`` left ``ifeval_think`` unregistered (W2).
        """

        __call__ = DirectIFEvalVerifier.__call__

        def __init__(self, verifier_config: Any = None) -> None:
            module.VerifierFunction.__init__(self, "ifeval_think", verifier_config=verifier_config, weight=1.0)

        def answer_text(self, prediction: str) -> str | None:
            if prediction.count("</think>") != 1 or "<think>" in prediction.split("</think>", 1)[1]:
                return None
            return prediction.split("</think>", 1)[1].strip()

    DirectIFEvalVerifier.__name__ = "DirectIFEvalVerifier"
    ThinkIFEvalVerifier.__name__ = "ThinkIFEvalVerifier"
    module.DirectIFEvalVerifier = DirectIFEvalVerifier
    module.ThinkIFEvalVerifier = ThinkIFEvalVerifier
    DirectMathShapedVerifier.__name__ = "DirectMathShapedVerifier"
    module.DirectMathShapedVerifier = DirectMathShapedVerifier
    DirectMathVerifier.__name__ = "DirectMathVerifier"
    DirectLetterVerifier.__name__ = "DirectLetterVerifier"
    module.DirectMathVerifier = DirectMathVerifier
    module.DirectLetterVerifier = DirectLetterVerifier
    module._oellm_direct_mode_verifiers = True
    return True


def _canonical_argument(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        try:
            return float(stripped) if re.fullmatch(r"-?\d+(\.\d+)?", stripped) else stripped
        except ValueError:
            return stripped
    if isinstance(value, list):
        return [_canonical_argument(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _canonical_argument(v) for k, v in value.items()}
    return value


def score_tool_calls(answer: str, gold: list[dict[str, Any]]) -> float:
    """ToolRL-style reward in [0, 1] for one assistant turn (text after the reasoning trace).

    No call expected: 1 if the turn contains no tool call and some text, else 0.
    Calls expected: 0.2 if every ``<tool_call>`` block is valid JSON with a string ``name`` and an object ``arguments``
    (and at least one exists, with no unclosed tag); +0.3 if the multiset of called names equals the gold one;
    +0.5 x the fraction of gold calls matched by a predicted call with the same name and equal arguments
    (numbers compared as floats, strings stripped). Format credit is required for any further credit.
    """
    opens = answer.count("<tool_call>")
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", answer, flags=re.DOTALL)
    if not gold:
        return float(opens == 0 and bool(answer.strip()))
    if not blocks or opens != len(blocks):
        return 0.0
    calls = []
    for block in blocks:
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            return 0.0
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
            return 0.0
        calls.append(call)
    score = 0.2
    if sorted(c["name"] for c in calls) == sorted(str(g["name"]) for g in gold):
        score += 0.3
    remaining = [(c["name"], _canonical_argument(c["arguments"])) for c in calls]
    matched = 0
    for g in gold:
        key = (str(g["name"]), _canonical_argument(g.get("arguments") or {}))
        if key in remaining:
            remaining.remove(key)
            matched += 1
    return round(score + 0.5 * matched / len(gold), 6)


def patch_tool_call_verifier(module: ModuleType) -> bool:
    """Register the single-turn ``tool_call`` verifier.

    Label: JSON ``{"calls": [...], "mode": "thinking" | "default"}`` (empty ``calls`` = no call expected). Thinking rows
    are scored on the text after exactly one closing ``</think>`` (an unfinished trace scores 0, so a call inside a
    loop earns nothing); default rows must contain no think tag at all.
    """
    if getattr(module, "_oellm_tool_call_verifier", False):
        return False

    class ToolCallVerifier(module.VerifierFunction):
        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("tool_call", verifier_config=verifier_config, weight=1.0)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            try:
                contract = json.loads(label)
                gold, mode = contract["calls"], contract.get("mode", "thinking")
            except (KeyError, TypeError, json.JSONDecodeError):
                return module.VerificationResult(score=0.0, reasoning="invalid tool_call label")
            if mode == "default":
                if "<think>" in prediction or "</think>" in prediction:
                    return module.VerificationResult(score=0.0, reasoning="think tag in default mode")
                answer = prediction.strip()
            else:
                if prediction.count("</think>") != 1 or "<think>" in prediction.split("</think>", 1)[1]:
                    return module.VerificationResult(score=0.0, reasoning="trace not closed exactly once")
                answer = prediction.split("</think>", 1)[1].strip()
            return module.VerificationResult(score=score_tool_calls(answer, gold))

    ToolCallVerifier.__name__ = "ToolCallVerifier"
    module.ToolCallVerifier = ToolCallVerifier
    module._oellm_tool_call_verifier = True
    return True


def patch_eu_task_verifiers(module: ModuleType) -> bool:
    """Register the ``eu_qa`` (calibrated factual QA) and ``eu_doc`` (document tasks) verifiers.

    Label: JSON from ``oellm_rlvr.eu_tasks`` with ``suite`` and ``mode``. ``eu_qa`` returns +1 correct, 0 for
    ``ANSWER: UNKNOWN`` and -1 for a wrong or missing answer; ``eu_doc`` returns 1 / 0 (JSON extraction: fraction of
    fields). Thinking rows are scored after exactly one closing ``</think>``; default rows must contain no think tag.
    """
    if getattr(module, "_oellm_eu_task_verifiers", False):
        return False
    from oellm_rlvr import eu_tasks

    def make(name: str) -> type:
        class EUTaskVerifier(module.VerifierFunction):
            def __init__(self, verifier_config: Any = None) -> None:
                super().__init__(name, verifier_config=verifier_config, weight=1.0)

            def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
                try:
                    contract = json.loads(label) if isinstance(label, str) else label
                    reward = eu_tasks.score(prediction, contract)
                except (KeyError, TypeError, ValueError) as error:
                    return module.VerificationResult(score=0.0, reasoning=f"invalid {name} label: {error}")
                return module.VerificationResult(score=float(reward))

        return EUTaskVerifier

    module.EUQAVerifier = make("eu_qa")
    module.EUQAVerifier.__name__ = "EUQAVerifier"
    module.EUDocVerifier = make("eu_doc")
    module.EUDocVerifier.__name__ = "EUDocVerifier"
    module._oellm_eu_task_verifiers = True
    return True


def patch_deepspeed_cpu_adam_offload(module: ModuleType) -> bool:
    """Swap a torch AdamW for DeepSpeedCPUAdam inside ``deepspeed.initialize`` under optimizer offload.

    TMAX builds the policy optimizer as ``torch.optim.AdamW`` unconditionally, and DeepSpeed refuses
    ZeRO-Offload with a client torch optimizer. The policy class is defined in a script run as
    ``__main__`` and shipped to Ray actors by value, so it cannot be patched by module name; every
    process imports ``deepspeed`` by name, so the swap happens here. The new optimizer reuses the same
    parameter groups (lr, betas, eps, weight decay, AdamW mode) and the LR scheduler is re-pointed at it.
    """
    if getattr(module, "_oellm_cpu_adam_offload", False):
        return False
    original = module.initialize

    def initialize(*args, **kwargs):
        config = kwargs.get("config") or {}
        optimizer = kwargs.get("optimizer")
        offload = ((config.get("zero_optimization") or {}).get("offload_optimizer") or {}).get("device")
        if offload == "cpu" and type(optimizer).__name__ == "AdamW" and type(optimizer).__module__.startswith("torch"):
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            groups = [
                {key: group[key] for key in ("params", "lr", "betas", "eps", "weight_decay", "initial_lr") if key in group}
                for group in optimizer.param_groups
            ]
            first = optimizer.param_groups[0]
            replacement = DeepSpeedCPUAdam(groups, lr=first["lr"], betas=first["betas"], eps=first["eps"],
                                           weight_decay=first["weight_decay"], adamw_mode=True)
            scheduler = kwargs.get("lr_scheduler")
            if scheduler is not None and hasattr(scheduler, "optimizer"):
                scheduler.optimizer = replacement
            kwargs["optimizer"] = replacement
        return original(*args, **kwargs)

    module.initialize = initialize
    module._oellm_cpu_adam_offload = True
    return True


def patch_tmax_multilingual_math_verifier(module: ModuleType) -> bool:
    """Register a conjunctive exact-answer, language, and form verifier.

    The project dataset carries a JSON label containing the ordinary math
    answer and the requested ISO-639-1 language. A response earns one only if
    every condition passes; language or formatting can never rescue an
    incorrect answer.

    The optional label field ``check`` picks which text must be in the target language:
    ``"trace"`` (default, ablation A1) checks the reasoning trace; ``"answer"`` checks only the
    final answer after ``</think>`` and lets the model reason in any language. An answer with
    fewer than 20 letters of prose (for example a bare ``\\boxed{}``)
    has nothing to identify and passes the language check.
    """
    if getattr(module, "_oellm_multilingual_math_verifier", False):
        return False

    from oellm_rlvr.language_audit import (
        _detect,
        answer_prose,
        letter_count,
        reasoning_prose,
        shared_detector,
        target_language_matches,
    )

    answer_min_letters = 20

    class MultilingualMathVerifier(module.VerifierFunction):
        # No lock or detector on the class: Ray cloudpickles this patch-local class by value (W3 failed on
        # "cannot pickle '_thread.lock'"); the detector lives in language_audit.shared_detector.

        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("multilingual_math", verifier_config=verifier_config, weight=1.0)
            self.math_verifier = module.MathVerifier(verifier_config)

        @staticmethod
        def detector() -> Any:
            return shared_detector()

        def __call__(
            self,
            tokenized_prediction: list[int],
            prediction: str,
            label: str,
            query: str | None = None,
            rollout_state: dict | None = None,
        ) -> Any:
            del query
            try:
                contract = json.loads(label)
                answer = str(contract["answer"])
                target = str(contract["target_language"])
                check = str(contract.get("check", "trace"))
            except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
                return module.VerificationResult(score=0.0, reasoning="invalid multilingual math label")
            if check not in {"trace", "answer"}:
                return module.VerificationResult(score=0.0, reasoning="invalid multilingual math label")

            math_result = self.math_verifier(
                tokenized_prediction,
                prediction,
                answer,
                rollout_state=rollout_state,
            )
            if float(math_result.score) != 1.0:
                return module.VerificationResult(score=0.0, reasoning="incorrect answer")

            boxes = list(re.finditer(r"\\boxed\{[^{}]+\}", prediction))
            open_count = len(re.findall(r"<think>", prediction, flags=re.IGNORECASE))
            closes = list(re.finditer(r"</think>", prediction, flags=re.IGNORECASE))
            # Qwen3.5's native generation prompt supplies the opening tag, so
            # the generated suffix normally contains only the close. Also
            # accept a fully explicit pair for other compatible templates.
            channel_ok = (
                len(boxes) == 1
                and len(closes) == 1
                and closes[0].start() < boxes[0].start()
                and open_count in {0, 1}
            )
            if not channel_ok:
                return module.VerificationResult(score=0.0, reasoning="invalid think/box format")

            if check == "answer":
                prose = answer_prose(prediction)
                if letter_count(prose) < answer_min_letters:
                    diagnostic = json.dumps({"target": target, "check": check, "language_ok": True,
                                             "detected": None, "confidence": None, "short_answer": True},
                                            sort_keys=True)
                    return module.VerificationResult(score=1.0, reasoning=diagnostic)
            else:
                prose = reasoning_prose(prediction)
            detected, confidence = _detect(self.detector(), prose)
            language_ok = target_language_matches(target, detected, confidence)
            diagnostic = json.dumps(
                {
                    "check": check,
                    "target": target,
                    "detected": detected,
                    "confidence": confidence,
                    "language_ok": language_ok,
                },
                sort_keys=True,
            )
            return module.VerificationResult(score=float(language_ok), reasoning=diagnostic)

    MultilingualMathVerifier.__name__ = "MultilingualMathVerifier"
    module.MultilingualMathVerifier = MultilingualMathVerifier
    module._oellm_multilingual_math_verifier = True
    return True


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    getter = getattr(value, "get", None)
    if callable(getter):
        candidate = getter(name, None)
        if candidate is not None:
            return candidate
    candidate = getattr(value, name, None)
    if candidate is not None:
        return candidate
    # Pydantic/LiteLLM can retain OpenAI extension fields in model extras:
    # model_dump() exposes them even though ``get`` and attribute lookup do
    # not.  The real vLLM 0.22.1 response uses this layout for token IDs.
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(exclude_none=False)
        if isinstance(dumped, dict):
            return dumped.get(name)
    return None


def _integer_token_ids(value: Any) -> list[int] | None:
    """Normalize only lossless integer token-ID representations."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)) or not value:
        return None

    tokens: list[int] = []
    for token in value:
        if isinstance(token, bool):
            return None
        if isinstance(token, str):
            if not token.isdecimal():
                return None
            normalized = int(token)
        else:
            try:
                normalized = index(token)
            except TypeError:
                return None
        if normalized < 0:
            return None
        tokens.append(normalized)
    return tokens


def _token_value_summary(value: Any) -> str:
    """Describe a token-ID candidate without logging token content."""
    if value is None:
        return "None"
    try:
        length: int | str = len(value)
    except TypeError:
        length = "?"
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        element_types = sorted({type(element).__name__ for element in value[:8]})
    else:
        element_types = []
    return f"{type(value).__name__}(len={length}, element_types={element_types})"


def wrap_skyrl_harbor_direct_single_engine(generator_type: type[Any]) -> bool:
    """Bypass SkyRL's HTTP router when Harbor has exactly one vLLM engine.

    This is a narrow compatibility path for the one-engine qualification
    canary. Harbor requires vLLM-specific response fields for RL, while a
    regular OpenAI proxy may preserve the response schema but replace those
    extension values with ``None``. Multi-engine campaigns must retain a
    session-aware router and are deliberately rejected by this wrapper.
    """
    original = generator_type.__init__
    if getattr(original, "_oellm_direct_single_engine", False):
        return False

    @wraps(original)
    def direct_single_engine(self: Any, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        inference_client = kwargs.get("inference_engine_client")
        if inference_client is None and len(args) >= 3:
            inference_client = args[2]
        server_urls = getattr(inference_client, "server_urls", None)
        if not isinstance(server_urls, list) or len(server_urls) != 1:
            raise RuntimeError(
                "OELLM_HARBOR_DIRECT_SINGLE_ENGINE requires exactly one vLLM server URL; "
                f"got {server_urls!r}"
            )
        direct_url = str(server_urls[0]).rstrip("/")
        self.base_url = direct_url
        self._harbor_trial_config_template["agent"]["kwargs"]["api_base"] = f"{direct_url}/v1"
        module_logger = sys.modules[generator_type.__module__].logger
        module_logger.info(f"Harbor direct single-engine data plane enabled: {direct_url} (router bypassed)")

    direct_single_engine._oellm_direct_single_engine = True
    generator_type.__init__ = direct_single_engine
    return True


def patch_skyrl_harbor_generator_module(module: ModuleType) -> bool:
    return wrap_skyrl_harbor_direct_single_engine(module.HarborGenerator)


def wrap_harbor_vllm_token_extraction(llm_type: type[Any]) -> bool:
    """Preserve vLLM token IDs across LiteLLM response-layout variants.

    LiteLLM versions have represented OpenAI-compatible extension fields as
    direct attributes, choice provider fields, or message provider fields.
    Harbor v0.22.0 checks only one of those layouts. Keep the upstream method
    as the first choice, then search the other lossless locations.
    """
    original = llm_type._extract_token_ids
    if getattr(original, "_oellm_vllm_token_layouts", False):
        return False

    @wraps(original)
    def compatible_extract(self: Any, response: Any) -> tuple[list[int] | None, list[int] | None]:
        prompt_ids, completion_ids = original(self, response)
        prompt_ids = _integer_token_ids(prompt_ids)
        completion_ids = _integer_token_ids(completion_ids)

        response_provider = _field(response, "provider_specific_fields") or {}
        prompt_candidates = (
            _field(response, "prompt_token_ids"),
            _field(response_provider, "prompt_token_ids"),
        )
        if prompt_ids is None:
            prompt_ids = next(
                (tokens for value in prompt_candidates if (tokens := _integer_token_ids(value)) is not None),
                None,
            )

        choices = _field(response, "choices") or []
        choice = choices[0] if choices else None
        message = _field(choice, "message") if choice is not None else None
        candidates = (
            _field(choice, "token_ids"),
            _field(_field(choice, "provider_specific_fields") or {}, "token_ids"),
            _field(message, "token_ids"),
            _field(_field(message, "provider_specific_fields") or {}, "token_ids"),
        )
        if completion_ids is None:
            completion_ids = next(
                (tokens for value in candidates if (tokens := _integer_token_ids(value)) is not None),
                None,
            )

        if prompt_ids is None or completion_ids is None:
            def keys(value: Any) -> list[str]:
                if isinstance(value, dict):
                    return sorted(str(key) for key in value)
                dump = getattr(value, "model_dump", None)
                if callable(dump):
                    dumped = dump(exclude_none=False)
                    if isinstance(dumped, dict):
                        return sorted(str(key) for key in dumped)
                return []

            self._logger.warning(
                "vLLM rollout token IDs missing after LiteLLM parsing: "
                "prompt=%s completion=%s response_keys=%s response_provider_keys=%s "
                "choice_keys=%s choice_provider_keys=%s message_keys=%s message_provider_keys=%s "
                "prompt_candidates=%s completion_candidates=%s",
                prompt_ids is not None,
                completion_ids is not None,
                keys(response),
                keys(response_provider),
                keys(choice),
                keys(_field(choice, "provider_specific_fields") or {}),
                keys(message),
                keys(_field(message, "provider_specific_fields") or {}),
                [_token_value_summary(value) for value in prompt_candidates],
                [_token_value_summary(value) for value in candidates],
            )
        return prompt_ids, completion_ids

    compatible_extract._oellm_vllm_token_layouts = True
    llm_type._extract_token_ids = compatible_extract
    return True


def patch_harbor_litellm_module(module: ModuleType) -> bool:
    return wrap_harbor_vllm_token_extraction(module.LiteLLM)


def wrap_swerl_create_backend(module: ModuleType) -> bool:
    """Keep prepared-Apptainer defaults away from the plain backend."""
    original = module.create_backend
    if getattr(original, "_oellm_filters_prepared_kwargs", False):
        return False

    @wraps(original)
    def compatible_create_backend(backend_type: str, *args: Any, **kwargs: Any) -> Any:
        if backend_type == "slurm_apptainer":
            from oellm_rlvr.slurm_sandbox import SlurmApptainerBackend

            return SlurmApptainerBackend(*args, **kwargs)
        if backend_type != "prepared_apptainer":
            kwargs = {key: value for key, value in kwargs.items() if key not in PREPARED_ONLY_BACKEND_KWARGS}
        return original(backend_type, *args, **kwargs)

    compatible_create_backend._oellm_filters_prepared_kwargs = True
    module.create_backend = compatible_create_backend
    return True


def patch_wiki_search_tool(module: ModuleType) -> bool:
    """Register the offline Wikipedia tools (oellm_rlvr.wiki_search) in open-instruct's ``TOOL_REGISTRY``:
    ``wiki_search`` (search), ``open_page`` (read an article part by part) and ``find_in_page`` (matching passages).
    Config: ``api_endpoint`` (the search server's URL for that tool), ``num_results``, ``timeout``. grpo_fast imports
    the registry dict by name, so the entries are added to that same dict."""
    if "wiki_search" in getattr(module, "TOOL_REGISTRY", {}):
        return False
    from dataclasses import dataclass, make_dataclass

    from oellm_rlvr.wiki_search import TOOLS, browse_tool_class

    for name in TOOLS:
        tool = browse_tool_class(name, module.Tool, module.StepResult, module.coerce_args, module.make_api_request,
                                 module.log_env_call)
        camel = "".join(part.title() for part in name.split("_"))
        tool.__name__ = tool.__qualname__ = f"{camel}Tool"
        path = {"wiki_search": "/search", "open_page": "/open", "find_in_page": "/find"}[name]
        config = dataclass(make_dataclass(f"{camel}ToolConfig", [("api_endpoint", str, f"http://127.0.0.1:18090{path}"),
                                                                ("num_results", int, 5), ("timeout", int, 10)],
                                          bases=(module.BaseEnvConfig,)))
        # Set after the dataclass is made: as a field, asdict(config) would pass it to the tool's __init__.
        config.tool_class = tool
        setattr(module, tool.__name__, tool)
        setattr(module, config.__name__, config)
        module.TOOL_REGISTRY[name] = config
    return True


# Tool-loop text for chat template v2.1 (qwen35-posttrain oellm_qwen3_two_stage_v2_1.jinja), default mode. The model's
# turn ends at <|im_end|> (no stop strings), so the observation opens with the newline the template puts after it; all
# results of one turn share one user turn, each as "\n<tool_response>\n...\n</tool_response>"; the next default-mode
# assistant turn is "<|im_start|>assistant\n". vLLM's stock "vllm_hermes" entry uses a "tool" role and other newlines.
OELLM_HERMES_PARSER = {
    "prefix": "\n<|im_start|>user",
    "tool": "\n<tool_response>\n{output}\n</tool_response>",
    "user": "\n{output}",
    "postfix": "<|im_end|>\n<|im_start|>assistant\n",
}


def patch_oellm_hermes_parser(module: ModuleType) -> bool:
    """Register ``vllm_hermes_oellm`` in open-instruct's ``VLLM_PARSERS``: the Hermes parser with the observation
    format of template v2.1 in default mode (tests/test_wiki_search.py checks it token for token)."""
    if "vllm_hermes_oellm" in getattr(module, "VLLM_PARSERS", {}):
        return False
    stock = module.VLLM_PARSERS["vllm_hermes"]
    module.VLLM_PARSERS["vllm_hermes_oellm"] = module.VllmParserConfig(
        import_path=stock.import_path,
        role_templates={"tool": OELLM_HERMES_PARSER["tool"], "user": OELLM_HERMES_PARSER["user"]},
        output_prefix=OELLM_HERMES_PARSER["prefix"],
        output_postfix=OELLM_HERMES_PARSER["postfix"],
    )
    return True


def eurl_score(prediction: str, contract: dict) -> float:
    """Reward for a european-rl typed task (github.com/BirgerMoell/european-rl): the environment's own scorer
    (`eurl.answers.score_answer`) on the row's answer spec, after the same mode rules as the EU task suites:
    default rows must contain no think tag, thinking rows exactly one closed trace."""
    import os
    import sys

    root = os.environ.get("OELLM_EUROPEAN_RL")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from eurl.answers import score_answer

    text = (prediction or "").replace("<|im_end|>", "")
    mode = contract.get("mode", "default")
    if mode == "default" and ("<think>" in text or "</think>" in text):
        return 0.0
    if mode == "thinking" and (text.count("</think>") != 1 or "<think>" in text.split("</think>", 1)[1]):
        return 0.0
    return float(score_answer(contract["spec"], text)["reward"])


def patch_eurl_verifier(module: ModuleType) -> bool:
    """Register the ``eurl_typed`` verifier (european-rl typed-answer environments; label = the exported
    ground truth with ``spec`` and ``mode``). Needs OELLM_EUROPEAN_RL pointing at a european-rl checkout."""
    if getattr(module, "_oellm_eurl_verifier", False):
        return False

    class EurlTypedVerifier(module.VerifierFunction):
        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__("eurl_typed", verifier_config=verifier_config, weight=1.0)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            try:
                contract = json.loads(label) if isinstance(label, str) else label
                reward = eurl_score(prediction, contract)
            except (KeyError, TypeError, ValueError) as error:
                return module.VerificationResult(score=0.0, reasoning=f"invalid eurl_typed label: {error}")
            return module.VerificationResult(score=reward)

    module.EurlTypedVerifier = EurlTypedVerifier
    module._oellm_eurl_verifier = True
    return True


def patch_result_age_limit(module: ModuleType) -> bool:
    """open_instruct.data_loader: the stale-result limit from OELLM_MAX_RESULT_AGE_STEPS instead of async_steps.

    TMAX tags each prompt's results with the policy version under which their requests were submitted. It drops
    them, and replaces the prompt, when that version is more than ``async_steps`` updates behind the training step.
    A group finishes with its longest answer, so the dropped groups are the ones with long answers. In a 20-update
    RLAIF run with async_steps 2 (job 24017952), 67 of 387 finished groups were dropped. Training then saw no
    answer above 2,246 tokens and no truncated one, while the evaluation (never dropped) had a 726-token mean and
    2 of 76 answers at the 8,192 limit. A long answer is not mostly old: with in-flight updates, most of its tokens
    come from recent weights, and the loss uses vLLM's per-token log-probabilities of the policy that generated
    them. The limit applies where TMAX passes one, in the training batches; evaluation passes none.
    """
    if getattr(module, "_oellm_result_age_limit", None) is not None:
        return False
    raw = os.environ.get("OELLM_MAX_RESULT_AGE_STEPS", "")
    if not raw:
        return False
    limit = int(raw)
    if limit < 1:
        raise ValueError(f"OELLM_MAX_RESULT_AGE_STEPS must be at least 1, got {raw!r}")
    original = module.accumulate_inference_batches

    @wraps(original)
    def accumulate_inference_batches(*args, **kwargs):
        if kwargs.get("max_result_age_steps") is not None:
            kwargs["max_result_age_steps"] = limit
        return original(*args, **kwargs)

    module.accumulate_inference_batches = accumulate_inference_batches
    module._oellm_result_age_limit = limit
    return True


def patch_chunked_logprobs(module: ModuleType) -> bool:
    """open_instruct.grpo_utils: compute no-grad log-probabilities in shards of the sequence.

    ``forward_for_logprobs`` runs the whole model and gathers from the full logits. With ``--lm_head_fp32`` these
    are fp32: 24 GiB for a 24,576-token pack over Prelude's 263,168-token vocabulary. TMAX takes such no-grad
    passes for the reference model (the KL term), for the saved trainer log-probs and for the vLLM-vs-learner
    check. Once long answers reached training, a learner ran out of memory on that allocation (job 24018627).
    This version runs the backbone once, as TMAX's tiled loss does (``forward_for_liger_hidden_states``). It then
    applies the same, possibly fp32-patched, ``lm_head`` to each of ``OELLM_LOGPROB_SHARDS`` (default 8, as the
    tiled loss) pieces of the sequence. Each position's log-probability is therefore computed as before.

    Under ZeRO-3, ``lm_head.weight`` is gathered once for all shards and cast to fp32 once when ``lm_head_fp32``
    is active, avoiding ``shards`` redundant collective all-gathers and 4.3 GiB weight casts per pack.
    Non-ZeRO-3 models keep calling ``lm_head`` per piece. Passes with gradients, with entropy or with a
    context-parallel context use the original function.
    """
    if getattr(module, "_oellm_chunked_logprobs", False):
        return False
    import torch
    import torch.nn.functional as F

    shards = int(os.environ.get("OELLM_LOGPROB_SHARDS", "8"))
    if shards < 1:
        raise ValueError(f"OELLM_LOGPROB_SHARDS must be at least 1, got {shards}")
    original = module.forward_for_logprobs
    model_utils = module.model_utils

    @wraps(original)
    def forward_for_logprobs(model, query_responses, attention_mask, position_ids, pad_token_id, temperature,
                             return_entropy=False, cp_context=None):
        if torch.is_grad_enabled() or return_entropy or cp_context is not None:
            return original(model, query_responses, attention_mask, position_ids, pad_token_id, temperature,
                            return_entropy=return_entropy, cp_context=cp_context)
        if getattr(module, "_oellm_skip_policy_nograd_model", None) is model:
            module._oellm_pending_debug_deferred = True
            return (
                torch.empty(
                    (query_responses.shape[0], query_responses.shape[1] - 1),
                    dtype=torch.float32,
                    device=query_responses.device,
                ),
                None,
            )
        hidden = module.forward_for_liger_hidden_states(model, query_responses, attention_mask, position_ids)
        _, lm_head = module.get_causal_lm_backbone_and_lm_head(model)
        labels = query_responses[:, 1:].clone().to(hidden.device)
        labels[labels == pad_token_id] = 0
        lm_params = list(lm_head.parameters(recurse=False))
        is_zero3 = any(hasattr(param, "ds_id") for param in lm_params)
        parts = []
        if is_zero3 and isinstance(lm_head, torch.nn.Linear):
            import deepspeed

            use_fp32 = bool(getattr(lm_head, "_open_instruct_lm_head_fp32_patch", False))
            with deepspeed.zero.GatheredParameters(lm_params, enabled=True):
                weight = lm_head.weight.float() if use_fp32 else lm_head.weight
                bias = getattr(lm_head, "bias", None)
                if use_fp32 and isinstance(bias, torch.Tensor):
                    bias = bias.float()
                for hidden_part, label_part in zip(
                    torch.tensor_split(hidden, shards, dim=1),
                    torch.tensor_split(labels, shards, dim=1),
                ):
                    if hidden_part.shape[1] == 0:
                        parts.append(
                            torch.empty(
                                (hidden_part.shape[0], 0),
                                dtype=weight.dtype,
                                device=hidden_part.device,
                            )
                        )
                        continue
                    logits = F.linear(hidden_part.float() if use_fp32 else hidden_part, weight, bias)
                    if temperature != 1.0:
                        logits.div_(temperature)
                    parts.append(model_utils.log_softmax_and_gather(logits, label_part))
                    del logits
                del weight, bias
        else:
            for hidden_part, label_part in zip(
                torch.tensor_split(hidden, shards, dim=1),
                torch.tensor_split(labels, shards, dim=1),
            ):
                logits = lm_head(hidden_part)       # one call per piece on every rank, empty pieces included
                if temperature != 1.0:
                    logits.div_(temperature)
                parts.append(model_utils.log_softmax_and_gather(logits, label_part))
                del logits
        del hidden
        return torch.cat(parts, dim=1), None

    module.forward_for_logprobs = forward_for_logprobs
    module._oellm_chunked_logprobs = True
    return True


# ------------------------------------------------------------------- learned reward model (RLAIF, docs/rlaif.md)

RM_VERIFIER = "reward_model"
_RM: dict[str, Any] = {}   # per process (each vLLM engine actor): client, policy tokenizer, settings, counters


class RewardModelGroupError(Exception):
    """A group of samples that was not scored. ``kind`` is ``infra`` (servers) or ``data`` (label, prompt, 4xx)."""

    def __init__(self, status: str, detail: str, kind: str = "infra") -> None:
        super().__init__(detail)
        self.status, self.kind = status, kind


def _rm_env(name: str, default: float) -> float:
    value = os.environ.get(name, "")
    return float(value) if value.strip() else float(default)


def reward_model_state(logger: Any = None) -> dict[str, Any]:
    """This process's reward-model client, policy tokenizer and settings, made once from the OELLM_RM_* environment
    (exported by the rendered job, docs/rlaif.md)."""
    if not _RM:
        import collections
        import logging

        from transformers import AutoTokenizer

        from oellm_rlvr.reward_model import RewardClient, policy_stop_ids

        policy = os.environ["OELLM_RM_POLICY_TOKENIZER"]
        tokenizer = AutoTokenizer.from_pretrained(policy)
        _RM.update(
            logger=logger or logging.getLogger("oellm_rlvr.reward_model"),
            client=RewardClient(registry=os.environ["OELLM_RM_REGISTRY"],
                                token_file=os.environ.get("OELLM_RM_TOKEN_FILE"),
                                timeout=_rm_env("OELLM_RM_TIMEOUT", 1200)),
            tokenizer=tokenizer,
            stop_ids=policy_stop_ids(tokenizer, policy),
            truncated=_rm_env("OELLM_RM_TRUNCATED_REWARD", -4),
            no_answer=_rm_env("OELLM_RM_NO_ANSWER_REWARD", -4),
            not_scored=_rm_env("OELLM_RM_NOT_SCORED_REWARD", 0),
            deadline=_rm_env("OELLM_RM_DEADLINE_SECONDS", 1800),
            breaker=int(_rm_env("OELLM_RM_BREAKER_FAILURES", 10)),
            recent=collections.deque(maxlen=int(_rm_env("OELLM_RM_BREAKER_WINDOW", 50))),
            counts=collections.Counter(),
            fatal_file=os.environ.get("OELLM_RM_FATAL_FILE") or None,
            fatal_written=False,
        )
    return _RM


def _rm_fatal(st: dict[str, Any], status: str, detail: str) -> None:
    """Ask the job's watchdog to stop the run (it watches OELLM_RM_FATAL_FILE)."""
    st["logger"].error("reward_model: stopping the run (%s): %s", status, detail[:500])
    if st.get("fatal_file") and not st.get("fatal_written"):
        from pathlib import Path

        record = {"status": status, "detail": detail[:2000], "counts": dict(st["counts"]), "pid": os.getpid(),
                  "host": socket.gethostname(), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        try:
            Path(st["fatal_file"]).write_text(json.dumps(record))
            st["fatal_written"] = True
        except OSError as error:
            st["logger"].error("reward_model: cannot write %s: %r", st["fatal_file"], error)


def _rm_label(ground_truth: Any, dataset: Any) -> Any:
    """The ``reward_model`` entry of a row (TMAX wraps a scalar ground truth and dataset into aligned lists)."""
    if isinstance(dataset, str):
        return ground_truth if dataset.lower() == RM_VERIFIER else None
    for gt, ds in zip(ground_truth if isinstance(ground_truth, (list, tuple)) else [ground_truth], dataset or []):
        if str(ds).lower() == RM_VERIFIER:
            return gt
    return None


def reward_model_contract(label: Any) -> tuple[list[dict[str, str]], str]:
    """-> (conversation, mode) from a ``reward_model`` label: JSON ``{"messages": [...], "mode": ...}``."""
    try:
        contract = json.loads(label) if isinstance(label, str) else label
        messages = [{"role": m["role"], "content": m["content"]} for m in contract["messages"]]
        mode = contract.get("mode", "default")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise RewardModelGroupError("bad_label", f"{error!r}: {str(label)[:200]}", "data") from None
    if mode not in ("default", "thinking"):
        raise RewardModelGroupError("bad_label", f"unknown mode {mode!r}", "data")
    if not messages or messages[-1]["role"] != "user" or not all(
            isinstance(m["role"], str) and isinstance(m["content"], str) for m in messages):
        raise RewardModelGroupError("bad_label", "the conversation must be text turns ending with the user", "data")
    return messages, mode


def flatten_conversation(messages: Sequence[dict]) -> str:
    """TMAX's RAW_PROMPT_KEY (rlvr_tokenize_v3): the conversation the policy was prompted with, as text."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


async def _rm_score_group(st: dict[str, Any], label: Any, rows: list[int], responses: Sequence,
                          finish_reasons: Sequence, queries: Sequence | None) -> dict[int, dict[str, Any]]:
    """Rewards and diagnostics of one group (the samples of one prompt); raises RewardModelGroupError."""
    import math

    from oellm_rlvr.reward_model import RewardRequestRejected, extract_answer

    messages, mode = reward_model_contract(label)
    if queries is not None:
        flat = flatten_conversation(messages)
        if any(queries[i] is not None and queries[i] != flat for i in rows):
            raise RewardModelGroupError(
                "prompt_mismatch", "the policy's prompt differs from the label's conversation (an added system "
                "prompt or a changed conversation?)", "data")
    info: dict[int, dict[str, Any]] = {}
    answers: dict[int, str | None] = {}
    mode_tag = "thinking" if mode == "thinking" else "direct"
    is_thinking = int(mode == "thinking")
    require_nonempty_think = os.environ.get("OELLM_RM_REQUIRE_NONEMPTY_THINK", "").strip().lower() in (
        "1", "true", "yes", "on"
    )
    for i in rows:
        answers[i], status = extract_answer(
            responses[i], finish_reasons[i] == "stop", st["tokenizer"],
            st["stop_ids"], "</think>" if mode == "thinking" else None,
            require_nonempty_think=require_nonempty_think,
        )
        is_trunc = int(status == "truncated")
        is_no_ans = int(status in ("unclosed_think", "think_tag", "empty_think"))
        row_info: dict[str, Any] = {
            "rm_status": status, "rm_truncated": is_trunc, "rm_no_answer": is_no_ans,
            "rm_is_thinking": is_thinking, "rm_think_tag": int(status == "think_tag"),
            f"rm_truncated_{mode_tag}": is_trunc, f"rm_no_answer_{mode_tag}": is_no_ans,
            f"rm_resp_tokens_{mode_tag}": len(responses[i]),
        }
        if mode == "thinking":
            row_info["rm_unclosed_think"] = int(status == "unclosed_think")
            row_info["rm_empty_think"] = int(status == "empty_think")
            if status in ("ok", "empty_think"):
                end_ids = st.get("think_end_ids")
                if end_ids is None:
                    end_ids = st["tokenizer"].encode("</think>", add_special_tokens=False)
                    st["think_end_ids"] = end_ids
                r_ids = list(responses[i])
                k = next((j for j in range(len(r_ids) - len(end_ids) + 1) if r_ids[j:j + len(end_ids)] == end_ids), -1) if end_ids else -1
                if k >= 0:
                    trace_txt = st["tokenizer"].decode(r_ids[:k], skip_special_tokens=False).replace("<think>", "").strip()
                    row_info["rm_nonempty_think"] = int(bool(trace_txt))
                    row_info["rm_think_tokens"] = k + len(end_ids)
        info[i] = row_info
    todo = sorted({a for a in answers.values() if a is not None})     # identical answers are scored once
    scores: dict[str, tuple[float, int, int, int]] = {}
    t0, attempt = time.monotonic(), 0
    while todo:
        attempt += 1
        remaining = st["deadline"] - (time.monotonic() - t0)
        try:
            out = await asyncio.wait_for(st["client"].ascore([{"messages": messages, "answer": a} for a in todo]),
                                         timeout=max(1.0, remaining))
        except RewardRequestRejected as error:            # HTTP 4xx: the items or the token are wrong
            raise RewardModelGroupError("rejected", repr(error), "data") from None
        except Exception as error:                        # no servers yet, connection, timeout, 5xx
            if time.monotonic() - t0 >= st["deadline"]:
                raise RewardModelGroupError("unavailable", f"after {attempt} attempts: {error!r}") from None
            st["logger"].warning("reward_model: scoring attempt %d failed, retrying: %r", attempt, error)
            await asyncio.sleep(min(60.0, 5.0 * attempt, max(0.0, st["deadline"] - (time.monotonic() - t0))))
            continue
        rewards = [float(r) for r in out["rewards"]]
        if not all(math.isfinite(r) for r in rewards):
            raise RewardModelGroupError("bad_score", f"non-finite rewards {rewards}")
        cached = out.get("cached") or [0] * len(todo)
        tokens = out.get("tokens") or [0] * len(todo)
        scores = {a: (r, int(bool(c)), int(t or 0), int(h or 0))
                  for a, r, c, t, h in zip(todo, rewards, out["cut"], tokens, cached)}
        break
    latency = time.monotonic() - t0
    for i in rows:
        if answers[i] is None:
            r_unscored = st["truncated"] if info[i]["rm_truncated"] else st["no_answer"]
            info[i]["rm_reward"] = r_unscored
            info[i][f"rm_reward_{mode_tag}"] = r_unscored
            info[i][f"rm_scored_{mode_tag}"] = 0
            continue
        reward, cut, tokens, cached = scores[answers[i]]
        info[i].update(rm_reward=reward, rm_raw=reward, rm_scored=1, rm_cut=cut, rm_tokens=tokens,
                       rm_cached_fraction=cached / tokens if tokens else 0.0, rm_latency_s=latency,
                       rm_attempts=attempt, **{f"rm_reward_{mode_tag}": reward, f"rm_raw_{mode_tag}": reward,
                                               f"rm_scored_{mode_tag}": 1})
    return info


async def score_reward_model_samples(responses: Sequence, ground_truths: Sequence, datasets: Sequence,
                                     finish_reasons: Sequence, infos: Any, queries: Sequence | None = None) -> None:
    """Score the ``reward_model`` samples of one TMAX reward call (the samples of one prompt) and write each
    sample's reward and diagnostics into ``infos.rollout_states[i]["info"]``: the ``reward_model`` verifier
    returns ``rm_reward``, TMAX logs the numeric values as ``env/reward_model/*`` and saves them with the rollouts.

    Never raises: an exception here would kill the engine's completion worker, and the run would hang. A group
    that cannot be scored gets ``OELLM_RM_NOT_SCORED_REWARD`` for every sample (no advantage, so no update from
    it) and counts as an error: a data error (bad label, changed prompt, rejected request) stops the run through
    ``OELLM_RM_FATAL_FILE`` at once, server errors after ``OELLM_RM_BREAKER_FAILURES`` of the last
    ``OELLM_RM_BREAKER_WINDOW`` groups."""
    try:
        await _score_reward_model_samples(responses, ground_truths, datasets, finish_reasons, infos, queries)
    except Exception as error:     # a bug here: the verifier finds no score and stops the run through the watchdog
        import logging

        logging.getLogger("oellm_rlvr.reward_model").exception("reward_model: scoring hook failed: %r", error)


async def _score_reward_model_samples(responses: Sequence, ground_truths: Sequence, datasets: Sequence,
                                      finish_reasons: Sequence, infos: Any, queries: Sequence | None) -> None:
    labels: dict[str, tuple[Any, list[int]]] = {}
    for i in range(len(responses)):
        label = _rm_label(ground_truths[i], datasets[i])
        if label is not None:
            key = label if isinstance(label, str) else json.dumps(label, sort_keys=True, default=str)
            labels.setdefault(key, (label, []))[1].append(i)
    if not labels:
        return
    st = reward_model_state()
    states = getattr(infos, "rollout_states", None)
    if not isinstance(states, list) or len(states) != len(responses) or len({id(x) for x in states}) != len(states):
        # TMAX's fallback ([{}] * n) would share one dict between samples: give every sample its own
        states = [dict(x) if isinstance(x, dict) else {} for x in (states or [])]
        states += [{} for _ in range(len(responses) - len(states))]
        infos.rollout_states = states

    async def one(label: Any, rows: list[int]) -> dict[int, dict[str, Any]]:
        try:
            info = await _rm_score_group(st, label, rows, responses, finish_reasons, queries)
            st["recent"].append(0)
            return info
        except Exception as error:
            if isinstance(error, RewardModelGroupError):
                status, kind = error.status, error.kind
            else:
                status, kind = "hook_error", "infra"
            st["counts"][status] += 1
            st["recent"].append(1)
            st["logger"].error("reward_model: group of %d samples not scored (%s): %s", len(rows), status,
                               str(error)[:500])
            if kind == "data":
                _rm_fatal(st, status, str(error))
            elif sum(st["recent"]) >= st["breaker"]:
                _rm_fatal(st, "breaker", f"{sum(st['recent'])} of the last {len(st['recent'])} groups not scored; "
                          f"last: {status}: {error}")
            return {i: {"rm_reward": st["not_scored"], "rm_status": status, f"rm_{kind}_error": 1} for i in rows}

    results = await asyncio.gather(*(one(label, rows) for label, rows in labels.values()))
    st["counts"]["groups"] += len(results)
    errors = sum(v for k, v in st["counts"].items() if k != "groups")
    for info in results:
        for i, values in info.items():
            # only "info": TMAX's reward function and masks read "rewards" and "done"
            if not isinstance(states[i].get("info"), dict):
                states[i]["info"] = {}
            states[i]["info"].update({"env_name": RM_VERIFIER, "rm_scored": 0, "rm_infra_error": 0,
                                      "rm_data_error": 0, "rm_errors_total": errors, **values})


def patch_reward_model_verifier(module: ModuleType) -> bool:
    """Register ``reward_model``, a learned reward model's score as the reward (RLAIF, docs/rlaif.md).

    Label (the row's ground truth): JSON ``{"messages": [...], "mode": "default" | "thinking"}``, the conversation
    exactly as the policy saw it and the row's answer mode. ``RewardConfig.build`` is wrapped so that each reward
    call (the samples of one prompt) is first scored with one request to the reward servers, which sees the whole
    group and vLLM's finish reasons (``score_reward_model_samples``); the verifier then returns the reward written
    into the sample's rollout state. Outputs without an answer get fixed rewards: ``OELLM_RM_TRUNCATED_REWARD``
    (cut by the budget) and ``OELLM_RM_NO_ANSWER_REWARD`` (unclosed trace, think tag in the answer). The verifier
    weight is ``OELLM_RM_WEIGHT`` (default 1), read where the verifiers are built.
    """
    if getattr(module, "_oellm_reward_model_verifier", False):
        return False
    weight = _rm_env("OELLM_RM_WEIGHT", 1.0)

    class RewardModelVerifier(module.VerifierFunction):
        # Stateless: Ray pickles this patch-local class by value into every vLLM actor.
        def __init__(self, verifier_config: Any = None) -> None:
            super().__init__(RM_VERIFIER, verifier_config=verifier_config, weight=weight)

        def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            info = (rollout_state or {}).get("info") or {}
            if "rm_reward" not in info:
                # The RewardConfig.build hook did not run in this process: a setup error. Stop the run through
                # the watchdog instead of raising, which would kill the engine's completion worker.
                detail = ("reward_model sample without a group score: the RewardConfig.build hook is missing in "
                          f"this process (pid {os.getpid()}); is OELLM_PATCH_REWARD_MODEL_VERIFIER=1 set for Ray?")
                fatal = os.environ.get("OELLM_RM_FATAL_FILE")
                if not fatal:
                    raise RuntimeError(detail)
                module.logger.error(detail)
                if not os.path.exists(fatal):
                    with open(fatal, "w") as f:
                        json.dump({"status": "hook_missing", "detail": detail}, f)
                return module.VerificationResult(score=0.0, reasoning="hook_missing")
            return module.VerificationResult(score=float(info["rm_reward"]), reasoning=str(info.get("rm_status")))

        async def async_call(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            return self(tokenized_prediction, prediction, label, query, rollout_state)     # no executor hop

    RewardModelVerifier.__name__ = "RewardModelVerifier"
    module.RewardModelVerifier = RewardModelVerifier

    original_build = module.RewardConfig.build

    @wraps(original_build)
    def build(self: Any) -> Any:
        reward_fn = original_build(self)
        if RM_VERIFIER not in self.verifier_functions:
            return reward_fn
        # load the tokenizer and the client here (actor start), not on the engine's event loop
        reward_model_state(getattr(module, "logger", None))

        async def reward_fn_with_reward_model(responses, decoded_responses, ground_truths, datasets, finish_reasons,
                                              infos, queries=None):
            await score_reward_model_samples(responses, ground_truths, datasets, finish_reasons, infos, queries)
            return await reward_fn(responses, decoded_responses, ground_truths, datasets, finish_reasons, infos,
                                   queries)

        return reward_fn_with_reward_model

    module.RewardConfig.build = build
    module._oellm_reward_model_verifier = True
    return True


# ------------------------------------------- balanced LPT packing, fast tiled GRPO, packed sync, ZeRO-3 ref


def pack_sequences_balanced(
    queries: list[list[int]],
    responses: list[list[int]],
    masks: list[list[int]],
    pack_length: int,
    pad_token_id: int,
    vllm_logprobs: list[list[float]],
    rollout_sample_ids: list[int] | None = None,
    model_steps: list[int | None] | None = None,
    min_num_batches: int = 1,
    mask_tool_use: bool = False,
) -> Any:
    """Longest-Processing-Time (LPT) balanced sequence packer for ``open_instruct.rl_utils.pack_sequences``.

    Upstream greedy packing sets ``effective_pack_length = min(total_tokens // dp_world_size, pack_length)``,
    which routinely produces ``k * dp_world_size + r`` packs (with ``r`` in ``1..dp_world_size-1``). Downstream
    ``prepare_collated_data_for_workers`` then silently truncates the trailing ``r`` packs (dropping ~10-16% of
    RLAIF training samples and splitting prompt groups) and leaves ranks imbalanced by up to 1.4x.

    This packer bins sequences from longest to shortest into ``k * min_num_batches`` bins (an exact multiple of
    ``dp_world_size``), keeping every pack <= ``pack_length`` (unless a single sample exceeds ``pack_length``)
    and balancing total token load across ranks so zero samples are dropped and rank skew stays minimal.
    """
    import torch
    from open_instruct.rl_utils import PackedSequences, reset_position_ids

    assert not any(pad_token_id in query for query in queries)
    if rollout_sample_ids is None:
        rollout_sample_ids = list(range(len(queries)))
    assert len(rollout_sample_ids) == len(queries)
    if model_steps is None:
        model_steps = [None] * len(queries)
    assert len(model_steps) == len(queries)

    items: list[dict[str, Any]] = []
    for i in range(len(queries)):
        query = [t for t in queries[i] if t != pad_token_id]
        raw_lp = vllm_logprobs[i]
        assert len(raw_lp) == len(responses[i]), (
            f"Response {i}: logprobs length ({len(raw_lp)}) != response length ({len(responses[i])})"
        )
        f_resp: list[int] = []
        f_mask: list[int] = []
        f_lp: list[float] = []
        for token, mval, lp in zip(responses[i], masks[i], raw_lp):
            if token != pad_token_id:
                f_resp.append(token)
                f_mask.append(mval)
                f_lp.append(lp)
        qr = query + f_resp
        comb_lp = [float("nan")] * len(query) + f_lp
        items.append(
            {
                "orig_idx": i,
                "len": len(qr),
                "query_len": len(query),
                "resp_len": len(f_resp),
                "qr": qr,
                "lp": comb_lp,
                "mask": f_mask,
                "sample_id": rollout_sample_ids[i],
                "model_step": -1 if model_steps[i] is None else int(model_steps[i]),
            }
        )

    if not items:
        return PackedSequences(
            query_responses=[],
            attention_masks=[],
            position_ids=[],
            response_masks=[],
            original_responses=responses,
            prompt_masks=[],
            rollout_sample_ids=[],
            model_steps=[],
            num_actions=[],
            packed_seq_lens=[],
            dones=[],
            vllm_logprobs=[],
        )

    sorted_items = sorted(items, key=lambda x: x["len"], reverse=True)
    stride = max(1, int(min_num_batches))
    total_tokens = sum(x["len"] for x in sorted_items)
    min_k = max(1, math.ceil(total_tokens / max(1, stride * pack_length)))
    num_bins = min_k * stride
    if num_bins > len(sorted_items):
        num_bins = (len(sorted_items) // stride) * stride or len(sorted_items)

    while True:
        bins: list[list[dict[str, Any]]] = [[] for _ in range(num_bins)]
        bin_lens = [0] * num_bins
        ok = True
        for item in sorted_items:
            best_b = -1
            best_len = 1 << 60
            for b in range(num_bins):
                bl = bin_lens[b]
                if (bl == 0 or bl + item["len"] <= pack_length) and bl < best_len:
                    best_len = bl
                    best_b = b
            if best_b < 0:
                ok = False
                break
            bins[best_b].append(item)
            bin_lens[best_b] += item["len"]
        if ok and all(len(b) > 0 for b in bins):
            break
        if num_bins + stride > len(sorted_items):
            bins = [[] for _ in range(num_bins)]
            bin_lens = [0] * num_bins
            for item in sorted_items:
                best_b = min(range(num_bins), key=lambda b: bin_lens[b])
                bins[best_b].append(item)
                bin_lens[best_b] += item["len"]
            bins = [b for b in bins if b]
            break
        num_bins += stride

    # prepare_collated_data_for_workers assigns contiguous slices [B*r : B*(r+1)] to rank r.
    # When B > 1, balance total tokens across ranks as well by distributing bins LPT-wise into
    # stride rank buckets of size B.
    if stride > 1 and len(bins) >= 2 * stride and len(bins) % stride == 0:
        packs_per_rank = len(bins) // stride
        ranked_bins = sorted(bins, key=lambda b: sum(it["len"] for it in b), reverse=True)
        rank_buckets: list[list[list[dict[str, Any]]]] = [[] for _ in range(stride)]
        rank_loads = [0] * stride
        for b in ranked_bins:
            r = min(
                (idx for idx in range(stride) if len(rank_buckets[idx]) < packs_per_rank),
                key=lambda idx: rank_loads[idx],
            )
            rank_buckets[r].append(b)
            rank_loads[r] += sum(it["len"] for it in b)
        bins = [b for bucket in rank_buckets for b in bucket]

    query_responses = []
    attention_masks = []
    response_masks = []
    prompt_masks = []
    packed_sample_ids = []
    packed_model_steps = []
    dones = []
    num_actions = []
    packed_seq_lens = []
    packed_vllm_logprobs = []

    for b in bins:
        cur_data: list[int] = []
        cur_rm: list[int] = []
        cur_pm: list[int] = []
        cur_sid: list[int] = []
        cur_ms: list[int] = []
        cur_am: list[int] = []
        cur_na: list[int] = []
        cur_sl: list[int] = []
        cur_dn: list[int] = []
        cur_lp: list[float] = []
        for local_pos, it in enumerate(b, start=1):
            i = it["orig_idx"]
            qlen = it["query_len"]
            rlen = it["resp_len"]
            slen = it["len"]
            cur_data.extend(it["qr"])
            cur_lp.extend(it["lp"])
            cur_na.append(rlen)
            cur_sl.append(slen)
            rm_resp = [i + 1 if m else 0 for m in it["mask"]] if mask_tool_use else [i + 1] * rlen
            cur_rm.extend([0] * qlen + rm_resp)
            cur_pm.extend([1] * qlen + [0] * rlen)
            cur_sid.extend([it["sample_id"]] * slen)
            cur_ms.extend([it["model_step"]] * slen)
            cur_am.extend([local_pos] * slen)
            cur_dn.extend(([0] * (slen - 1) + [i + 1]) if slen > 0 else [])
        query_responses.append(cur_data)
        response_masks.append(cur_rm)
        prompt_masks.append(cur_pm)
        packed_sample_ids.append(cur_sid)
        packed_model_steps.append(cur_ms)
        attention_masks.append(cur_am)
        num_actions.append(cur_na)
        packed_seq_lens.append(cur_sl)
        dones.append(cur_dn)
        packed_vllm_logprobs.append(cur_lp)

    attention_masks_list = [torch.tensor(t) for t in attention_masks]
    return PackedSequences(
        query_responses=[torch.tensor(t) for t in query_responses],
        attention_masks=attention_masks_list,
        position_ids=[reset_position_ids(t.unsqueeze(0)).squeeze(0) for t in attention_masks_list],
        response_masks=[torch.tensor(t, dtype=torch.long) for t in response_masks],
        original_responses=responses,
        prompt_masks=[torch.tensor(t, dtype=torch.long) for t in prompt_masks],
        rollout_sample_ids=[torch.tensor(t, dtype=torch.long) for t in packed_sample_ids],
        model_steps=[torch.tensor(t, dtype=torch.long) for t in packed_model_steps],
        num_actions=[torch.tensor(t) for t in num_actions],
        packed_seq_lens=[torch.tensor(t) for t in packed_seq_lens],
        dones=[torch.tensor(t) for t in dones],
        vllm_logprobs=[torch.tensor(t, dtype=torch.float) for t in packed_vllm_logprobs],
    )


def patch_balanced_packing(module: ModuleType) -> bool:
    """Replace ``pack_sequences`` on ``open_instruct.rl_utils`` and ``open_instruct.data_loader``."""
    if getattr(module, "_oellm_balanced_packing", False):
        return False
    if not hasattr(module, "pack_sequences"):
        return False
    module.pack_sequences = pack_sequences_balanced
    module._oellm_balanced_packing = True
    return True


def wrap_zero3_ref_policy_checkpoint(actor_type: Any) -> bool:
    """Fix ``PolicyTrainerRayProcess.save_checkpoint_state`` for ZeRO-3 ``ref_policy``.

    Upstream calls ``self.ref_policy.module.state_dict()`` on rank 0 without gathering ZeRO-3 parameters,
    writing empty 0-element placeholder tensors and marking ``ref_policy_saved = True``.
    - When the reference policy is frozen (``ref_policy_update_freq is None or alpha <= 0``), skip saving it
      entirely so resume cleanly reloads the base model weights from ``model_name_or_path``.
    - When Polyak updates are active under ZeRO-3, gather every parameter cleanly before saving on rank 0.
    """
    original = getattr(actor_type, "save_checkpoint_state", None)
    if original is None or getattr(original, "_oellm_zero3_ref_checkpoint", False):
        return False

    @wraps(original)
    def safe_save_checkpoint_state(self: Any, checkpoint_state_dir: str, client_state: dict[str, Any]) -> None:
        if not getattr(self.args, "load_ref_policy", False):
            return original(self, checkpoint_state_dir, client_state)

        ref_updates = (
            getattr(self.args, "ref_policy_update_freq", None) is not None
            and float(getattr(self.args, "alpha", 0.0)) > 0.0
        )
        if not ref_updates:
            self.args.load_ref_policy = False
            try:
                return original(self, checkpoint_state_dir, client_state)
            finally:
                self.args.load_ref_policy = True

        if getattr(self.args, "deepspeed_stage", 0) != 3:
            return original(self, checkpoint_state_dir, client_state)

        import deepspeed
        import torch

        ref_policy_dir = os.path.join(checkpoint_state_dir, "ref_policy")
        if self.rank == 0:
            os.makedirs(ref_policy_dir, exist_ok=True)
        model_to_save = self.ref_policy.module if hasattr(self.ref_policy, "module") else self.ref_policy
        gathered: dict[str, torch.Tensor] = {}
        for key, param in model_to_save.named_parameters():
            with deepspeed.zero.GatheredParameters([param], enabled=hasattr(param, "ds_id")):
                if self.rank == 0:
                    gathered[key] = param.data.detach().cpu().clone()
        if self.rank == 0:
            persistent_keys = set(model_to_save.state_dict().keys())
            for key, buf in model_to_save.named_buffers():
                if key in persistent_keys and key not in gathered:
                    gathered[key] = buf.data.detach().cpu().clone()
            torch.save(gathered, os.path.join(ref_policy_dir, "pytorch_model.bin"))
        client_state["ref_policy_saved"] = True

        self.args.load_ref_policy = False
        try:
            return original(self, checkpoint_state_dir, client_state)
        finally:
            self.args.load_ref_policy = True

    safe_save_checkpoint_state._oellm_zero3_ref_checkpoint = True
    actor_type.save_checkpoint_state = safe_save_checkpoint_state
    return True


def patch_zero3_ref_policy_save_module(module: ModuleType) -> bool:
    """Install the ZeRO-3 ``ref_policy`` checkpoint save fix on ``open_instruct.grpo_fast``."""
    actor_type = _ray_actor_target(module.PolicyTrainerRayProcess)
    return wrap_zero3_ref_policy_checkpoint(actor_type)


def patch_zero3_ref_policy_load(module: ModuleType) -> bool:
    """Gather ZeRO-3 parameters inside ``open_instruct.model_utils.maybe_load_checkpoint``."""
    original = getattr(module, "maybe_load_checkpoint", None)
    if original is None or getattr(original, "_oellm_zero3_ref_load", False):
        return False

    @wraps(original)
    def safe_maybe_load_checkpoint(
        model: Any,
        checkpoint_path: str,
        device: Any,
        rank: int,
        throw_on_error: bool = True,
    ) -> None:
        target = model.module if hasattr(model, "module") else model
        is_zero3 = any(hasattr(param, "ds_id") for param in target.parameters())
        if not is_zero3:
            return original(model, checkpoint_path, device, rank, throw_on_error=throw_on_error)

        import deepspeed
        import torch

        def _load_zero3() -> None:
            state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True) if rank == 0 else None
            missing: list[str] = []
            for name, param in target.named_parameters():
                with deepspeed.zero.GatheredParameters([param], modifier_rank=0, enabled=hasattr(param, "ds_id")):
                    if rank == 0:
                        assert state_dict is not None
                        if name not in state_dict:
                            missing.append(name)
                        else:
                            src = state_dict[name]
                            if tuple(src.shape) != tuple(param.shape):
                                raise RuntimeError(
                                    f"ZeRO-3 checkpoint shape mismatch for {name}: {tuple(src.shape)} vs {tuple(param.shape)}"
                                )
                            param.data.copy_(src.to(device=param.device, dtype=param.dtype))
            if rank == 0 and missing:
                raise RuntimeError(f"ZeRO-3 checkpoint missing {len(missing)} parameter(s), e.g. {missing[:3]}")
            if rank == 0 and state_dict is not None:
                for name, buf in target.named_buffers():
                    if name in state_dict:
                        buf.data.copy_(state_dict[name].to(device=buf.device, dtype=buf.dtype))
            if torch.distributed.is_initialized():
                for _, buf in target.named_buffers():
                    if buf.is_cuda:
                        torch.distributed.broadcast(buf.data, src=0)
            module.logger.info(f"{rank=}: Loaded ZeRO-3 checkpoint from {checkpoint_path}")

        if throw_on_error:
            _load_zero3()
        else:
            try:
                _load_zero3()
            except Exception as exc:
                module.logger.error(
                    f"{rank=}: Falling back to base reference; failed to load ZeRO-3 checkpoint {checkpoint_path}: {exc}"
                )

    safe_maybe_load_checkpoint._oellm_zero3_ref_load = True
    module.maybe_load_checkpoint = safe_maybe_load_checkpoint
    return True


def wrap_vllm_inference_batch_size(module: ModuleType) -> bool:
    """Pass ``OELLM_VLLM_INFERENCE_BATCH_SIZE`` through ``create_vllm_engines`` when TMAX omits it.

    Pinned TMAX ``grpo_fast.py`` parses ``--vllm_inference_batch_size`` onto ``vllm_config`` and
    ``create_vllm_engines`` accepts ``inference_batch_size``, but ``create_model_and_optimizer`` omits the kwarg.
    """
    original = getattr(module, "create_vllm_engines", None)
    if original is None or getattr(original, "_oellm_inference_batch_size", False):
        return False

    @wraps(original)
    def wrapped_create_vllm_engines(*args: Any, **kwargs: Any) -> Any:
        raw = os.environ.get("OELLM_VLLM_INFERENCE_BATCH_SIZE", "").strip()
        if raw and len(args) <= 32 and kwargs.get("inference_batch_size") is None:
            kwargs["inference_batch_size"] = int(raw)
        return original(*args, **kwargs)

    wrapped_create_vllm_engines._oellm_inference_batch_size = True
    module.create_vllm_engines = wrapped_create_vllm_engines
    return True


def chunk_parameters_for_packed_sync(
    named_params: Sequence[tuple[str, Any]],
    buffer_size_bytes: int,
) -> list[list[tuple[str, Any]]]:
    """Group ``(name, param)`` pairs into chunks matching vLLM's packed-tensor consumer boundary.

    Matches ``HierarchicalNCCLWeightTransferEngine._metadata_chunks`` and vLLM's ``pack_tensors``:
    the parameter that crosses ``buffer_size_bytes`` stays in the current chunk, then the chunk flushes.
    """
    chunks: list[list[tuple[str, Any]]] = []
    current: list[tuple[str, Any]] = []
    current_bytes = 0
    for name, param in named_params:
        shape = getattr(param, "ds_shape", param.shape)
        nbytes = math.prod(shape) * param.dtype.itemsize
        current.append((name, param))
        current_bytes += nbytes
        if current_bytes > buffer_size_bytes:
            chunks.append(current)
            current = []
            current_bytes = 0
    if current:
        chunks.append(current)
    return chunks


def patch_packed_weight_sync(module: ModuleType) -> bool:
    """Gather ZeRO-3 parameters in ~1 GiB chunks and send packed NCCL broadcasts.

    With ``gather_whole_model=False`` (needed to avoid gathering all 18 GiB at once on learner rank 0),
    upstream ``broadcast_weights_to_vllm`` falls back to per-parameter unpacked broadcasts (399 separate
    ZeRO-3 all-gathers and 399 * N_engines NCCL calls per update). Gathering in 1 GiB chunks matching
    vLLM's ``DEFAULT_PACKED_BUFFER_SIZE_BYTES`` keeps peak extra VRAM bounded (~2-4 GiB) while transferring
    the whole model in ~16 packed broadcasts via ``HierarchicalNCCLWeightTransferEngine._receive_packed``.
    """
    original = getattr(module, "broadcast_weights_to_vllm", None)
    if original is None or getattr(original, "_oellm_packed_weight_sync", False):
        return False

    @wraps(original)
    def packed_broadcast_weights_to_vllm(
        model: Any,
        vllm_engines: list[Any],
        model_update_group: Any | None,
        name_mapper: Callable[[str], str] | None = None,
        gather_whole_model: bool = True,
    ) -> list[Any]:
        if (
            model_update_group is None
            or gather_whole_model
            or isinstance(model, (module.FSDP, module.FSDPModule))
        ):
            return original(
                model,
                vllm_engines,
                model_update_group,
                name_mapper=name_mapper,
                gather_whole_model=gather_whole_model,
            )

        import deepspeed
        import torch
        from vllm.distributed.weight_transfer.packed_tensor import DEFAULT_PACKED_BUFFER_SIZE_BYTES

        is_rank_0 = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        if is_rank_0:
            module.ray.get([engine.sleep.remote() for engine in vllm_engines])

        names, dtype_names, shapes = module._collect_weight_metadata(model, name_mapper)
        refs = (
            [engine.update_weights.remote(names, dtype_names, shapes, packed=True) for engine in vllm_engines]
            if is_rank_0
            else []
        )

        params = list(model.named_parameters())
        deepspeed_stage_3 = any(hasattr(p, "ds_id") for _, p in params)
        chunks = chunk_parameters_for_packed_sync(params, DEFAULT_PACKED_BUFFER_SIZE_BYTES)
        stream = torch.cuda.current_stream() if is_rank_0 and torch.cuda.is_available() else None

        for chunk in chunks:
            with deepspeed.zero.GatheredParameters([p for _, p in chunk], enabled=deepspeed_stage_3):
                if is_rank_0:
                    parts = [p.data.contiguous().view(torch.uint8).view(-1) for _, p in chunk]
                    packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                    model_update_group.broadcast(packed, src=0, stream=stream)
                    if stream is not None:
                        # Ensure RCCL finishes reading before ZeRO-3 re-partitions single-param views or frees packed.
                        stream.synchronize()
                    del packed, parts
        return refs

    packed_broadcast_weights_to_vllm._oellm_packed_weight_sync = True
    module.broadcast_weights_to_vllm = packed_broadcast_weights_to_vllm
    return True


def patch_fast_tiled_grpo_utils(module: ModuleType) -> bool:
    """Single-gather ``TiledGRPOLMHeadLoss`` + deferred Pass #3 debug logprob capture on ``open_instruct.grpo_utils``.

    1. When ``lm_head`` is an ``nn.Linear``, gathers its ZeRO-3 parameters once for all tiles, casts its weight
       to fp32 once (if ``lm_head_fp32``), accumulates fp32 gradients across all tiles, and triggers a single
       ZeRO-3 gradient hook at the end (eliminating 15 redundant 2.15 GiB all-gathers and 7 redundant 4.3 GiB
       fp32 weight casts per pack).
    2. When ``_oellm_active_debug_capture`` is active on the module, accumulates exact
       ``debug/vllm_vs_local_logprob_diff_{mean,max,std}`` and ``debug/vllm_local_reverse_kl`` statistics from
       the ``new_logprobs`` already computed inside the tiled forward, so Pass #3 can be skipped with zero metric loss.
    """
    if getattr(module, "_oellm_fast_tiled_grpo", False):
        return False
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    orig_fwd = module.forward_for_logprobs

    @wraps(orig_fwd)
    def skippable_forward_for_logprobs(
        model: Any,
        query_responses: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        pad_token_id: int,
        temperature: float,
        return_entropy: bool = False,
        cp_context: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if (
            not torch.is_grad_enabled()
            and not return_entropy
            and cp_context is None
            and getattr(module, "_oellm_skip_policy_nograd_model", None) is model
        ):
            module._oellm_pending_debug_deferred = True
            return (
                torch.empty(
                    (query_responses.shape[0], query_responses.shape[1] - 1),
                    dtype=torch.float32,
                    device=query_responses.device,
                ),
                None,
            )
        return orig_fwd(
            model,
            query_responses,
            attention_mask,
            position_ids,
            pad_token_id,
            temperature,
            return_entropy=return_entropy,
            cp_context=cp_context,
        )

    class _FastTiledGRPOLMHeadLoss(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            lm_head: torch.nn.Module,
            hidden_states: torch.Tensor,
            selected_token_ids: torch.Tensor,
            response_mask: torch.Tensor,
            policy_mask: torch.Tensor,
            has_policy_mask: bool,
            policy_freeze_mask: torch.Tensor,
            has_policy_freeze_mask: bool,
            advantages: torch.Tensor,
            old_logprobs: torch.Tensor,
            ref_logprobs: torch.Tensor,
            has_ref_logprobs: bool,
            temperature: float,
            beta: float,
            clip_lower: float,
            clip_higher: float,
            loss_fn: str,
            dppo_divergence_type: str,
            dppo_divergence_threshold: float,
            tvpo_truncation_cap: float,
            sequence_loss: bool,
            rollout_sample_ids: torch.Tensor,
            has_rollout_sample_ids: bool,
            sequence_process_group: dist.ProcessGroup | None,
            shards: int,
            loss_scale: torch.Tensor,
            compute_params: list[torch.nn.Parameter],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if hidden_states.dim() != 3:
                raise ValueError(f"hidden_states must be [B, T, H], got {tuple(hidden_states.shape)}")
            if selected_token_ids.shape != hidden_states.shape[:2]:
                raise ValueError("selected_token_ids must match hidden_states batch/sequence dimensions")
            if response_mask.shape != hidden_states.shape[:2]:
                raise ValueError("response_mask must match hidden_states batch/sequence dimensions")
            if has_policy_mask and policy_mask.shape != hidden_states.shape[:2]:
                raise ValueError("policy_mask must match hidden_states batch/sequence dimensions")
            if has_policy_freeze_mask and policy_freeze_mask.shape != hidden_states.shape[:2]:
                raise ValueError("policy_freeze_mask must match hidden_states batch/sequence dimensions")
            if shards < 1:
                raise ValueError(f"shards must be >= 1, got {shards}")
            loss_type = module.GRPOLossType(loss_fn)

            x_requires_grad = hidden_states.requires_grad
            batch_size, seq_len, hidden_size = hidden_states.shape
            x = hidden_states.detach().reshape(-1, hidden_size)
            x.requires_grad_(x_requires_grad)

            labels = selected_token_ids.reshape(-1)
            mask_2d = response_mask.to(dtype=torch.bool)
            mask = mask_2d.reshape(-1)
            advantages_flat = advantages.reshape(-1)
            old_logprobs_flat = old_logprobs.reshape(-1)
            policy_mask_flat = policy_mask.reshape(-1) if has_policy_mask else policy_mask
            policy_freeze_mask_flat = policy_freeze_mask.reshape(-1) if has_policy_freeze_mask else policy_freeze_mask
            ref_logprobs_flat = ref_logprobs.reshape(-1) if has_ref_logprobs else ref_logprobs

            num_tokens = x.shape[0]
            shards = min(shards, max(1, num_tokens))
            if sequence_loss:
                rollout_ids = rollout_sample_ids if has_rollout_sample_ids else None
                loss_weights_2d, loss_denom = module._sequence_loss_weights(
                    mask_2d, rollout_ids, sequence_process_group
                )
            else:
                loss_weights_2d = mask_2d.to(dtype=torch.float32)
                loss_denom = loss_weights_2d.sum().clamp_min(1.0)
            loss_weights = loss_weights_2d.reshape(-1)
            metric_denom = mask_2d.to(dtype=torch.float32).sum()
            incoming_grad = (loss_scale.detach().to(dtype=torch.float32) / loss_denom).reshape(())

            x_grad = torch.zeros_like(x) if x_requires_grad else None
            x_shards = [s for s in torch.tensor_split(x, shards, dim=0) if s.shape[0] > 0]
            split_sizes = [s.shape[0] for s in x_shards]
            label_shards = list(torch.split(labels, split_sizes, dim=0))
            mask_shards = list(torch.split(mask, split_sizes, dim=0))
            loss_weight_shards = list(torch.split(loss_weights, split_sizes, dim=0))
            advantage_shards = list(torch.split(advantages_flat, split_sizes, dim=0))
            old_logprob_shards = list(torch.split(old_logprobs_flat, split_sizes, dim=0))
            policy_mask_shards = list(torch.split(policy_mask_flat, split_sizes, dim=0)) if has_policy_mask else []
            policy_freeze_mask_shards = (
                list(torch.split(policy_freeze_mask_flat, split_sizes, dim=0)) if has_policy_freeze_mask else []
            )
            ref_logprob_shards = list(torch.split(ref_logprobs_flat, split_sizes, dim=0)) if has_ref_logprobs else []

            total_loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_states.device)
            total_kl_sum = torch.zeros(4, dtype=torch.float32, device=hidden_states.device)
            total_clip_sum = torch.zeros_like(total_loss_sum)
            total_ratio_sum = torch.zeros_like(total_loss_sum)
            grad_params = [p for p in compute_params if p.requires_grad]

            capture = getattr(module, "_oellm_active_debug_capture", None)
            use_fast_linear = isinstance(lm_head, torch.nn.Linear)
            is_zero3 = any(hasattr(p, "ds_id") for p in compute_params)
            use_fp32 = bool(getattr(lm_head, "_open_instruct_lm_head_fp32_patch", False))

            if use_fast_linear:
                if is_zero3:
                    import deepspeed

                    gather_ctx: Any = deepspeed.zero.GatheredParameters(compute_params, enabled=True)
                else:
                    gather_ctx = contextlib.nullcontext()

                with gather_ctx:
                    weight_param = lm_head.weight
                    bias_param = getattr(lm_head, "bias", None)
                    w_work = (weight_param.float() if use_fp32 else weight_param).detach()
                    w_work.requires_grad_(weight_param.requires_grad)
                    b_work = None
                    if isinstance(bias_param, torch.Tensor):
                        b_work = (bias_param.float() if use_fp32 else bias_param).detach()
                        b_work.requires_grad_(bias_param.requires_grad)

                    shard_offset = 0
                    for shard_idx, x_shard in enumerate(x_shards):
                        shard_step = x_shard.shape[0]
                        x_shard.requires_grad_(x_requires_grad)
                        if x_grad is not None:
                            x_shard.grad = x_grad.narrow(0, shard_offset, shard_step).view_as(x_shard)

                        with torch.enable_grad():
                            x_in = x_shard.float() if use_fp32 else x_shard
                            logits = F.linear(x_in, w_work, b_work)
                            if temperature != 1.0:
                                logits = logits / temperature
                            shard_labels = label_shards[shard_idx]
                            new_logprobs = torch.gather(logits, dim=-1, index=shard_labels.unsqueeze(-1)).squeeze(-1)
                            new_logprobs = new_logprobs - torch.logsumexp(logits, dim=-1)

                            if capture is not None:
                                with torch.no_grad():
                                    v_lp = capture["vllm_logprobs_flat"][shard_offset : shard_offset + shard_step]
                                    v_ok = capture["valid_mask_flat"][shard_offset : shard_offset + shard_step]
                                    if v_ok.any():
                                        nlp_v = new_logprobs.detach()[v_ok].to(dtype=torch.float64)
                                        vlp_v = v_lp[v_ok].to(dtype=torch.float64)
                                        diff_v = (nlp_v - vlp_v).abs()
                                        capture["count"] += int(diff_v.numel())
                                        capture["diff_sum"] = capture["diff_sum"] + diff_v.sum()
                                        capture["diff_sq_sum"] = capture["diff_sq_sum"] + (diff_v * diff_v).sum()
                                        capture["diff_max"] = torch.maximum(capture["diff_max"], diff_v.max())
                                        capture["rev_kl_sum"] = capture["rev_kl_sum"] + (
                                            torch.exp(vlp_v) * (vlp_v - nlp_v)
                                        ).sum()

                            ratio = torch.exp(new_logprobs - old_logprob_shards[shard_idx])
                            if loss_type == module.GRPOLossType.dapo:
                                pg_losses = -advantage_shards[shard_idx] * ratio
                                pg_losses2 = -advantage_shards[shard_idx] * torch.clamp(
                                    ratio, 1.0 - clip_lower, 1.0 + clip_higher
                                )
                            elif loss_type == module.GRPOLossType.cispo:
                                clipped_ratio = torch.clamp(ratio.detach(), max=1.0 + clip_higher)
                                pg_losses = -advantage_shards[shard_idx] * clipped_ratio * new_logprobs
                                pg_losses2 = pg_losses
                            elif loss_type == module.GRPOLossType.dppo:
                                pg_losses = -advantage_shards[shard_idx] * ratio
                                pg_losses2 = pg_losses
                                dppo_mask, _ = module.compute_dppo_mask(
                                    new_logprobs=new_logprobs,
                                    behavior_logprobs=old_logprob_shards[shard_idx],
                                    advantages=advantage_shards[shard_idx],
                                    ratio=ratio,
                                    response_mask=mask_shards[shard_idx].bool(),
                                    divergence_type=dppo_divergence_type,
                                    divergence_threshold=dppo_divergence_threshold,
                                )
                                pg_losses = pg_losses * dppo_mask
                                pg_losses2 = pg_losses2 * dppo_mask
                            elif loss_type == module.GRPOLossType.tvpo:
                                truncated_ratio = torch.clamp(ratio, max=tvpo_truncation_cap).detach()
                                pg_losses = -advantage_shards[shard_idx] * truncated_ratio * new_logprobs
                                pg_losses2 = pg_losses
                            else:
                                raise ValueError(f"`tiled_grpo_lm_head_loss` does not support loss_fn={loss_type}.")
                            if has_policy_freeze_mask:
                                keep = policy_freeze_mask_shards[shard_idx].bool()
                                pg_losses = torch.where(keep, pg_losses, pg_losses.detach())
                                pg_losses2 = torch.where(keep, pg_losses2, pg_losses2.detach())
                            if has_policy_mask:
                                policy_weight = policy_mask_shards[shard_idx].to(dtype=pg_losses.dtype)
                                pg_losses = pg_losses * policy_weight
                                pg_losses2 = pg_losses2 * policy_weight
                            pg_loss = torch.max(pg_losses, pg_losses2)

                            if has_ref_logprobs:
                                ref_diff = (new_logprobs - ref_logprob_shards[shard_idx]).clamp(-40.0, 40.0)
                                kl_all = module.model_utils.estimate_kl(ref_diff, ratio)
                                kl = kl_all[2]
                            else:
                                kl = torch.zeros_like(pg_loss)
                                kl_all = torch.zeros(4, *pg_loss.shape, dtype=pg_loss.dtype, device=pg_loss.device)

                            shard_mask = mask_shards[shard_idx].to(dtype=pg_loss.dtype)
                            per_token_loss = pg_loss + beta * kl
                            loss_sum = (per_token_loss * loss_weight_shards[shard_idx].to(dtype=per_token_loss.dtype)).sum()

                        total_loss_sum = total_loss_sum + loss_sum.detach().float()
                        total_kl_sum = total_kl_sum + (kl_all.detach().float() * shard_mask.float()).sum(dim=-1)
                        total_clip_sum = total_clip_sum + (
                            (pg_losses2 > pg_losses).detach().float() * shard_mask.float()
                        ).sum()
                        total_ratio_sum = total_ratio_sum + (ratio.detach().float() * shard_mask.float()).sum()
                        torch.autograd.backward(loss_sum, incoming_grad.to(dtype=loss_sum.dtype))
                        del logits
                        shard_offset += shard_step

                    # Push the fp32-accumulated lm_head gradient into the real parameter(s) once while still
                    # gathered so DeepSpeed ZeRO-3's post-accumulate grad hook fires once cleanly.
                    targets: list[torch.nn.Parameter] = []
                    target_grads: list[torch.Tensor] = []
                    if weight_param.requires_grad and w_work.grad is not None:
                        targets.append(weight_param)
                        target_grads.append(w_work.grad.to(dtype=weight_param.dtype))
                    if isinstance(bias_param, torch.Tensor) and bias_param.requires_grad and b_work is not None and b_work.grad is not None:
                        targets.append(bias_param)
                        target_grads.append(b_work.grad.to(dtype=bias_param.dtype))
                    del w_work, b_work
                    if targets:
                        for param in targets:
                            param.ds_grad_is_ready = True
                        with torch.enable_grad():
                            torch.autograd.backward(targets, target_grads)
                    del targets, target_grads
            else:
                shard_offset = 0
                for shard_idx, x_shard in enumerate(x_shards):
                    if grad_params:
                        grad_is_ready = shard_idx + 1 == len(x_shards)
                        for param in grad_params:
                            param.ds_grad_is_ready = grad_is_ready
                    shard_step = x_shard.shape[0]
                    x_shard.requires_grad_(x_requires_grad)
                    if x_grad is not None:
                        x_shard.grad = x_grad.narrow(0, shard_offset, shard_step).view_as(x_shard)
                    with torch.enable_grad():
                        logits = lm_head(x_shard)
                        if temperature != 1.0:
                            logits = logits / temperature
                        shard_labels = label_shards[shard_idx]
                        new_logprobs = torch.gather(logits, dim=-1, index=shard_labels.unsqueeze(-1)).squeeze(-1)
                        new_logprobs = new_logprobs - torch.logsumexp(logits, dim=-1)
                        if capture is not None:
                            with torch.no_grad():
                                v_lp = capture["vllm_logprobs_flat"][shard_offset : shard_offset + shard_step]
                                v_ok = capture["valid_mask_flat"][shard_offset : shard_offset + shard_step]
                                if v_ok.any():
                                    nlp_v = new_logprobs.detach()[v_ok].to(dtype=torch.float64)
                                    vlp_v = v_lp[v_ok].to(dtype=torch.float64)
                                    diff_v = (nlp_v - vlp_v).abs()
                                    capture["count"] += int(diff_v.numel())
                                    capture["diff_sum"] = capture["diff_sum"] + diff_v.sum()
                                    capture["diff_sq_sum"] = capture["diff_sq_sum"] + (diff_v * diff_v).sum()
                                    capture["diff_max"] = torch.maximum(capture["diff_max"], diff_v.max())
                                    capture["rev_kl_sum"] = capture["rev_kl_sum"] + (
                                        torch.exp(vlp_v) * (vlp_v - nlp_v)
                                    ).sum()
                        ratio = torch.exp(new_logprobs - old_logprob_shards[shard_idx])
                        if loss_type == module.GRPOLossType.dapo:
                            pg_losses = -advantage_shards[shard_idx] * ratio
                            pg_losses2 = -advantage_shards[shard_idx] * torch.clamp(
                                ratio, 1.0 - clip_lower, 1.0 + clip_higher
                            )
                        elif loss_type == module.GRPOLossType.cispo:
                            clipped_ratio = torch.clamp(ratio.detach(), max=1.0 + clip_higher)
                            pg_losses = -advantage_shards[shard_idx] * clipped_ratio * new_logprobs
                            pg_losses2 = pg_losses
                        elif loss_type == module.GRPOLossType.dppo:
                            pg_losses = -advantage_shards[shard_idx] * ratio
                            pg_losses2 = pg_losses
                            dppo_mask, _ = module.compute_dppo_mask(
                                new_logprobs=new_logprobs,
                                behavior_logprobs=old_logprob_shards[shard_idx],
                                advantages=advantage_shards[shard_idx],
                                ratio=ratio,
                                response_mask=mask_shards[shard_idx].bool(),
                                divergence_type=dppo_divergence_type,
                                divergence_threshold=dppo_divergence_threshold,
                            )
                            pg_losses = pg_losses * dppo_mask
                            pg_losses2 = pg_losses2 * dppo_mask
                        elif loss_type == module.GRPOLossType.tvpo:
                            truncated_ratio = torch.clamp(ratio, max=tvpo_truncation_cap).detach()
                            pg_losses = -advantage_shards[shard_idx] * truncated_ratio * new_logprobs
                            pg_losses2 = pg_losses
                        else:
                            raise ValueError(f"`tiled_grpo_lm_head_loss` does not support loss_fn={loss_type}.")
                        if has_policy_freeze_mask:
                            keep = policy_freeze_mask_shards[shard_idx].bool()
                            pg_losses = torch.where(keep, pg_losses, pg_losses.detach())
                            pg_losses2 = torch.where(keep, pg_losses2, pg_losses2.detach())
                        if has_policy_mask:
                            policy_weight = policy_mask_shards[shard_idx].to(dtype=pg_losses.dtype)
                            pg_losses = pg_losses * policy_weight
                            pg_losses2 = pg_losses2 * policy_weight
                        pg_loss = torch.max(pg_losses, pg_losses2)
                        if has_ref_logprobs:
                            ref_diff = (new_logprobs - ref_logprob_shards[shard_idx]).clamp(-40.0, 40.0)
                            kl_all = module.model_utils.estimate_kl(ref_diff, ratio)
                            kl = kl_all[2]
                        else:
                            kl = torch.zeros_like(pg_loss)
                            kl_all = torch.zeros(4, *pg_loss.shape, dtype=pg_loss.dtype, device=pg_loss.device)
                        shard_mask = mask_shards[shard_idx].to(dtype=pg_loss.dtype)
                        per_token_loss = pg_loss + beta * kl
                        loss_sum = (per_token_loss * loss_weight_shards[shard_idx].to(dtype=per_token_loss.dtype)).sum()
                    total_loss_sum = total_loss_sum + loss_sum.detach().float()
                    total_kl_sum = total_kl_sum + (kl_all.detach().float() * shard_mask.float()).sum(dim=-1)
                    total_clip_sum = total_clip_sum + (
                        (pg_losses2 > pg_losses).detach().float() * shard_mask.float()
                    ).sum()
                    total_ratio_sum = total_ratio_sum + (ratio.detach().float() * shard_mask.float()).sum()
                    torch.autograd.backward(loss_sum, incoming_grad.to(dtype=loss_sum.dtype))
                    shard_offset += shard_step
                if grad_params:
                    for param in grad_params:
                        param.ds_grad_is_ready = True

            if sequence_process_group is not None:
                dist.all_reduce(total_kl_sum, op=dist.ReduceOp.SUM, group=sequence_process_group)
                dist.all_reduce(total_clip_sum, op=dist.ReduceOp.SUM, group=sequence_process_group)
                dist.all_reduce(total_ratio_sum, op=dist.ReduceOp.SUM, group=sequence_process_group)
                dist.all_reduce(metric_denom, op=dist.ReduceOp.SUM, group=sequence_process_group)
            metric_denom = metric_denom.clamp_min(1.0)

            if x_grad is None:
                x_grad = torch.zeros_like(x)
            ctx.save_for_backward(x_grad.reshape(batch_size, seq_len, hidden_size).detach())

            loss = total_loss_sum / loss_denom * loss_scale.detach().to(dtype=total_loss_sum.dtype)
            kl_avg = total_kl_sum / metric_denom
            clipfrac = total_clip_sum / metric_denom
            ratio_avg = total_ratio_sum / metric_denom
            return loss, kl_avg, clipfrac, ratio_avg

        @staticmethod
        def backward(ctx: Any, *grads: Any) -> tuple[Any, ...]:
            (x_grad,) = ctx.saved_tensors
            grad = grads[0]
            if isinstance(grad, torch.Tensor):
                x_grad = x_grad * grad.to(dtype=x_grad.dtype)
            return (None, x_grad, *([None] * 25))

    module.forward_for_logprobs = skippable_forward_for_logprobs
    module.TiledGRPOLMHeadLoss = _FastTiledGRPOLMHeadLoss
    module._oellm_fast_tiled_grpo = True
    return True


def patch_fast_tiled_grpo_trainer(module: ModuleType) -> bool:
    """Skip the redundant Pass #3 no-grad ``debug_logprobs_BT`` forward when tiled DAPO/CISPO runs with vLLM logprobs.

    ``debug/vllm_vs_local_logprob_diff_{mean,max,std}`` and ``debug/vllm_local_reverse_kl`` are computed from
    the exact ``new_logprobs`` produced inside ``TiledGRPOLMHeadLoss.forward`` instead, with zero metric loss.
    Also flushes the HIP caching allocator right before tiled forward to curb allocator fragmentation.
    """
    actor_type = _ray_actor_target(module.PolicyTrainerRayProcess)
    if getattr(actor_type, "_oellm_fast_tiled_grpo_trainer", False):
        return False

    orig_compute_lp = actor_type._compute_logprobs
    orig_record_debug = actor_type._record_vllm_local_logprob_debug
    orig_tiled = actor_type._compute_tiled_dapo_loss
    orig_step = actor_type.step

    @wraps(orig_compute_lp)
    def wrapped_compute_logprobs(self: Any, model: Any, data_BT: Any, cp_contexts_BT: Any) -> Any:
        gu = module.grpo_utils
        prev = getattr(gu, "_oellm_skip_policy_nograd_model", None)
        gu._oellm_skip_policy_nograd_model = None
        try:
            return orig_compute_lp(self, model, data_BT, cp_contexts_BT)
        finally:
            gu._oellm_skip_policy_nograd_model = prev

    @wraps(orig_record_debug)
    def wrapped_record_debug(
        self: Any, local_logprobs: Any, vllm_logprobs: Any, response_mask: Any
    ) -> None:
        gu = module.grpo_utils
        if getattr(gu, "_oellm_pending_debug_deferred", False):
            gu._oellm_pending_debug_deferred = False
            gu._oellm_deferred_debug_target = (vllm_logprobs, response_mask)
            return
        return orig_record_debug(self, local_logprobs, vllm_logprobs, response_mask)

    @wraps(orig_tiled)
    def wrapped_tiled_dapo_loss(self: Any, *args: Any, **kwargs: Any) -> Any:
        import torch

        gu = module.grpo_utils
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        target = getattr(gu, "_oellm_deferred_debug_target", None)
        gu._oellm_deferred_debug_target = None
        capture = None
        if target is not None:
            vllm_lp, resp_mask = target
            valid_mask = resp_mask.bool() & ~torch.isnan(vllm_lp)
            dev = vllm_lp.device
            capture = {
                "vllm_logprobs_flat": vllm_lp.reshape(-1),
                "valid_mask_flat": valid_mask.reshape(-1),
                "count": 0,
                "diff_sum": torch.zeros((), dtype=torch.float64, device=dev),
                "diff_sq_sum": torch.zeros((), dtype=torch.float64, device=dev),
                "diff_max": torch.zeros((), dtype=torch.float64, device=dev),
                "rev_kl_sum": torch.zeros((), dtype=torch.float64, device=dev),
            }
            gu._oellm_active_debug_capture = capture
        try:
            out = orig_tiled(self, *args, **kwargs)
        finally:
            gu._oellm_active_debug_capture = None
        if capture is not None:
            n = capture["count"]
            if n > 0:
                mean_diff = float(capture["diff_sum"].item() / n)
                max_diff = float(capture["diff_max"].item())
                if n > 1:
                    var = max(0.0, (capture["diff_sq_sum"].item() - (capture["diff_sum"].item() ** 2) / n) / (n - 1))
                    std_diff = math.sqrt(var)
                else:
                    std_diff = 0.0
                mean_rev_kl = float(capture["rev_kl_sum"].item() / n)
            else:
                mean_diff = max_diff = std_diff = mean_rev_kl = 0.0
            self.local_metrics["debug/vllm_vs_local_logprob_diff_mean"] = mean_diff
            self.local_metrics["debug/vllm_vs_local_logprob_diff_max"] = max_diff
            self.local_metrics["debug/vllm_vs_local_logprob_diff_std"] = std_diff
            self.local_metrics["debug/vllm_local_reverse_kl"] = mean_rev_kl
        return out

    @wraps(orig_step)
    def wrapped_step(self: Any, training_step: int | None = None) -> Any:
        gu = module.grpo_utils
        can_skip = bool(
            getattr(self.args, "use_liger_grpo_loss", False)
            and getattr(self.args, "use_vllm_logprobs", False)
            and getattr(self.args, "loss_fn", None) in (gu.GRPOLossType.dapo, gu.GRPOLossType.cispo)
            and float(getattr(self.args, "truncated_importance_sampling_ratio_cap", 0.0) or 0.0) <= 0.0
            and float(getattr(self.args, "tis_mask_lower", 0.0) or 0.0) <= 0.0
            and float(getattr(self.args, "tis_mask_upper", 0.0) or 0.0) <= 0.0
            and float(getattr(self.args, "sequence_tis_mask_log_ratio_threshold", 0.0) or 0.0) <= 0.0
        )
        gu._oellm_skip_policy_nograd_model = self.model if can_skip else None
        gu._oellm_pending_debug_deferred = False
        gu._oellm_deferred_debug_target = None
        gu._oellm_active_debug_capture = None
        try:
            return orig_step(self, training_step)
        finally:
            gu._oellm_skip_policy_nograd_model = None
            gu._oellm_pending_debug_deferred = False
            gu._oellm_deferred_debug_target = None
            gu._oellm_active_debug_capture = None

    actor_type._compute_logprobs = wrapped_compute_logprobs
    actor_type._record_vllm_local_logprob_debug = wrapped_record_debug
    actor_type._compute_tiled_dapo_loss = wrapped_tiled_dapo_loss
    actor_type.step = wrapped_step
    actor_type._oellm_fast_tiled_grpo_trainer = True
    return True
