from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlatformConfig(StrictModel):
    accelerator: Literal["rocm", "cuda"]
    nodes: int = Field(ge=1)
    gpus_per_node: int = Field(ge=1)
    container: str
    account: str
    partition: str
    qos: str | None = None
    walltime: str = "01:00:00"
    cpus_per_task: int = Field(default=64, ge=1)
    memory: str | None = None
    modules: list[str] = Field(default_factory=list)
    binds: list[str] = Field(default_factory=lambda: ["/scratch", "/project", "/flash", "/appl"])
    ray_port: int = Field(default=6379, ge=1024, le=65535)
    network_interface: str | None = None
    # Extra PYTHONPATH entries after the control plane and backend sources, before the image's packages: a
    # path-only runtime (unpacked packages, OLMo-core sources) for the container's python, instead of a venv.
    python_path: list[str] = Field(default_factory=list)


class VerlRuntimeConfig(StrictModel):
    """Backend-specific knobs for verl's FSDP/vLLM OPD trainer.

    These values are deliberately isolated from the TMAX configuration so
    adding OPD cannot change the argv of an existing RLVR run.
    """

    actor_strategy: Literal["fsdp", "fsdp2"] = "fsdp"
    ppo_mini_batch_size: int | None = Field(default=None, ge=1)
    ppo_micro_batch_size_per_gpu: int = Field(default=1, ge=1)
    ppo_max_token_len_per_gpu: int = Field(default=24576, ge=1)
    use_dynamic_batching: bool = True
    use_torch_compile: bool = False
    parameter_offload: bool = True
    optimizer_offload: bool = True
    validation_files: list[str] = Field(default_factory=list)
    validate_before_training: bool = False
    validation_frequency: int = Field(default=-1, ge=-1)
    ray_runtime_python: str | None = None


class BackendConfig(StrictModel):
    kind: Literal["tmax", "verl_opd"] = "tmax"
    repo_path: str
    commit: str
    python: str = "python"
    # Ray's command-line launcher. Default: `ray` next to `python`. A relative path is taken from the control
    # root: `scripts/ray_module.sh` runs Ray's entry point with `python` (Ray unpacked on platform.python_path).
    ray_bin: str | None = None
    script: str | None = None
    verl: VerlRuntimeConfig | None = None
    extra_args: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def set_backend_defaults(self) -> BackendConfig:
        if self.script is None:
            self.script = "open_instruct/grpo_fast.py" if self.kind == "tmax" else "verl.trainer.main_ppo"
        if self.kind == "tmax" and self.verl is not None:
            raise ValueError("backend.verl is only valid when backend.kind is 'verl_opd'")
        return self


class ModelConfig(StrictModel):
    name_or_path: str
    local_path: str | None = None
    revision: str | None = None
    manifest_path: str | None = None
    # Copy immutable checkpoints to the node-local job filesystem before
    # starting Ray.  This avoids eight ZeRO-3 ranks and every rollout engine
    # concurrently faulting the same large safetensors file from Lustre.
    stage_to_local: bool = False
    max_prompt_tokens: int = Field(default=2048, ge=1)
    response_tokens: int = Field(default=8192, ge=1)
    per_turn_tokens: int = Field(default=4096, ge=1)
    pack_length: int = Field(default=10240, ge=1)

    @model_validator(mode="after")
    def check_lengths(self) -> ModelConfig:
        if self.per_turn_tokens > self.response_tokens:
            raise ValueError("per_turn_tokens cannot exceed response_tokens")
        if self.pack_length < self.max_prompt_tokens + self.response_tokens:
            raise ValueError("pack_length must cover max_prompt_tokens + response_tokens")
        return self


class DatasetConfig(StrictModel):
    path: str
    weight: float = Field(default=1.0, gt=0)
    split: str = "train"


class SandboxConfig(StrictModel):
    backend: Literal["apptainer", "prepared_apptainer", "slurm_apptainer", "docker"] = "apptainer"
    image: str
    binary: str = "singularity"
    fakeroot: bool = False
    task_data_hf_repo: str | None = None
    task_data_dir: str | None = None
    test_timeout: int = Field(default=600, ge=1)
    command_timeout: int = Field(default=120, ge=1)
    last_step_warning: bool = False
    append_turns_remaining: bool = False
    tool_call_format_error_feedback: bool = False
    cache_dir: str | None = None
    tmp_dir: str | None = None
    prepared_root: str | None = None
    prepared_cache_dir: str | None = None
    prepared_scratch_root: str | None = None


class SearchApiConfig(StrictModel):
    """Offline Wikipedia search (oellm_rlvr.wiki_search) for the ``wiki_search`` tool: one server per node on
    127.0.0.1, started before Ray from the search venv (bm25s, PyStemmer, fastapi) or, without one, in the
    container. Tool calls run in Ray actors that can land on any node, so every node serves the full index.
    Languages load in the background; the launcher waits until every node reports all of them on /health."""

    root: str                    # leads/<lang>.parquet + index/<lang>/ (scripts/leonardo_wiki_search_index.sbatch)
    python: str | None = None    # search venv interpreter on the host; None: the backend python in the container
    port: int = Field(default=18090, ge=1024, le=65535)
    languages: list[str] = Field(default_factory=lambda: ["en", "de", "fr", "es", "it", "nl", "sv", "pl", "pt", "fi"])
    num_results: int = Field(default=5, ge=1, le=20)
    timeout: int = Field(default=10, ge=1)
    workers: int = Field(default=1, ge=1, le=16)   # server processes per node (each holds the title maps, ~GBs)
    ready_timeout_minutes: int = Field(default=40, ge=1)


class CodeApiConfig(StrictModel):
    """Single-turn code reward: TMAX's `code`/`code_stdio` verifiers POST programs to an execution server.

    The launcher starts one server per node inside the backend container with `--contain --cleanenv --no-home`
    (no home, no project directories; backend code and venv bound read-only; private /tmp as working directory),
    listening on 127.0.0.1 only, and requests the nodes exclusively so no other user shares that loopback.
    Rewards are computed inside the vLLM engine actors, so every node runs its own server.
    """

    port: int = Field(default=18080, ge=1024, le=65535)
    workers: int = Field(default=16, ge=1)
    max_execution_time: float = Field(default=2.0, gt=0)
    binary_reward: bool = True   # reward 1 only if every hidden test passes (TMAX default is the pass rate)


class RewardModelConfig(StrictModel):
    """Learned reward model (RLAIF, docs/rlaif.md) for rows whose ``dataset`` is ``reward_model``.

    The servers (scripts/reward_model_server.py, vLLM pooling) run on the last ``nodes`` nodes of the allocation,
    outside the Ray cluster, in their own container (vLLM >= 0.26). Each node runs ``gpus_per_node /
    tensor_parallel_size`` servers. The ``reward_model`` verifier in the rollout actors scores each prompt's samples
    with one request (found through a registry directory, authenticated with a per-job token). Rewards: the RM's
    score of the answer, times ``weight``; fixed values for outputs without an answer; one constant for every sample
    of a group the servers could not score within ``deadline_seconds`` (no advantage, so no update from it). A data
    error, ``breaker_failures`` unscored groups among an engine's last ``breaker_window``, or the servers exiting
    stop the run.
    """

    path: str                    # served RM directory: text config, renamed weights, reward_model.json
    container: str               # image for the servers (LUMI: lumi-multitorch 2026-10-28 or newer, vLLM 0.26)
    nodes: int = Field(default=1, ge=0)          # 0: share the last Ray node (requires ``servers``)
    servers: int | None = Field(default=None, ge=1)  # shared-node server count when ``nodes == 0``
    tensor_parallel_size: int = Field(default=2, ge=1)
    port: int = Field(default=8100, ge=1024, le=65535)
    stage_to_local: bool = True  # copy the RM to the node's RAM disk first (Lustre loading is slow on LUMI)
    weight: float = Field(default=1.0, gt=0)      # verifier weight; scales the fixed rewards too
    truncated_reward: float = -4.0                # output cut by the token budget (no end of sequence)
    no_answer_reward: float = -4.0                # thinking without a closed trace, or a think tag in the answer
    not_scored_reward: float = 0.0                # every sample of a group the servers could not score
    deadline_seconds: float = Field(default=1800.0, gt=0)     # how long one group is retried
    breaker_failures: int = Field(default=10, ge=1)
    breaker_window: int = Field(default=50, ge=1)
    ready_timeout_minutes: int = Field(default=30, ge=1)
    request_timeout_seconds: float = Field(default=1200.0, gt=0)

    @model_validator(mode="after")
    def check_rewards(self) -> RewardModelConfig:
        if self.breaker_failures > self.breaker_window:
            raise ValueError("reward_model.breaker_failures cannot exceed breaker_window")
        if self.nodes == 0 and self.servers is None:
            raise ValueError("reward_model.servers must be set when reward_model.nodes=0")
        if self.nodes > 0 and self.servers is not None:
            raise ValueError("reward_model.servers is only supported when reward_model.nodes=0")
        return self


def extra_arg(args: list[str], name: str) -> str | None:
    """The value of a TMAX flag in backend.extra_args ("true" for a bare flag), or None; the last one wins."""
    value = None
    for i, arg in enumerate(args):
        if arg == name:
            following = args[i + 1] if i + 1 < len(args) else None
            value = "true" if following is None or following.startswith("--") else following
        elif arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
    return value


def _true(value: str | None) -> bool:
    return value is not None and value.strip().lower() in ("true", "1", "yes")


class TaskConfig(StrictModel):
    kind: Literal["math", "code", "prompt"]
    sandbox: SandboxConfig | None = None
    system_prompt_file: str | None = None
    max_steps: int = Field(default=1, ge=1)
    pool_size: int = Field(default=128, ge=1)
    # Tools executed in the rollout loop for math-kind tasks (rows opt in with a `tools` column; rows without it get
    # no tool). The parser must render observations exactly as the chat template does (compat.patch_oellm_hermes_parser).
    tools: list[Literal["wiki_search", "open_page", "find_in_page"]] = Field(default_factory=list)
    tool_parser: str = "vllm_hermes_oellm"

    @model_validator(mode="after")
    def code_needs_sandbox(self) -> TaskConfig:
        if self.kind == "code" and self.sandbox is None:
            raise ValueError("code tasks require task.sandbox")
        if self.kind == "math" and self.sandbox is not None:
            raise ValueError("math tasks use ground-truth verification and must not configure a sandbox")
        if self.kind == "prompt" and self.sandbox is not None:
            raise ValueError("prompt-only OPD tasks must not configure a sandbox")
        return self


class RolloutConfig(StrictModel):
    engines: int = Field(ge=1)
    tensor_parallel_size: int = Field(default=1, ge=1)
    weight_transfer: Literal["broadcast", "hierarchical"] = "broadcast"
    unique_prompts: int = Field(default=8, ge=1)
    samples_per_prompt: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, gt=0)
    gpu_memory_utilization: float = Field(default=0.8, gt=0, le=1)
    async_steps: int = Field(default=1, ge=0)
    active_sampling: bool = True
    inflight_updates: bool = True
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    gdn_prefill_backend: str | None = "triton"
    colocate_with_learner: bool = False
    # TMAX drops a prompt's results when the policy version they were requested under is more than async_steps
    # updates old, and replaces the prompt. A group finishes with its longest answer, so this drops long answers
    # (docs/rlaif.md). A value here replaces async_steps as that limit (OELLM_MAX_RESULT_AGE_STEPS); unset keeps
    # TMAX's rule.
    max_result_age_steps: int | None = Field(default=None, ge=1)
    # Optional override for per-engine vLLM in-flight concurrency (number of active requests per engine).
    inference_batch_size: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_result_age(self) -> "RolloutConfig":
        if self.max_result_age_steps is not None and self.max_result_age_steps < self.async_steps:
            raise ValueError("rollout.max_result_age_steps must be at least rollout.async_steps")
        return self


class TeacherInferenceConfig(StrictModel):
    engine: Literal["vllm", "sglang"] = "vllm"
    tensor_parallel_size: int = Field(default=1, ge=1)
    data_parallel_size: int = Field(default=1, ge=1)
    pipeline_parallel_size: int = Field(default=1, ge=1)
    expert_parallel_size: int = Field(default=1, ge=1)
    gpu_memory_utilization: float = Field(default=0.5, gt=0, le=1)
    enforce_eager: bool = True
    max_num_batched_tokens: int = Field(default=8192, ge=1)
    max_num_sequences: int = Field(default=1024, ge=1)

    @property
    def world_size(self) -> int:
        return self.tensor_parallel_size * self.data_parallel_size * self.pipeline_parallel_size

    @model_validator(mode="after")
    def validate_parallelism(self) -> TeacherInferenceConfig:
        if self.expert_parallel_size > 1:
            expected = self.tensor_parallel_size * self.data_parallel_size
            if self.expert_parallel_size != expected:
                raise ValueError(
                    "teacher expert_parallel_size must equal tensor_parallel_size * data_parallel_size"
                )
        return self


class TeacherConfig(StrictModel):
    name: str = "teacher_model"
    key: str = "default"
    name_or_path: str
    local_path: str | None = None
    revision: str
    manifest_path: str
    num_replicas: int = Field(default=1, ge=1)
    inference: TeacherInferenceConfig = Field(default_factory=TeacherInferenceConfig)

    @field_validator("name")
    @classmethod
    def safe_name(cls, value: str) -> str:
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", value):
            raise ValueError("teacher name must be a Hydra-safe identifier")
        return value

    @property
    def model_path(self) -> str:
        return self.local_path or self.name_or_path

    @property
    def gpu_count(self) -> int:
        return self.num_replicas * self.inference.world_size


class DistillationConfig(StrictModel):
    teacher_gpus_per_node: list[int] = Field(min_length=1)
    teachers: list[TeacherConfig] = Field(min_length=1)
    teacher_key: str = "data_source"
    loss_mode: Literal["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3", "forward_kl_topk"] = "k1"
    top_k: int = Field(default=64, ge=1)
    use_policy_gradient: bool = True
    use_task_rewards: bool = False
    coefficient: float = Field(default=1.0, gt=0)
    loss_max_clamp: float | None = Field(default=10.0, gt=0)
    logprob_min_clamp: float | None = Field(default=-10.0, lt=0)
    shuffle: bool = True

    @model_validator(mode="after")
    def validate_recipe(self) -> DistillationConfig:
        names = [teacher.name for teacher in self.teachers]
        keys = [teacher.key for teacher in self.teachers]
        if len(names) != len(set(names)):
            raise ValueError("teacher names must be unique")
        if len(keys) != len(set(keys)):
            raise ValueError("teacher routing keys must be unique")
        if len(self.teachers) == 1 and names[0] != "teacher_model":
            raise ValueError("a single verl teacher must be named 'teacher_model'")
        if len(self.teachers) > 1 and "teacher_model" in names:
            raise ValueError("multi-teacher OPD must not use verl's reserved 'teacher_model' entry")
        if self.loss_mode == "k1" and not self.use_policy_gradient:
            raise ValueError("k1 requires use_policy_gradient=true")
        if self.loss_mode == "forward_kl_topk" and self.use_policy_gradient:
            raise ValueError("forward_kl_topk must use direct backpropagation, not policy gradient")
        return self

    @property
    def gpu_count(self) -> int:
        return sum(self.teacher_gpus_per_node)


class TrainingConfig(StrictModel):
    learner_gpus_per_node: list[int]
    sequence_parallel_size: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-6, gt=0)
    total_episodes: int = Field(default=1024, ge=1)
    epochs: int = Field(default=1, ge=1)
    deepspeed_stage: Literal[2, 3] = 3
    # The pinned TMAX/Open-Instruct backend exposes DAPO/CISPO/DPPO/TVPO.
    # ``grpo`` is reserved for the colocated verl adapter.
    loss: Literal["grpo", "dapo", "cispo", "dppo", "tvpo"] = "dppo"
    dppo_divergence_type: Literal["tv", "kl", "js"] = "tv"
    dppo_divergence_threshold: float = Field(default=0.1, gt=0)
    beta: float = Field(default=0.0, ge=0)
    seed: int = 42
    save_freq: int = Field(default=20, ge=0)
    checkpoint_state_freq: int = Field(default=10, ge=0)
    checkpoint_state_directory: str | None = None
    gradient_checkpointing: bool = True
    use_liger_loss: bool = True
    learner_initialization_timeout_seconds: int = Field(default=900, ge=60)


class OutputConfig(StrictModel):
    directory: str
    rollout_directory: str
    experiment_name: str
    with_tracking: bool = True
    wandb_mode: Literal["online", "offline", "disabled"] = "offline"
    wandb_entity: str | None = None
    save_trainer_logprobs: bool = True

    @model_validator(mode="after")
    def tracking_needs_entity(self) -> OutputConfig:
        if self.with_tracking and self.wandb_mode != "disabled" and not self.wandb_entity:
            raise ValueError("tracked runs require output.wandb_entity; use 'local' for offline runs")
        return self


class GateConfig(StrictModel):
    max_zero_std_fraction: float = Field(default=0.80, ge=0, le=1)
    max_truncation_fraction: float = Field(default=0.15, ge=0, le=1)
    max_error_fraction: float = Field(default=0.02, ge=0, le=1)
    max_policy_lag: int = Field(default=4, ge=0)
    min_mean_reward: float | None = Field(default=None, ge=0, le=1)
    min_distillation_coverage: float = Field(default=0.99, ge=0, le=1)
    max_mean_sampled_reverse_kl: float | None = Field(default=None, ge=0)


class RunConfig(StrictModel):
    version: Literal[1] = 1
    name: str
    platform: PlatformConfig
    backend: BackendConfig
    model: ModelConfig
    datasets: list[DatasetConfig] = Field(min_length=1)
    task: TaskConfig
    rollout: RolloutConfig
    training: TrainingConfig
    output: OutputConfig
    gates: GateConfig = Field(default_factory=GateConfig)
    distillation: DistillationConfig | None = None
    code_api: CodeApiConfig | None = None
    search_api: SearchApiConfig | None = None
    reward_model: RewardModelConfig | None = None
    environment: dict[str, str] = Field(default_factory=dict)

    @property
    def ray_nodes(self) -> int:
        """nodes of the Ray cluster (dedicated reward-model nodes are not part of it)"""
        return self.platform.nodes - (self.reward_model.nodes if self.reward_model else 0)

    @property
    def reward_model_servers(self) -> int:
        if not self.reward_model:
            return 0
        rm = self.reward_model
        if rm.nodes == 0:
            return int(rm.servers or 0)
        return rm.nodes * (self.platform.gpus_per_node // rm.tensor_parallel_size)

    @property
    def reward_model_gpus(self) -> int:
        if not self.reward_model:
            return 0
        return self.reward_model_servers * self.reward_model.tensor_parallel_size

    @property
    def shared_rm_gpus(self) -> int:
        if not self.reward_model or self.reward_model.nodes > 0:
            return 0
        return self.reward_model_gpus

    @model_validator(mode="after")
    def validate_topology(self) -> RunConfig:
        if self.reward_model is not None:
            rm = self.reward_model
            if self.backend.kind != "tmax":
                raise ValueError("reward_model rewards are implemented for the TMAX backend")
            if rm.nodes >= self.platform.nodes:
                raise ValueError("reward_model.nodes must leave at least one node for the Ray cluster")
            if rm.nodes > 0 and self.platform.gpus_per_node % rm.tensor_parallel_size:
                raise ValueError("reward_model.tensor_parallel_size must divide gpus_per_node")
            if rm.nodes == 0 and self.shared_rm_gpus >= self.platform.gpus_per_node:
                raise ValueError("shared-node reward_model GPUs must leave at least one GPU for Ray")
            if self.environment.get("OELLM_PATCH_REWARD_MODEL_VERIFIER") != "1":
                raise ValueError("reward_model needs environment OELLM_PATCH_REWARD_MODEL_VERIFIER=1")
            extra = self.backend.extra_args
            # The policy must see each conversation exactly as it is (the verifier checks it at run time too).
            if self.task.system_prompt_file or extra_arg(extra, "--system_prompt_override_file") is not None:
                raise ValueError("reward_model runs must not override the system prompt")
            # non_stop_penalty runs after the verifiers and replaces the score of every truncated sample: it would
            # override reward_model.truncated_reward and give truncated samples of unscored groups an advantage.
            if _true(extra_arg(extra, "--non_stop_penalty")):
                raise ValueError("--non_stop_penalty would override reward_model.truncated_reward; "
                                 "set the truncation reward there (docs/rlaif.md)")
            # RM rows never submit through a tool, so this mask would drop all of them.
            if _true(extra_arg(extra, "--mask_non_submitting_completions")):
                raise ValueError("--mask_non_submitting_completions would mask every reward_model sample")
            if extra_arg(extra, "--advantage_normalization_type") not in (None, "centered", "standard"):
                raise ValueError("reward-model logits need centered (or standard) advantages; maxrl divides by "
                                 "the group mean, which is meaningless for logits")
        learners = self.training.learner_gpus_per_node
        ray_cpus = self.environment.get("RAY_NUM_CPUS")
        if ray_cpus is not None and self.backend.kind == "tmax" and learners:
            # TMAX's learner placement group asks for 10 CPUs per learner GPU on a node (grpo_fast.py); fewer
            # CPUs make it unschedulable, and the job waits for its walltime without an error.
            if not ray_cpus.isdigit() or int(ray_cpus) < 10 * max(learners):
                raise ValueError(f"RAY_NUM_CPUS={ray_cpus} cannot hold {max(learners)} learners on a node "
                                 f"(TMAX reserves 10 CPUs per learner GPU); remove it or raise it")
        if len(learners) > self.ray_nodes:
            raise ValueError("learner_gpus_per_node has more entries than allocated (Ray) nodes")
        if any(n < 1 or n > self.platform.gpus_per_node for n in learners):
            raise ValueError("every learner_gpus_per_node value must be in [1, gpus_per_node]")
        if self.shared_rm_gpus and len(learners) == self.ray_nodes:
            if learners[-1] + self.shared_rm_gpus > self.platform.gpus_per_node:
                raise ValueError("learner_gpus_per_node on the shared node exceeds remaining non-RM GPUs")
        learner_total = sum(learners)
        rollout_total = self.rollout.engines * self.rollout.tensor_parallel_size
        physical_rollout_total = 0 if self.rollout.colocate_with_learner else rollout_total
        teacher_total = self.distillation.gpu_count if self.distillation else 0
        capacity = self.ray_nodes * self.platform.gpus_per_node - self.shared_rm_gpus
        if learner_total + physical_rollout_total + teacher_total > capacity:
            raise ValueError(
                f"topology requests {learner_total} learner + {physical_rollout_total} rollout + "
                f"{teacher_total} teacher GPUs but capacity is {capacity}"
            )
        if learner_total % self.training.sequence_parallel_size:
            raise ValueError("total learner GPUs must be divisible by sequence_parallel_size")
        train_ranks = learner_total // self.training.sequence_parallel_size
        samples = self.rollout.unique_prompts * self.rollout.samples_per_prompt
        if samples < train_ranks:
            raise ValueError("rollout samples per step must be >= learner data-parallel ranks")
        if not self.rollout.colocate_with_learner and self.rollout.unique_prompts < self.rollout.engines:
            raise ValueError("unique_prompts must be >= rollout engines to avoid idle engines")
        if self.rollout.weight_transfer == "hierarchical":
            if self.rollout.engines < 2:
                raise ValueError("hierarchical weight transfer requires at least two rollout engines")
            if self.rollout.tensor_parallel_size != 1:
                raise ValueError("hierarchical weight transfer currently requires tensor_parallel_size=1")
        if self.rollout.active_sampling and self.rollout.async_steps <= 1:
            raise ValueError("active_sampling requires async_steps > 1")
        if self.task.kind == "code" and self.backend.kind == "tmax" and self.rollout.async_steps < 1:
            raise ValueError("code rollouts should use at least one async step to hide verifier latency")
        if self.task.tools:
            if self.task.kind != "math" or self.backend.kind != "tmax":
                raise ValueError("task.tools are for tmax math-kind tasks (code tasks configure their sandbox tool)")
            if {"wiki_search", "open_page", "find_in_page"} & set(self.task.tools) and self.search_api is None:
                raise ValueError("the wiki_search, open_page and find_in_page tools need search_api (one server per node)")
            if self.task.max_steps < 2:
                raise ValueError("tool loops need task.max_steps >= 2 (calls + the final answer turn)")
            if self.environment.get("OELLM_PATCH_WIKI_SEARCH_TOOL") != "1":
                raise ValueError("wiki_search needs environment OELLM_PATCH_WIKI_SEARCH_TOOL=1")
            if self.task.tool_parser == "vllm_hermes_oellm" and self.environment.get("OELLM_PATCH_OELLM_HERMES_PARSER") != "1":
                raise ValueError("tool_parser vllm_hermes_oellm needs environment OELLM_PATCH_OELLM_HERMES_PARSER=1")

        if self.backend.kind == "tmax":
            if self.distillation is not None:
                raise ValueError("distillation currently requires backend.kind='verl_opd'")
            if self.rollout.colocate_with_learner:
                raise ValueError("the TMAX backend requires a dedicated rollout GPU pool")
            if self.rollout.samples_per_prompt < 2:
                raise ValueError("TMAX GRPO/DPPO requires at least two samples per prompt")
            if self.training.loss == "grpo":
                raise ValueError(
                    "the pinned TMAX backend does not expose loss_fn='grpo'; "
                    "use the GRPO-family 'dapo', 'cispo', 'dppo', or 'tvpo' objective"
                )
            return self

        if self.distillation is None:
            raise ValueError("backend.kind='verl_opd' requires a distillation section")
        if self.task.kind == "code":
            raise ValueError("verl_opd currently supports prompt and single-turn math tasks; use TMAX for code RLVR")
        if not self.rollout.colocate_with_learner:
            raise ValueError("verl_opd requires rollout.colocate_with_learner=true")
        if rollout_total != learner_total:
            raise ValueError(
                "colocated verl rollout engines must cover every learner GPU: "
                "rollout.engines * tensor_parallel_size must equal total learner GPUs"
            )
        if self.rollout.weight_transfer != "broadcast":
            raise ValueError("hierarchical TMAX weight transfer is not valid for colocated verl rollouts")
        if self.rollout.inflight_updates:
            raise ValueError("verl_opd manages rollout synchronization internally; set inflight_updates=false")
        if self.rollout.async_steps != 0 or self.rollout.active_sampling:
            raise ValueError("verl_opd currently uses synchronous sampling; set async_steps=0 and active_sampling=false")
        if self.rollout.gdn_prefill_backend is not None:
            raise ValueError("gdn_prefill_backend is a TMAX-only option; set it to null for verl_opd")
        if self.training.loss != "grpo":
            raise ValueError("verl_opd uses verl's GRPO-compatible actor path; set training.loss='grpo'")
        if self.training.sequence_parallel_size != 1:
            raise ValueError("verl_opd adapter currently requires sequence_parallel_size=1")
        if self.training.checkpoint_state_freq or self.training.checkpoint_state_directory:
            raise ValueError("verl_opd uses trainer.save_freq checkpoints; disable TMAX checkpoint-state settings")
        if len(set(learners)) != 1:
            raise ValueError("verl_opd requires a uniform learner_gpus_per_node layout")
        if len(self.distillation.teacher_gpus_per_node) > self.platform.nodes:
            raise ValueError("teacher_gpus_per_node has more entries than allocated nodes")
        if any(
            value < 1 or value > self.platform.gpus_per_node
            for value in self.distillation.teacher_gpus_per_node
        ):
            raise ValueError("every teacher_gpus_per_node value must be in [1, gpus_per_node]")
        if len(set(self.distillation.teacher_gpus_per_node)) != 1:
            raise ValueError("verl_opd requires a uniform teacher_gpus_per_node layout")
        configured_teacher_gpus = sum(teacher.gpu_count for teacher in self.distillation.teachers)
        if configured_teacher_gpus != teacher_total:
            raise ValueError(
                f"teacher replicas require {configured_teacher_gpus} GPUs but teacher pool has {teacher_total}"
            )
        teacher_node_width = self.distillation.teacher_gpus_per_node[0]
        teacher_offset = 0
        for teacher in self.distillation.teachers:
            replica_width = teacher.inference.world_size
            expected_span = (replica_width + teacher_node_width - 1) // teacher_node_width
            for replica in range(teacher.num_replicas):
                first_node = teacher_offset // teacher_node_width
                last_node = (teacher_offset + replica_width - 1) // teacher_node_width
                if last_node - first_node + 1 != expected_span:
                    raise ValueError(
                        f"teacher {teacher.name} replica {replica} crosses an avoidable node boundary; "
                        "reorder teachers or adjust replica parallelism"
                    )
                teacher_offset += replica_width
        if not self.model.local_path or not self.model.revision or not self.model.manifest_path:
            raise ValueError("verl_opd requires model.local_path, model.revision, and model.manifest_path")
        if self.training.total_episodes % samples:
            raise ValueError("verl_opd total_episodes must be divisible by rollout samples per step")
        if (
            self.backend.verl is not None
            and self.backend.verl.ppo_mini_batch_size is not None
            and self.rollout.unique_prompts % self.backend.verl.ppo_mini_batch_size
        ):
            raise ValueError("verl ppo_mini_batch_size must divide rollout.unique_prompts")
        if self.distillation.use_task_rewards and self.task.kind == "prompt":
            raise ValueError("prompt-only OPD has no verifier reward; set use_task_rewards=false")
        if self.distillation.use_task_rewards and self.rollout.samples_per_prompt < 2:
            raise ValueError("hybrid OPD+RLVR requires at least two samples per prompt")
        if any(dataset.weight != 1.0 for dataset in self.datasets):
            raise ValueError("verl_opd does not map dataset weights; pre-mix data and set every weight to 1.0")
        return self

    def as_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env_references(value: Any) -> Any:
    """Replace ``${NAME}`` in every string of a parsed config with the environment value.

    Site-specific values (Slurm account, personal work/scratch roots) live in an untracked settings file
    (``leonardo.env``) instead of the tracked configs. An unset variable is an error, not an empty string.
    """
    if isinstance(value, dict):
        return {key: expand_env_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_env_references(item) for item in value]
    if isinstance(value, str):
        def substitute(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"config references ${{{name}}} but it is not set (source the site settings file)")
            return os.environ[name]

        return _ENV_REFERENCE.sub(substitute, value)
    return value


def config_env_references(path: str | Path) -> dict[str, str]:
    """The ``${NAME}`` variables a config file uses, with their current values (unset ones are omitted)."""
    names = sorted(set(_ENV_REFERENCE.findall(Path(path).read_text())))
    return {name: os.environ[name] for name in names if name in os.environ}


def load_config(path: str | Path) -> RunConfig:
    config_path = Path(path)
    raw: Any = expand_env_references(yaml.safe_load(config_path.read_text()))
    config = RunConfig.model_validate(raw)
    system_prompt = config.task.system_prompt_file
    if system_prompt and not Path(system_prompt).is_absolute():
        config.task.system_prompt_file = str((config_path.parent / system_prompt).resolve())
    return config


def materialize_config(
    template: str | Path,
    output: str | Path,
    *,
    run_name: str,
    model_id: str,
    model_path: str,
    output_root: str,
    dataset_path: str | None = None,
) -> RunConfig:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_name):
        raise ValueError("run_name must contain only lowercase letters, digits, underscores, and hyphens")

    config = load_config(template)
    raw = config.model_dump(mode="json")
    raw["name"] = run_name
    raw["model"]["name_or_path"] = model_id
    raw["model"]["local_path"] = model_path
    if dataset_path is not None:
        if len(raw["datasets"]) != 1:
            raise ValueError("--dataset can only replace a template containing exactly one dataset")
        raw["datasets"][0]["path"] = dataset_path

    root = output_root.rstrip("/")
    raw["output"]["directory"] = f"{root}/outputs/{run_name}"
    raw["output"]["rollout_directory"] = f"{root}/rollouts/{run_name}"
    raw["output"]["experiment_name"] = run_name.replace("-", "_")
    raw["training"]["checkpoint_state_directory"] = f"{root}/outputs/{run_name}-state"

    materialized = RunConfig.model_validate(raw)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(materialized.model_dump(mode="json"), sort_keys=False))
    return materialized
