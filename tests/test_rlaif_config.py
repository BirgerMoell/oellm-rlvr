"""RLAIF (reward_model) configuration: validation guards, topology and the rendered job (docs/rlaif.md)."""

import copy
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from oellm_rlvr.config import RunConfig, expand_env_references, load_config
from oellm_rlvr.slurm import render_slurm
from oellm_rlvr.topology import build_topology

ROOT = Path(__file__).parents[1]
E8_8NODE = ROOT / "configs" / "lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml"
SITE = {"OELLM_ACCOUNT": "project_1", "OELLM_WORK": "/scratch/project_1/u", "OELLM_SCRATCH": "/scratch/project_1/u"}


@pytest.fixture
def site(monkeypatch):
    for name, value in SITE.items():
        monkeypatch.setenv(name, value)


def _raw(path=E8_8NODE):
    return expand_env_references(yaml.safe_load(path.read_text()))


def test_rlaif_config_validates_and_keeps_the_reward_nodes_out_of_ray(site):
    cfg = load_config(E8_8NODE)
    assert cfg.ray_nodes == 7
    topo = build_topology(cfg).as_dict()
    assert topo["reward_model_nodes"] == 1 and topo["reward_model_servers"] == 4
    assert topo["reward_model_gpus"] == 8 and topo["spare_gpus"] == 0
    assert topo["learner_gpus"] == 32 and topo["rollout_gpus"] == 24
    assert cfg.rollout.engines == 24 and cfg.rollout.async_steps == 3 and cfg.rollout.inference_batch_size == 96
    assert cfg.rollout.temperature == 1.0 and cfg.rollout.unique_prompts == 128 and cfg.rollout.samples_per_prompt == 8
    assert cfg.rollout.enforce_eager is False
    assert cfg.training.total_episodes == 524288
    assert cfg.output.save_trainer_logprobs is False
    assert cfg.output.wandb_mode == "offline" and cfg.output.wandb_entity == "local"
    for flag in (
        "OELLM_PATCH_REWARD_MODEL_VERIFIER",
        "OELLM_RM_REQUIRE_NONEMPTY_THINK",
        "OELLM_PATCH_CHUNKED_LOGPROBS",
        "OELLM_PATCH_BALANCED_PACKING",
        "OELLM_PATCH_FAST_TILED_GRPO",
        "OELLM_PATCH_PACKED_WEIGHT_SYNC",
        "OELLM_PATCH_ZERO3_REF_CHECKPOINT",
    ):
        assert cfg.environment[flag] == "1"
    assert cfg.environment["OELLM_HIERARCHICAL_TREE"] == "binomial"
    assert "NCCL_DEBUG" not in cfg.environment and "NCCL_DEBUG_SUBSYS" not in cfg.environment
    assert cfg.reward_model.not_scored_reward == 0.0 and cfg.reward_model.weight == 1.0
    assert "--non_stop_penalty" not in cfg.backend.extra_args


@pytest.mark.parametrize(("change", "message"), [
    (lambda r: r["backend"]["extra_args"].extend(["--non_stop_penalty", "True"]), "non_stop_penalty"),
    (lambda r: r["backend"]["extra_args"].extend(["--system_prompt_override_file", "/x.txt"]), "system prompt"),
    (lambda r: r["task"].update(system_prompt_file="/x.txt"), "system prompt"),
    (lambda r: r["backend"]["extra_args"].append("--mask_non_submitting_completions"), "mask"),
    (lambda r: r["backend"]["extra_args"].extend(["--advantage_normalization_type", "maxrl"]), "maxrl"),
    (lambda r: r["environment"].pop("OELLM_PATCH_REWARD_MODEL_VERIFIER"), "OELLM_PATCH_REWARD_MODEL_VERIFIER"),
    (lambda r: r["reward_model"].update(nodes=8), "at least one node"),
    (lambda r: r["reward_model"].update(tensor_parallel_size=3), "divide"),
    (lambda r: r["reward_model"].update(breaker_failures=60), "breaker_window"),
    (lambda r: r["environment"].update(RAY_NUM_CPUS="32"), "RAY_NUM_CPUS"),
])
def test_rlaif_guards(site, change, message):
    raw = copy.deepcopy(_raw())
    change(raw)
    with pytest.raises(ValidationError, match=message):
        RunConfig.model_validate(raw)


def test_staged_policy_keeps_a_stable_tokenizer_path_for_the_dataset_cache(site):
    from oellm_rlvr.backend import build_backend_argv

    config = load_config(E8_8NODE)
    argv = build_backend_argv(config)
    # the launcher swaps --model_name_or_path for the job's /tmp copy; the tokenizer path (TMAX's cache key) stays
    assert argv[argv.index("--tokenizer_name_or_path") + 1] == config.model.local_path
    raw = copy.deepcopy(_raw())
    raw["model"]["stage_to_local"] = False
    assert "--tokenizer_name_or_path" not in build_backend_argv(RunConfig.model_validate(raw))


def test_non_stop_penalty_off_is_allowed(site):
    raw = copy.deepcopy(_raw())
    raw["backend"]["extra_args"].extend(["--non_stop_penalty", "False"])
    RunConfig.model_validate(raw)


def test_rlaif_job_splits_the_nodes_exports_the_settings_and_watches_the_reward_model(site):
    script = render_slurm(load_config(E8_8NODE), E8_8NODE)
    assert "RAY_NNODES=7\nRM_NNODES=1\n" in script
    assert 'RM_NODELIST="$(IFS=,; echo "${NODES[*]:$RAY_NNODES}")"' in script
    for line in ('export OELLM_RM_WEIGHT=1.0', 'export OELLM_RM_TRUNCATED_REWARD=-4.0',
                 'export OELLM_RM_NOT_SCORED_REWARD=0.0', 'export OELLM_RM_DEADLINE_SECONDS=1800.0',
                 'export OELLM_RM_FATAL_FILE="$RM_RUN/fatal-${SLURM_JOB_ID}.json"',
                 'export OELLM_RM_POLICY_TOKENIZER="$OELLM_STAGED_MODEL_PATH"'):
        assert line in script
    # the settings reach Ray: exported before the Ray step starts
    assert script.index("export OELLM_RM_FATAL_FILE") < script.index('bash "$CONTROL_ROOT/scripts/ray_node.sh"')
    # every Ray-side step stays off the reward-model node
    for marker in ('bash "$CONTROL_ROOT/scripts/ray_node.sh"', "scripts/preflight_gpu.py"):
        step = script.split(marker, 1)[0].rsplit("srun ", 1)[1]
        assert '-w "$RAY_NODELIST"' in step and '--nodes="$RAY_NNODES"' in step
    rm_step = script.split('bash "$CONTROL_ROOT/scripts/reward_model_node.sh"', 1)[0].rsplit("srun ", 1)[1]
    assert '-w "$RM_NODELIST"' in rm_step and "--gpus-per-task=mi250:" in rm_step
    # readiness wait, then the driver in the background under the watchdog
    assert script.index("rm_ready=0") < script.index("run-backend --config")
    tail = script.split("run-backend --config", 1)[1]
    assert "DRIVER_PID=$!" in tail and '[[ -s "$OELLM_RM_FATAL_FILE" ]]' in tail and "exit 6" in tail
    # path-only runtime: Ray through its module entry point, the overlay on PYTHONPATH
    assert 'RAY_BIN="scripts/ray_module.sh"' in script
    assert '[[ "$RAY_BIN" == /* ]] || RAY_BIN="$CONTROL_ROOT/$RAY_BIN"' in script
    assert 'EXTRA_PYTHONPATH="/scratch/project_1/u/oellm-rl/runtime/tmax-overlay:' in script
    # the image's own PYTHONPATH wins inside the container, so every step that runs Ray or the control plane
    # passes it (job 24015133: the readiness check without it could not import Ray)
    commands = [line for line in script.replace("\\\n", " ").splitlines() if "singularity exec" in line]
    runs = [line for line in commands if '"$RAY_BIN"' in line or '"$PYTHON_BIN"' in line or "ray_node.sh" in line]
    assert len(runs) == 4      # preflight, the Ray step, the readiness check, the driver
    for line in runs:
        assert 'PYTHONPATH="$PYTHONPATH"' in line, line
    # host python3 (3.6) must not load the control plane's sitecustomize through the exported PYTHONPATH
    assert "python3 -c" not in script and script.count("python3 -I -c") == 2
    # host CA bundle leak is cleared before starting containers
    assert "unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE NODE_EXTRA_CA_CERTS" in script


def test_rlaif_shared_node_topology(site, tmp_path):
    from oellm_rlvr.backend import build_backend_argv

    # OutputConfig.save_trainer_logprobs and RolloutConfig.inference_batch_size wire cleanly to argv and sbatch,
    # and shared-node reward_model.nodes=0 shares the upper GPUs of the last Ray node via ray_and_rm_node.sh.
    raw = copy.deepcopy(_raw(E8_8NODE))
    raw["platform"]["nodes"] = 2
    raw["training"]["learner_gpus_per_node"] = [8]
    raw["rollout"]["engines"] = 4
    raw["rollout"]["inference_batch_size"] = 24
    raw["output"]["save_trainer_logprobs"] = False
    raw["reward_model"]["nodes"] = 0
    raw["reward_model"]["servers"] = 2
    shared = RunConfig.model_validate(raw)
    assert shared.ray_nodes == 2 and shared.shared_rm_gpus == 4 and shared.reward_model_servers == 2
    topo = build_topology(shared).as_dict()
    assert topo["capacity_gpus"] == 12 and topo["spare_gpus"] == 0
    assert topo["reward_model_nodes"] == 0 and topo["reward_model_gpus"] == 4 and topo["reward_model_servers"] == 2
    argv = build_backend_argv(shared)
    assert argv[argv.index("--save_trainer_logprobs") + 1] == "false"
    assert argv[argv.index("--vllm_inference_batch_size") + 1] == "24"
    script = render_slurm(shared, E8_8NODE)
    assert "export OELLM_VLLM_INFERENCE_BATCH_SIZE=24" in script
    assert 'bash "$CONTROL_ROOT/scripts/ray_and_rm_node.sh"' in script
    assert "SHARED_RM_GPUS=4" in script
    assert 'ACCELERATOR="rocm"' in script
    helper_text = (ROOT / "scripts" / "ray_and_rm_node.sh").read_text()
    assert '-u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$RAY_DEVS"' in helper_text
    if shutil.which("bash"):
        job = tmp_path / "shared.sh"
        job.write_text(script)
        res = subprocess.run(["bash", "-n", str(job)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        res2 = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "ray_and_rm_node.sh")], capture_output=True, text=True)
        assert res2.returncode == 0, res2.stderr

    # Shared-node validation guards
    bad_missing = copy.deepcopy(raw)
    bad_missing["reward_model"]["servers"] = None
    with pytest.raises(ValidationError, match="servers must be set"):
        RunConfig.model_validate(bad_missing)

    bad_over = copy.deepcopy(raw)
    bad_over["reward_model"]["servers"] = 4   # 4 * 2 = 8 GPUs leaves 0 for Ray
    with pytest.raises(ValidationError, match="leave at least one GPU"):
        RunConfig.model_validate(bad_over)

    bad_dedicated_servers = copy.deepcopy(_raw(E8_8NODE))
    bad_dedicated_servers["reward_model"]["servers"] = 2
    with pytest.raises(ValidationError, match="only supported when reward_model.nodes=0"):
        RunConfig.model_validate(bad_dedicated_servers)


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("name", [
    "lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml",
    "lumi-code-qwen35-2b-smoke.yaml",
    "leonardo-grpo-math-oellm9b-e8-canary.yaml",
    "leonardo-grpo-math-oellm9b-think-code.yaml",
])
def test_rendered_jobs_are_valid_bash(site, tmp_path, name):
    path = ROOT / "configs" / name
    script = render_slurm(load_config(path), path)
    job = tmp_path / "job.sh"
    job.write_text(script)
    result = subprocess.run(["bash", "-n", str(job)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_search_server_runs_in_the_container_without_a_host_venv(site):
    path = ROOT / "configs" / "leonardo-grpo-math-oellm9b-e8-canary.yaml"
    raw = expand_env_references(yaml.safe_load(path.read_text()))
    assert raw["search_api"]["python"]
    host = render_slurm(RunConfig.model_validate(raw), path)
    raw["search_api"]["python"] = None
    contained = render_slurm(RunConfig.model_validate(raw), path)
    search = lambda script: script.split("scripts/wiki_search.py", 1)[0].rsplit("srun ", 1)[1]  # noqa: E731
    assert "singularity exec" not in search(host)
    assert 'singularity exec -B "$BIND" "$CONTAINER"' in search(contained) and '"$PYTHON_BIN"' in contained


def test_code_server_binds_no_host_interpreter_without_a_backend_venv(site):
    script = render_slurm(load_config(ROOT / "configs" / "leonardo-grpo-math-oellm9b-think-code.yaml"),
                          ROOT / "configs" / "leonardo-grpo-math-oellm9b-think-code.yaml")
    block = script.split("CODE_BINDS=(", 1)[1].split("CODE_API_PID=$!", 1)[0]
    assert 'if [[ -d "$BACKEND_ROOT/.venv" ]]; then' in block
    assert 'elif [[ -n "$EXTRA_PYTHONPATH" ]]; then' in block
    assert '"${CODE_BINDS[@]}"' in block and 'PYTHONPATH="$CODE_PYTHONPATH"' in block
