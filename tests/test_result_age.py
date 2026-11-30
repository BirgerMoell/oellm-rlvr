"""TMAX's stale-result limit (rollout.max_result_age_steps, OELLM_MAX_RESULT_AGE_STEPS; docs/rlaif.md)."""

import copy
import inspect
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from pydantic import ValidationError

from oellm_rlvr import compat
from oellm_rlvr.config import RunConfig, expand_env_references, load_config
from oellm_rlvr.slurm import render_slurm

ROOT = Path(__file__).parents[1]
RLAIF_CONFIG = ROOT / "configs" / "lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml"
SITE = {"OELLM_ACCOUNT": "project_1", "OELLM_WORK": "/scratch/project_1/u", "OELLM_SCRATCH": "/scratch/project_1/u"}


def _module():
    module = ModuleType("fake_data_loader")
    calls = []

    def accumulate_inference_batches(queue, config, *, num_prompts, max_result_age_steps=None, **kwargs):
        calls.append(max_result_age_steps)
        return num_prompts

    module.accumulate_inference_batches = accumulate_inference_batches
    return module, calls


def test_the_limit_replaces_async_steps_where_tmax_passes_one(monkeypatch):
    module, calls = _module()
    monkeypatch.setenv("OELLM_MAX_RESULT_AGE_STEPS", "32")
    assert compat.patch_result_age_limit(module) and module._oellm_result_age_limit == 32
    assert module.accumulate_inference_batches("q", "c", num_prompts=16, max_result_age_steps=2) == 16
    module.accumulate_inference_batches("q", "c", num_prompts=4)                       # evaluation: no limit
    module.accumulate_inference_batches("q", "c", num_prompts=4, max_result_age_steps=None)
    assert calls == [32, None, None]
    assert not compat.patch_result_age_limit(module)                                   # once per module
    assert module.accumulate_inference_batches.__name__ == "accumulate_inference_batches"


def test_without_the_variable_nothing_changes(monkeypatch):
    module, _ = _module()
    original = module.accumulate_inference_batches
    monkeypatch.delenv("OELLM_MAX_RESULT_AGE_STEPS", raising=False)
    assert not compat.patch_result_age_limit(module) and module.accumulate_inference_batches is original
    monkeypatch.setenv("OELLM_MAX_RESULT_AGE_STEPS", "0")
    with pytest.raises(ValueError):
        compat.patch_result_age_limit(module)


@pytest.fixture
def site(monkeypatch):
    for name, value in SITE.items():
        monkeypatch.setenv(name, value)


def test_config_validates_and_renders_the_limit(site):
    raw = expand_env_references(yaml.safe_load(RLAIF_CONFIG.read_text()))
    script = render_slurm(RunConfig.model_validate(raw), RLAIF_CONFIG)
    assert "export OELLM_MAX_RESULT_AGE_STEPS=32\n" in script
    assert script.index("export OELLM_MAX_RESULT_AGE_STEPS") < script.index('bash "$CONTROL_ROOT/scripts/ray_node.sh"')
    low = copy.deepcopy(raw)
    low["rollout"]["max_result_age_steps"] = 1          # below async_steps 3
    with pytest.raises(ValidationError, match="max_result_age_steps"):
        RunConfig.model_validate(low)
    unset = copy.deepcopy(raw)
    del unset["rollout"]["max_result_age_steps"]
    assert "OELLM_MAX_RESULT_AGE_STEPS" not in render_slurm(RunConfig.model_validate(unset), RLAIF_CONFIG)


def test_stage5_recipes_keep_tmax_rule(site):
    for name in ("w1a", "w2", "w3", "e8"):
        config = load_config(ROOT / "configs" / f"leonardo-grpo-math-oellm9b-{name}.yaml")
        assert config.rollout.max_result_age_steps is None


def test_tmax_passes_the_limit_by_keyword():
    data_loader = pytest.importorskip("open_instruct.data_loader")
    assert "max_result_age_steps" in inspect.signature(data_loader.accumulate_inference_batches).parameters
    # the training call site, which the patch rewrites (TMAX 3f80d37 data_loader.py:1653)
    source = inspect.getsource(data_loader)
    assert source.count("max_result_age_steps=self.config.async_steps") == 1
    assert source.count("accumulate_inference_batches(") >= 2   # the definition and the training call
