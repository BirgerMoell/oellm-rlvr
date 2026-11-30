"""The reward_model verifier inside TMAX's own reward path (open_instruct at the pinned commit): verifier
registration, RewardConfig.build, apply_verifiable_reward, non_stop_penalty and the env metrics. Runs where TMAX
imports (its venv, or `PYTHONPATH=$BACKEND_ROOT`); skipped elsewhere."""

import asyncio
import collections
import json
import logging
from types import SimpleNamespace

import pytest

gtu = pytest.importorskip("open_instruct.ground_truth_utils")

from oellm_rlvr import compat  # noqa: E402
from test_reward_model_verifier import _Client, _ids, _Tokenizer  # noqa: E402


@pytest.fixture
def tmax(tmp_path, monkeypatch):
    monkeypatch.setenv("OELLM_RM_FATAL_FILE", str(tmp_path / "fatal.json"))
    compat.patch_reward_model_verifier(gtu)
    client = _Client()
    compat._RM.clear()
    compat._RM.update(logger=logging.getLogger("test-rm"), client=client, tokenizer=_Tokenizer(), stop_ids={1000},
                      truncated=-4.0, no_answer=-4.0, not_scored=0.0, deadline=0.05, breaker=10,
                      recent=collections.deque(maxlen=50), counts=collections.Counter(),
                      fatal_file=str(tmp_path / "fatal.json"), fatal_written=False)
    yield SimpleNamespace(client=client, fatal=tmp_path / "fatal.json")
    compat._RM.clear()


def _request_info(n):
    from open_instruct.data_types import RequestInfo

    return RequestInfo(num_calls=[0] * n, timeouts=[False] * n, tool_errors=[""] * n, tool_outputs=[""] * n,
                       tool_runtimes=[0.0] * n, tool_calleds=[False] * n, tool_call_stats=[[] for _ in range(n)],
                       rollout_states=[{} for _ in range(n)])


def _run(config, outputs, label, query):
    n = len(outputs)
    infos = _request_info(n)
    scores, metrics = asyncio.run(config.build()([o for o, _ in outputs], ["?"] * n, [label] * n,
                                                 ["reward_model"] * n, [f for _, f in outputs], infos, [query] * n))
    return scores, metrics, infos


def test_registered_like_every_verifier_and_scored_through_tmax(tmax):
    assert gtu.RewardModelVerifier in gtu.VerifierFunction.__subclasses__()      # build_all_verifiers' rule
    verifier = gtu.RewardModelVerifier(gtu.RewardModelVerifier.get_config_class().from_args(SimpleNamespace()))
    assert verifier.name == "reward_model"
    config = gtu.RewardConfig(verification_reward=1.0, verifier_functions={verifier.name: verifier})
    label = json.dumps({"messages": [{"role": "user", "content": "Hej?"}], "mode": "default"})
    outputs = [(_ids("abc"), "stop"), (_ids("abcde"), "stop"), (_ids("ab", end=False), "length")]
    scores, metrics, infos = _run(config, outputs, label, "user: Hej?")
    assert scores == [3.0, 5.0, -4.0] and len(tmax.client.calls) == 1
    assert metrics["objective/reward_model_reward"] == pytest.approx(4.0 / 3)
    assert infos.rollout_states[0]["info"]["rm_raw"] == 3.0 and infos.rollout_states[2]["info"]["rm_truncated"] == 1


def test_diagnostics_become_env_metrics(tmax):
    data_loader = pytest.importorskip("open_instruct.data_loader")
    verifier = gtu.RewardModelVerifier()
    config = gtu.RewardConfig(verification_reward=1.0, verifier_functions={verifier.name: verifier})
    label = json.dumps({"messages": [{"role": "user", "content": "Hej?"}], "mode": "default"})
    outputs = [(_ids("abc"), "stop"), (_ids("abcde"), "stop"), (_ids("ab", end=False), "length")]
    _, _, infos = _run(config, outputs, label, "user: Hej?")
    env = data_loader._aggregate_env_metrics(infos.rollout_states)
    assert env["env/reward_model/rm_raw"] == 4.0                                 # scored answers only
    assert env["env/reward_model/rm_scored"] == pytest.approx(2 / 3)
    assert env["env/reward_model/rm_truncated"] == pytest.approx(1 / 3)
    assert "env/reward_model/rm_status" not in env


def test_non_stop_penalty_replaces_the_truncation_floor(tmax):
    """--non_stop_penalty runs after the verifiers and overrides the RM floor (the config rejects it, docs/rlaif.md)."""
    verifier = gtu.RewardModelVerifier()
    config = gtu.RewardConfig(verification_reward=1.0, verifier_functions={verifier.name: verifier},
                              non_stop_penalty=True, non_stop_penalty_value=-0.5)
    label = json.dumps({"messages": [{"role": "user", "content": "q"}], "mode": "default"})
    scores, _, _ = _run(config, [(_ids("abc"), "stop"), (_ids("ab", end=False), "length")], label, "user: q")
    assert scores == [3.0, -0.5]


def test_an_injected_system_prompt_is_caught(tmax):
    verifier = gtu.RewardModelVerifier()
    config = gtu.RewardConfig(verification_reward=1.0, verifier_functions={verifier.name: verifier})
    label = json.dumps({"messages": [{"role": "user", "content": "q"}], "mode": "default"})
    scores, _, infos = _run(config, [(_ids("abc"), "stop")] * 2, label, "system: Be brief.\nuser: q")
    assert scores == [0.0, 0.0] and infos.rollout_states[0]["info"]["rm_status"] == "prompt_mismatch"
    assert json.loads(tmax.fatal.read_text())["status"] == "prompt_mismatch"
