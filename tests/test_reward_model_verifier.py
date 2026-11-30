"""The reward_model verifier and its group hook (compat.patch_reward_model_verifier) against a stand-in for TMAX's
ground_truth_utils that mirrors RewardConfig.build and apply_verifiable_reward at commit 3f80d37.
tests/test_reward_model_tmax.py runs the same checks against the real module where TMAX can be imported."""

import asyncio
import collections
import dataclasses
import json
import logging
from types import ModuleType, SimpleNamespace

import pytest

from oellm_rlvr import compat
from oellm_rlvr.reward_model import RewardRequestRejected


class _Tokenizer:
    """characters as tokens; ids >= 1000 are special"""

    all_special_ids = [1000, 1001]
    names = {1000: "<|im_end|>", 1001: "<|im_start|>"}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(("" if skip_special_tokens else self.names[i]) if i >= 1000 else chr(i) for i in ids)


def _ids(text, end=True):
    return [ord(c) for c in text] + ([1000] if end else [])


class _Client:
    """RewardClient stand-in: the reward of an answer is its length"""

    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    async def ascore(self, items):
        self.calls.append(list(items))
        if self.fail is not None:
            raise self.fail
        return {"rewards": [float(len(i["answer"])) for i in items], "tokens": [10] * len(items),
                "cut": [False] * len(items), "cached": [5] * len(items)}


def fake_ground_truth_utils() -> ModuleType:
    """VerifierFunction, VerificationResult and RewardConfig.build as in TMAX 3f80d37 (reduced to the reward path)."""
    module = ModuleType("fake_ground_truth_utils")
    module.logger = logging.getLogger("fake_ground_truth_utils")

    @dataclasses.dataclass
    class VerificationResult:
        score: float
        cost: float = 0.0
        reasoning: str | None = None

    class VerifierFunction:
        def __init__(self, name, weight=1.0, verifier_config=None):
            self.name, self.weight, self.verifier_config = name, weight, verifier_config

        async def async_call(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
            return self(tokenized_prediction, prediction, label, query, rollout_state)

    @dataclasses.dataclass
    class RewardConfig:
        verification_reward: float = 1.0
        non_stop_penalty: bool = False
        non_stop_penalty_value: float = -10.0
        verifier_functions: dict = dataclasses.field(default_factory=dict)

        def build(self):
            async def reward_fn(responses, decoded_responses, ground_truths, datasets, finish_reasons, infos,
                                queries=None):
                rollout_states = infos.rollout_states or [{}] * len(decoded_responses)
                queries = queries or [None] * len(responses)
                tasks, meta = [], []
                for i, (tok, pred, gt, ds, query, state) in enumerate(
                        zip(responses, decoded_responses, ground_truths, datasets, queries, rollout_states)):
                    for g, d in zip([gt] if isinstance(gt, str) else gt, [ds] if isinstance(ds, str) else ds):
                        verifier = self.verifier_functions.get(d.lower())
                        if verifier is None:
                            continue
                        tasks.append(verifier.async_call(tokenized_prediction=tok, prediction=pred, label=g,
                                                         query=query, rollout_state=state))
                        meta.append((i, verifier.weight))
                results = await asyncio.gather(*tasks)
                scores = [0.0] * len(responses)
                for result, (i, weight) in zip(results, meta):
                    scores[i] += self.verification_reward * result.score * weight
                if self.non_stop_penalty:
                    scores = [self.non_stop_penalty_value if f != "stop" else s for s, f in zip(scores, finish_reasons)]
                return scores, {}

            return reward_fn

    module.VerificationResult = VerificationResult
    module.VerifierFunction = VerifierFunction
    module.RewardConfig = RewardConfig
    return module


@pytest.fixture
def rm(tmp_path, monkeypatch):
    """a patched module, a fake client and this process's reward-model state; returns a call helper"""
    monkeypatch.setenv("OELLM_RM_WEIGHT", "0.5")
    monkeypatch.setenv("OELLM_RM_FATAL_FILE", str(tmp_path / "fatal.json"))
    module = fake_ground_truth_utils()
    assert compat.patch_reward_model_verifier(module) and not compat.patch_reward_model_verifier(module)
    client = _Client()
    compat._RM.clear()
    compat._RM.update(logger=logging.getLogger("test-rm"), client=client, tokenizer=_Tokenizer(), stop_ids={1000},
                      truncated=-4.0, no_answer=-3.0, not_scored=0.0, deadline=0.05, breaker=2,
                      recent=collections.deque(maxlen=50), counts=collections.Counter(),
                      fatal_file=str(tmp_path / "fatal.json"), fatal_written=False)
    verifier = module.RewardModelVerifier()
    reward_fn = module.RewardConfig(verifier_functions={verifier.name: verifier}).build()

    def call(outputs, label, queries=True, dataset="reward_model", states=None):
        """outputs: [(token ids, finish reason)]; -> (scores, rollout states)"""
        n = len(outputs)
        infos = SimpleNamespace(rollout_states=states if states is not None else [{} for _ in range(n)])
        contract = json.loads(label) if isinstance(label, str) and label.startswith("{") else None
        flat = compat.flatten_conversation(contract["messages"]) if contract else "user: ?"
        query = flat if queries is True else queries
        scores, _ = asyncio.run(reward_fn([o for o, _ in outputs], ["?"] * n, [label] * n, [dataset] * n,
                                          [f for _, f in outputs], infos, [query] * n))
        return scores, infos.rollout_states

    yield SimpleNamespace(module=module, client=client, call=call, fatal=tmp_path / "fatal.json", verifier=verifier)
    compat._RM.clear()


def _label(text="Hej?", mode="default", **extra):
    return json.dumps({"messages": [{"role": "user", "content": text, **extra}], "mode": mode})


def test_one_request_per_group_with_fixed_rewards_for_outputs_without_an_answer(rm):
    outputs = [(_ids("abc"), "stop"), (_ids("abc"), "stop"), (_ids("abcdef", end=False), "length"),
               (_ids("<think>x</think>y"), "stop"), (_ids("hello"), "stop")]
    scores, states = rm.call(outputs, _label(rl_mode="default"))
    assert scores == [1.5, 1.5, -2.0, -1.5, 2.5]                 # weight 0.5: RM 3 and 5, floors -4 and -3
    assert rm.client.calls == [[{"messages": [{"role": "user", "content": "Hej?"}], "answer": "abc"},
                                {"messages": [{"role": "user", "content": "Hej?"}], "answer": "hello"}]]
    info = [s["info"] for s in states]
    assert all(i["env_name"] == "reward_model" for i in info)
    assert [i["rm_status"] for i in info] == ["ok", "ok", "truncated", "think_tag", "ok"]
    assert [i["rm_scored"] for i in info] == [1, 1, 0, 0, 1]
    assert info[0]["rm_raw"] == 3.0 and info[0]["rm_cached_fraction"] == 0.5 and info[0]["rm_attempts"] == 1
    assert info[2]["rm_truncated"] == 1 and info[3]["rm_no_answer"] == 1 and "rm_raw" not in info[2]
    assert not rm.fatal.exists()


def test_thinking_rows_are_scored_on_the_answer_after_the_trace(rm, monkeypatch):
    scores, states = rm.call([(_ids("plan</think>\n\nabcd"), "stop"), (_ids("no end"), "stop"),
                              (_ids("<think>\n\n</think>\n\nab"), "stop")],
                             _label(mode="thinking"))
    assert scores == [2.0, -1.5, 1.0] and rm.client.calls[0][0]["answer"] == "ab"
    assert states[1]["info"]["rm_status"] == "unclosed_think"
    assert states[0]["info"]["rm_is_thinking"] == 1 and states[0]["info"]["rm_raw_thinking"] == 4.0
    assert states[0]["info"]["rm_unclosed_think"] == 0 and states[1]["info"]["rm_unclosed_think"] == 1
    assert states[0]["info"]["rm_nonempty_think"] == 1 and states[2]["info"]["rm_nonempty_think"] == 0
    assert "rm_raw_direct" not in states[0]["info"] and "rm_raw_thinking" not in states[1]["info"]
    monkeypatch.setenv("OELLM_RM_REQUIRE_NONEMPTY_THINK", "1")
    scores2, states2 = rm.call([(_ids("plan</think>\n\nabcd"), "stop"), (_ids("<think>\n\n</think>\n\nab"), "stop")],
                               _label(mode="thinking"))
    assert scores2 == [2.0, -1.5]
    assert states2[1]["info"]["rm_status"] == "empty_think" and states2[1]["info"]["rm_empty_think"] == 1
    assert states2[1]["info"]["rm_no_answer"] == 1 and states2[1]["info"]["rm_nonempty_think"] == 0


def test_a_group_without_answers_makes_no_request(rm):
    scores, _ = rm.call([(_ids("a", end=False), "length")] * 3, _label())
    assert scores == [-2.0] * 3 and rm.client.calls == []


def test_an_outage_gives_the_whole_group_one_reward_and_trips_the_breaker(rm):
    rm.client.fail = RuntimeError("reward scoring failed after 5 attempts")
    outputs = [(_ids("abc"), "stop"), (_ids("abcdef", end=False), "length")]
    scores, states = rm.call(outputs, _label())
    assert scores == [0.0, 0.0]                                   # truncated too: no advantage in a failed group
    assert all(s["info"]["rm_infra_error"] == 1 and s["info"]["rm_status"] == "unavailable" for s in states)
    assert len(rm.client.calls) >= 2 and not rm.fatal.exists()    # retried until the deadline
    scores, states = rm.call(outputs, _label("other"))
    assert scores == [0.0, 0.0] and states[0]["info"]["rm_errors_total"] == 2
    assert json.loads(rm.fatal.read_text())["status"] == "breaker"


@pytest.mark.parametrize("case", ["prompt_mismatch", "rejected", "bad_label"])
def test_data_errors_stop_the_run_at_once(rm, case):
    label, queries = _label(), True
    if case == "prompt_mismatch":
        queries = "system: Be brief.\nuser: Hej?"                 # e.g. an added system prompt
    elif case == "rejected":
        rm.client.fail = RewardRequestRejected("400: bad items")
    else:
        label = "not a contract"
    scores, states = rm.call([(_ids("abc"), "stop")] * 2, label, queries=queries)
    assert scores == [0.0, 0.0]
    assert states[0]["info"]["rm_status"] == case and states[0]["info"]["rm_data_error"] == 1
    assert json.loads(rm.fatal.read_text())["status"] == case


def test_rows_without_the_reward_model_are_untouched_and_shared_states_are_split(rm):
    scores, states = rm.call([(_ids("abc"), "stop")] * 2, "4", dataset="gsm8k")
    assert scores == [0.0, 0.0] and states == [{}, {}] and rm.client.calls == []
    shared = {}
    scores, states = rm.call([(_ids("ab"), "stop"), (_ids("abcd"), "stop")], _label(), states=[shared, shared])
    assert scores == [1.0, 2.0] and states[0] is not states[1]
    assert states[0]["info"]["rm_raw"] == 2.0 and states[1]["info"]["rm_raw"] == 4.0


def test_the_verifier_stops_the_run_if_the_hook_is_missing(rm, monkeypatch):
    result = rm.verifier(_ids("abc"), "abc", _label(), rollout_state={})
    assert result.score == 0.0 and json.loads(rm.fatal.read_text())["status"] == "hook_missing"
    monkeypatch.delenv("OELLM_RM_FATAL_FILE")
    with pytest.raises(RuntimeError):
        rm.verifier(_ids("abc"), "abc", _label(), rollout_state={})


def test_the_verifier_pickles_by_value_with_its_weight(rm):
    cloudpickle = pytest.importorskip("cloudpickle")
    copy = cloudpickle.loads(cloudpickle.dumps(rm.verifier))
    assert copy.name == "reward_model" and copy.weight == 0.5
    assert copy(None, "", "", rollout_state={"info": {"rm_reward": 1.25}}).score == 1.25
