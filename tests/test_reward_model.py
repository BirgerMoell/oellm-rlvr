import asyncio
import json

import pytest

from oellm_rlvr.reward_model import (
    RewardClient,
    RewardRequestRejected,
    encode_answer,
    extract_answer,
    make_seq,
    render_prompt_ids,
)


def test_make_seq_keeps_short_sequences_whole():
    assert make_seq([1, 2], [3, 4], [9], 10) == [1, 2, 3, 4, 9]


def test_make_seq_cuts_the_answer_middle_keeping_head_and_tail():
    seq = make_seq(list(range(10)), list(range(100, 140)), [9], 21)
    assert len(seq) == 21 and seq[-1] == 9
    assert seq[:10] == list(range(10))                            # the short prompt stays whole
    assert seq[10:15] == list(range(100, 105))                    # answer head (rem // 2 = 5)
    assert seq[15:20] == list(range(135, 140))                    # answer tail (rem - rem // 2 = 5)


def test_make_seq_shortens_a_long_prompt_to_half_the_window():
    prompt = list(range(1000))
    answer = list(range(5000, 5300))
    seq = make_seq(prompt, answer, [9], 101)
    assert len(seq) == 101 and seq[-1] == 9
    assert seq[:16] == list(range(16))                            # the prompt's first 16 tokens ...
    assert seq[16:50] == prompt[-34:]                             # ... and its end, 50 tokens in all (half of 100)
    assert seq[50:75] == answer[:25]                              # answer head (25)
    assert seq[75:100] == answer[-25:]                            # answer tail (25)


def test_make_seq_handles_very_small_max_len():
    seq = make_seq(list(range(50)), list(range(100, 150)), [9], 11)
    assert len(seq) == 11 and seq[-1] == 9
    assert seq[:2] == [0, 1]                                      # head = min(16, cap // 2) = 2 for cap=5
    assert seq[2:5] == [47, 48, 49]


def test_v2_plain_prompt_and_answer_neutralize_added_tokens():
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    vocab = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz<>|_/ \n:!?0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    vocab["<unk>"] = len(vocab)
    tok_rust = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_rust.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    # Add BOTH a special=True control token and a special=False control token (like Gemma 4 / Qwen <think>)
    tok_rust.add_special_tokens([AddedToken("<|turn>", special=True)])
    tok_rust.add_tokens([AddedToken("<think>", special=False), AddedToken("</think>", special=False)])
    turn_id = tok_rust.token_to_id("<|turn>")
    think_id = tok_rust.token_to_id("<think>")
    end_think_id = tok_rust.token_to_id("</think>")

    class _FastWrapper:
        def __init__(self, inner):
            self._tokenizer = inner

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            out = ""
            for m in messages:
                out += f"<|turn>{m['role']}\n{m['content'].strip()}<|turn>\n"
            if add_generation_prompt:
                out += "<|turn>model\n<think></think>"
            return out

        def __call__(self, text, add_special_tokens=False, split_special_tokens=False):
            return {"input_ids": self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids}

    tok = _FastWrapper(tok_rust)
    msgs = [{"role": "user", "content": "  explain <|turn> and <think>foo</think>  "}]
    p_ids = render_prompt_ids(tok, msgs)
    # Structural template tokens remain live, while injected tags inside user content are split to plain chars!
    assert p_ids.count(turn_id) == 3                              # 2 user turn wrappers + 1 model generation header
    assert p_ids.count(think_id) == 1 and p_ids.count(end_think_id) == 1  # only the template's empty think block

    a_ids = encode_answer(tok, "  <think>secret</think> <|turn> ok  ")
    assert turn_id not in a_ids and think_id not in a_ids and end_think_id not in a_ids
    # Whitespace around the answer is stripped identically to prepare_data.encode_answer
    assert a_ids == encode_answer(tok, "<think>secret</think> <|turn> ok")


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


def test_extract_answer_follows_the_rm_training_rules():
    tok = _Tokenizer()
    assert extract_answer(_ids(" Hej! "), True, tok, {1000}, None) == ("Hej!", "ok")
    assert extract_answer(_ids("Hej") + [1001], True, tok, {1000}, None) == ("Hej", "ok")   # stop tokens dropped
    assert extract_answer(_ids("Hej", end=False), False, tok, {1000}, None) == (None, "truncated")
    assert extract_answer(_ids("<think>x</think> Hej"), True, tok, {1000}, None) == (None, "think_tag")
    assert extract_answer(_ids("reasoning</think>\n\nHej"), True, tok, {1000}, "</think>") == ("Hej", "ok")
    assert extract_answer(_ids("a</think>b</think>c"), True, tok, {1000}, "</think>") == (None, "think_tag")
    assert extract_answer(_ids("still thinking"), True, tok, {1000}, "</think>") == (None, "unclosed_think")
    assert extract_answer(_ids("done</think>"), True, tok, {1000}, "</think>") == ("", "ok")   # empty: scored


def _server(responses, seen, delay=0.0):
    """an aiohttp test server; responses: callables(items) -> (status, body), used one per request"""
    from aiohttp import web

    async def score(request):
        seen.append((request.headers.get("Authorization"), await request.json()))
        if delay:
            await asyncio.sleep(delay)
        status, body = responses.pop(0)(seen[-1][1]["items"]) if responses else (200, None)
        if body is None:
            items = seen[-1][1]["items"]
            body = {"rewards": [float(len(i["answer"])) for i in items], "tokens": [10] * len(items),
                    "cut": [False] * len(items), "cached": [4] * len(items)}
        return web.json_response(body, status=status)

    app = web.Application()
    app.router.add_post("/score", score)
    return app


def _run(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _url(server):
    return str(server.make_url("")).rstrip("/")


def _q(text):
    return [{"role": "user", "content": text}]


def test_client_keeps_order_groups_prompts_and_sends_the_token(tmp_path):
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestServer

    token = tmp_path / "token"
    token.write_text("secret\n")

    async def main():
        seen_a, seen_b = [], []
        async with TestServer(_server([], seen_a)) as a, TestServer(_server([], seen_b)) as b:
            client = RewardClient(urls=[_url(a), _url(b)], token_file=str(token))
            items = [{"messages": _q("one"), "answer": "a"}, {"messages": _q("two"), "answer": "bb"},
                     {"messages": _q("one"), "answer": "ccc"}, {"messages": _q("two"), "answer": "dddd"}]
            out = await client.ascore(items)
            await client.aclose()
            return out, seen_a, seen_b

    out, seen_a, seen_b = _run(main())
    assert out["rewards"] == [1.0, 2.0, 3.0, 4.0] and out["cached"] == [4] * 4
    for seen in (seen_a, seen_b):           # each conversation went to one server, as one request
        assert len(seen) == 1 and seen[0][0] == "Bearer secret"
        assert len({json.dumps(i["messages"]) for i in seen[0][1]["items"]}) == 1


def test_client_balances_concurrent_calls_and_keeps_a_prompt_on_its_server():
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestServer

    async def main():
        seen_a, seen_b = [], []
        slow_a, slow_b = _server([], seen_a, delay=0.05), _server([], seen_b, delay=0.05)
        async with TestServer(slow_a) as a, TestServer(slow_b) as b:
            client = RewardClient(urls=[_url(a), _url(b)])
            # eight one-prompt calls at once (as eight engines' groups would arrive): spread over both servers
            await asyncio.gather(*(client.ascore([{"messages": _q(f"p{k}"), "answer": "x"}] * 4) for k in range(8)))
            spread = (len(seen_a), len(seen_b))
            # one prompt, called again and again while the servers are idle: always the same server
            for _ in range(3):
                await client.ascore([{"messages": _q("again"), "answer": "y"}])
            again = [sum(json.dumps(i["messages"]) == json.dumps(_q("again")) for _, body in seen for i in body["items"])
                     for seen in (seen_a, seen_b)]
            await client.aclose()
            return spread, again, client._inflight

    spread, again, inflight = _run(main())
    assert spread == (4, 4)
    assert sorted(again) == [0, 3]
    assert not +inflight                    # every reservation released


def test_client_retries_on_server_errors_avoids_the_failed_server_and_rejects_bad_items():
    pytest.importorskip("aiohttp")
    from aiohttp.test_utils import TestServer

    async def main():
        seen_bad, seen_good = [], []
        fail = [lambda items: (500, {"detail": "boom"})] * 10
        async with TestServer(_server(fail, seen_bad)) as bad, TestServer(_server([], seen_good)) as good:
            client = RewardClient(urls=[_url(bad), _url(good)], retries=2, backoff=0.0)
            outs = [await client.ascore([{"messages": _q(f"q{k}"), "answer": "xy"}]) for k in range(4)]
            await client.aclose()
        counts = (len(seen_bad), len(seen_good))
        seen = []
        malformed = [lambda items: (200, {"rewards": []})]
        async with TestServer(_server(malformed, seen)) as server:
            client = RewardClient(urls=[_url(server)], retries=1, backoff=0.0)
            retried = await client.ascore([{"messages": _q("q"), "answer": "abc"}])
            await client.aclose()
        async with TestServer(_server([lambda items: (400, {"detail": "bad"})], [])) as server:
            client = RewardClient(urls=[_url(server)])
            with pytest.raises(RewardRequestRejected):
                await client.ascore([{"messages": _q("q"), "answer": "x"}])
            await client.aclose()
        return outs, counts, retried, len(seen)

    outs, counts, retried, malformed_requests = _run(main())
    assert all(o["rewards"] == [2.0] for o in outs)
    assert counts[0] <= 1 and counts[1] == 4       # after one failure the bad server is avoided
    assert retried["rewards"] == [3.0] and malformed_requests == 2


class _Format:
    max_len = 100
    info = {"run": "test-rm"}

    def sequence(self, item):
        if not isinstance(item.get("answer"), str):
            raise ValueError("answer must be a string")
        return [1] * (len(item["answer"]) + 1), False


class _Engine:
    """vLLM stand-in: the reward of a sequence is its length"""

    async def encode(self, prompt, params, request_id):
        from types import SimpleNamespace

        import torch

        yield SimpleNamespace(outputs=SimpleNamespace(data=torch.tensor([float(len(prompt["prompt_token_ids"]))])),
                              num_cached_tokens=0)

    async def do_log_stats(self):
        pass

    def shutdown(self):
        pass


def test_server_scores_items_checks_the_token_and_registers(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("torch")
    pytest.importorskip("vllm")       # TokensPrompt / PoolingParams
    from fastapi.testclient import TestClient

    from oellm_rlvr.reward_model import create_app

    token = tmp_path / "token"
    token.write_text("s3cret")
    registry = tmp_path / "registry"
    app = create_app(None, registry=str(registry), token_file=str(token), fmt=_Format(), engine_factory=_Engine)
    items = {"items": [{"messages": [{"role": "user", "content": "q"}], "answer": "abc"}]}
    with TestClient(app) as client:
        assert len(list(registry.glob("*.json"))) == 1
        assert client.get("/health").json()["ok"]
        assert client.post("/score", json=items).status_code == 401
        response = client.post("/score", json=items, headers={"Authorization": "Bearer s3cret"})
        assert response.status_code == 200 and response.json()["rewards"] == [4.0]
        bad = client.post("/score", json={"items": [{"messages": [], "answer": 1}]},
                          headers={"Authorization": "Bearer s3cret"})
        assert bad.status_code == 400
    assert not list(registry.glob("*.json"))     # withdrawn at shutdown


def test_server_clamps_max_num_batched_tokens_to_max_len_plus_one(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from fastapi.testclient import TestClient
    import vllm.engine.arg_utils as arg_utils
    import vllm.v1.engine.async_llm as async_llm

    from oellm_rlvr.reward_model import create_app

    captured = {}

    class _FakeArgs:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(arg_utils, "AsyncEngineArgs", _FakeArgs)
    monkeypatch.setattr(async_llm.AsyncLLM, "from_engine_args", classmethod(lambda cls, args: _Engine()))

    class _LongFormat(_Format):
        max_len = 36864

    app = create_app("/fake/rm", max_batched_tokens=32768, fmt=_LongFormat())
    with TestClient(app):
        pass
    assert captured["max_model_len"] == 36865
    assert captured["max_num_batched_tokens"] == 36865
