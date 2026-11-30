"""Learned reward model (RLAIF) for single-turn RL: input format, HTTP server, client and answer extraction.

The reward model is a scalar RM trained by prelude-reward-modeling (github.com/OpenEuroLLM/prelude-reward-modeling,
``train-reward-model/``): a decoder backbone with a linear head on the last hidden state of the answer's
end-of-turn token, trained with a Bradley-Terry loss on judge preferences. Its rewards are unbounded logits that
are meaningful only relative to other answers to the same prompt, which group-centred advantages
(``--advantage_normalization_type centered``) use as they are.

Pieces:

- ``RewardModelFormat`` builds the RM's input exactly as in its training data: the conversation rendered with the
  RM's own chat template as a generation prompt with thinking disabled, the answer tokenized as plain text
  (special-token strings stay text), the end-of-turn token, and the training-time truncation (``make_seq``). It
  reads the input contract from ``reward_model.json`` in the served RM directory (written by prelude-reward-
  modeling's ``train-policy/prepare_rm.py``, which also renames the weights for vLLM).
- ``create_app`` serves the RM with vLLM's pooling runner (``scripts/reward_model_server.py``): ``POST /score``
  with ``{"items": [{"messages": [...], "answer": "..."}]}``, ``GET /health``. With ``token_file`` every
  ``/score`` request must carry ``Authorization: Bearer <token>``.
- ``RewardClient`` finds the servers through a registry directory, keeps the answers to one conversation on one
  server (its prefix cache then computes the shared prompt once), balances conversations by size and retries a
  failed request on another server.
- ``extract_answer`` turns a policy output into the answer the RM judges, with the rules that produced the RM's
  training answers: trailing end-of-sequence/turn tokens dropped, the reasoning split off at the policy's
  ``</think>``, the answer decoded without special tokens and stripped.

vLLM 0.26 details that matter on LUMI (prelude-reward-modeling jobs 23976101-23977164):
- the engine's maximum length is the RM's ``max_len`` + 1: vLLM caps the continuation of a chunked prefill at
  ``max_model_len - computed - 1``, so a pooling request exactly ``max_model_len`` long that is chunked never
  computes its last token and never finishes;
- tensor-parallel workers must be spawned (``VLLM_WORKER_MULTIPROC_METHOD=spawn``): after
  ``torch.cuda.is_available()`` a LUMI process can no longer fork GPU workers, but vLLM's own check misses it;
- the weights must use the text model's names (``model.*``): vLLM's pooling adapter clones every weight until a
  name matches, and with ``model.language_model.*`` it held the whole model in each loader's memory.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import glob
import hashlib
import json
import os
import re
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

RM_INFO = "reward_model.json"
REGISTRY_SUFFIX = ".json"
_MSG_RE = re.compile(r"(\ue000M\d+\ue001)")


def _messages_key(messages: Sequence[dict]) -> str:
    return hashlib.sha1(json.dumps(list(messages), ensure_ascii=False, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- input format


def plain_tokenizer(tokenizer: Any) -> Any:
    """A cloned Rust fast tokenizer with all added tokens removed, so neither ``special=True`` nor ``special=False``
    control tokens (e.g. ``<think>``, ``</think>``, ``<tool_call>``, ``<|im_end|>``, ``<|turn>``) can ever match
    inside user/assistant message contents or answers (prelude-reward-modeling ``prepare_data.plain_tokenizer``)."""
    plain = getattr(tokenizer, "_rm_plain_tokenizer", None)
    if plain is None:
        raw_tok = getattr(tokenizer, "_tokenizer", None)
        if raw_tok is not None and hasattr(raw_tok, "to_str"):
            from tokenizers import Tokenizer

            cfg = json.loads(raw_tok.to_str())
            cfg["added_tokens"] = []
            plain = Tokenizer.from_str(json.dumps(cfg))
            tokenizer._rm_plain_tokenizer = plain
    return plain


def template_trims(tokenizer: Any) -> bool:
    """Whether ``tokenizer``'s chat template strips leading/trailing whitespace from message contents."""
    trims = getattr(tokenizer, "_rm_template_trims", None)
    if trims is None:
        probe = tokenizer.apply_chat_template(
            [{"role": "user", "content": "  X  "}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        trims = "  X  " not in probe
        tokenizer._rm_template_trims = trims
    return trims


def encode_plain(tokenizer: Any, text: str) -> list[int]:
    """Encode plain text with all added/control tokens neutralized."""
    if not text:
        return []
    plain = plain_tokenizer(tokenizer)
    if plain is not None:
        return list(plain.encode(text, add_special_tokens=False).ids)
    return list(tokenizer(text, add_special_tokens=False, split_special_tokens=True)["input_ids"])


def encode_answer(tokenizer: Any, answer: str) -> list[int]:
    """Tokenize a final answer as stripped plain text with all added tokens neutralized."""
    return encode_plain(tokenizer, answer.strip())


def render_prompt_ids(
    tokenizer: Any,
    messages: Sequence[dict],
    frame_cache: dict[str, list[int]] | None = None,
) -> list[int]:
    """Render a conversation's generation prompt into token IDs so template delimiters stay live structural
    tokens while every message's content is encoded as plain text (no special or non-special control token
    injection, and no multi-turn ``</think>``/``<channel|>`` stripping by the Jinja template; matches
    prelude-reward-modeling ``prepare_data.render_prompt_ids``)."""
    trims = template_trims(tokenizer)
    if frame_cache is None:
        frame_cache = getattr(tokenizer, "_rm_frame_cache", None)
        if frame_cache is None:
            frame_cache = {}
            tokenizer._rm_frame_cache = frame_cache
    ph = [{"role": m["role"], "content": f"\ue000M{k}\ue001"} for k, m in enumerate(messages)]
    tmpl = tokenizer.apply_chat_template(ph, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids: list[int] = []
    for part in _MSG_RE.split(tmpl):
        if not part:
            continue
        if part.startswith("\ue000M") and part.endswith("\ue001"):
            content = messages[int(part[2:-1])]["content"]
            if trims:
                content = content.strip()
            if content:
                ids.extend(encode_plain(tokenizer, content))
        else:
            fids = frame_cache.get(part)
            if fids is None:
                fids = list(tokenizer(part, add_special_tokens=False)["input_ids"])
                frame_cache[part] = fids
            ids.extend(fids)
    return ids


def make_seq(prompt: Sequence[int], answer: Sequence[int], suffix: Sequence[int], max_len: int) -> list[int]:
    """The RM training run's truncation (prelude-reward-modeling ``train_rm.make_seq``): a sequence longer than
    ``max_len`` keeps the prompt's first up to 16 tokens and its last tokens, the prompt taking at most half of
    the budget unless the answer is short, and keeps both the head and tail of an over-long answer so cut-off
    endings or loops stay visible; the suffix always closes the sequence."""
    prompt, answer, suffix = list(prompt), list(answer), list(suffix)
    budget = max_len - len(suffix)
    if len(prompt) + len(answer) <= budget:
        return prompt + answer + suffix
    cap = max(budget // 2, budget - len(answer))
    if len(prompt) > cap:
        head = min(16, cap // 2)
        prompt = prompt[:head] + prompt[len(prompt) - (cap - head):]
    rem = budget - len(prompt)
    if len(answer) > rem:
        rh = rem // 2
        rt = rem - rh
        answer = answer[:rh] + answer[len(answer) - rt:] if rt else answer[:rh]
    return prompt + answer + suffix


class RewardModelFormat:
    """Token sequences in the RM's training format (prelude-reward-modeling ``prepare_data.render_prompt_ids`` /
    ``encode_answer`` and ``train_rm.make_seq``), from the served RM directory."""

    def __init__(self, rm_dir: str | Path, max_len: int | None = None, prompt_cache: int = 20000) -> None:
        from transformers import AutoTokenizer

        self.rm_dir = str(rm_dir)
        self.info = json.loads((Path(rm_dir) / RM_INFO).read_text())
        contract = self.info["input_format"]
        self.max_len = int(max_len or contract["max_len"])
        self.suffix = [int(x) for x in contract["suffix_ids"]]
        self.tokenizer = AutoTokenizer.from_pretrained(self.rm_dir)
        self._prompts: collections.OrderedDict[str, list[int]] = collections.OrderedDict()
        self._prompt_cache = prompt_cache

    def prompt_ids(self, messages: Sequence[dict]) -> list[int]:
        key = _messages_key(messages)
        ids = self._prompts.get(key)
        if ids is None:
            ids = render_prompt_ids(self.tokenizer, messages)
            self._prompts[key] = ids
            if len(self._prompts) > self._prompt_cache:
                self._prompts.popitem(last=False)
        else:
            self._prompts.move_to_end(key)
        return ids

    def sequence(self, item: dict) -> tuple[list[int], bool]:
        """-> (token ids, whether the sequence was cut to max_len)"""
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages or messages[-1].get("role") != "user":
            raise ValueError("messages must be a non-empty list ending with the user turn")
        answer = item.get("answer")
        if not isinstance(answer, str):
            raise ValueError("answer must be a string")
        prompt = self.prompt_ids(messages)
        tokens = encode_answer(self.tokenizer, answer)
        full = len(prompt) + len(tokens) + len(self.suffix)
        return make_seq(prompt, tokens, self.suffix, self.max_len), full > self.max_len


# --------------------------------------------------------------------------------------------------- server


def read_token(path: str | None) -> str | None:
    if not path:
        return None
    token = Path(path).read_text().strip()
    if not token:
        raise ValueError(f"empty token file {path}")
    return token


def create_app(
    rm_dir: str,
    tensor_parallel_size: int = 2,
    port: int = 8100,
    registry: str | None = None,
    token_file: str | None = None,
    gpu_memory_utilization: float = 0.9,
    max_num_seqs: int = 256,
    max_batched_tokens: int = 32768,
    enforce_eager: bool = False,
    prefix_caching: bool = True,
    item_timeout: float = 900.0,
    fmt: Any = None,
    engine_factory: Any = None,
):
    """The reward server as a FastAPI app; the vLLM engine starts in the app's lifespan. ``fmt`` and
    ``engine_factory`` replace the RM format and the vLLM engine in tests."""
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from fastapi import FastAPI, HTTPException, Request

    fmt = fmt or RewardModelFormat(rm_dir)
    token = read_token(token_file)
    stats: collections.Counter = collections.Counter()
    state: dict[str, Any] = {"ready": False, "engine": None, "registry_file": None, "t0": time.time()}
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)    # one tokenizer thread: the tokenizer is not shared across threads

    async def score_one(ids: list[int]) -> tuple[float, int]:
        from vllm import PoolingParams
        from vllm.inputs import TokensPrompt

        final = None
        async for out in state["engine"].encode(
            TokensPrompt(prompt_token_ids=ids), PoolingParams(task="classify", use_activation=False),
            request_id=uuid.uuid4().hex,
        ):
            final = out
        if final is None:
            raise RuntimeError("the engine returned no output")
        return float(final.outputs.data.reshape(-1)[0]), int(final.num_cached_tokens or 0)

    async def score(items: list[dict]) -> dict:
        seqs = await asyncio.get_running_loop().run_in_executor(pool, lambda: [fmt.sequence(it) for it in items])
        tasks = [asyncio.ensure_future(asyncio.wait_for(score_one(s), item_timeout)) for s, _ in seqs]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        if pending:                              # one item failed: cancel (and so abort in the engine) the rest
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for task in tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                if isinstance(task.exception(), asyncio.TimeoutError):
                    stats["timeouts"] += 1
                raise task.exception()
        results = [task.result() for task in tasks]
        stats["requests"] += 1
        stats["items"] += len(items)
        stats["tokens"] += sum(len(s) for s, _ in seqs)
        stats["cached"] += sum(c for _, c in results)
        stats["cut"] += sum(c for _, c in seqs)
        return {"rewards": [r for r, _ in results], "tokens": [len(s) for s, _ in seqs],
                "cut": [c for _, c in seqs], "cached": [c for _, c in results]}

    def announce() -> None:
        if not registry:
            return
        os.makedirs(registry, exist_ok=True)
        host = socket.gethostname()
        path = os.path.join(registry, f"{host}-{port}{REGISTRY_SUFFIX}")
        info = {"url": f"http://{host}:{port}", "host": host, "port": port, "pid": os.getpid(),
                "tp": tensor_parallel_size, "rm": fmt.info.get("run"), "max_len": fmt.max_len,
                "devices": os.environ.get("HIP_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES")),
                "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(info, f)
        os.replace(tmp, path)
        state["registry_file"] = path

    def withdraw() -> None:
        path = state.get("registry_file")
        if path:
            with contextlib.suppress(OSError):
                os.remove(path)
            state["registry_file"] = None

    async def report() -> None:
        last: collections.Counter = collections.Counter()
        while True:
            await asyncio.sleep(60)
            with contextlib.suppress(Exception):
                await state["engine"].do_log_stats()
            d = {k: stats[k] - last[k] for k in ("items", "tokens", "cached")}
            if d["items"]:
                print("{} rm: {:.1f} items/s, {:.0f} tokens/s, prefix cache {:.0%}; total {} items".format(
                    time.strftime("%H:%M:%S"), d["items"] / 60, d["tokens"] / 60,
                    d["cached"] / max(1, d["tokens"]), stats["items"]), flush=True)
            last = collections.Counter(stats)

    def vllm_engine():
        from vllm.config import PoolerConfig
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        args = AsyncEngineArgs(
            model=rm_dir, tokenizer=rm_dir, runner="pooling", convert="classify", dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size, max_model_len=fmt.max_len + 1, seed=0,
            enable_prefix_caching=prefix_caching, gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=max_num_seqs, max_num_batched_tokens=max(max_batched_tokens, fmt.max_len + 1),
            enforce_eager=enforce_eager,
            pooler_config=PoolerConfig(pooling_type="LAST", use_activation=False),
        )
        return AsyncLLM.from_engine_args(args)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        state["engine"] = (engine_factory or vllm_engine)()
        warm = await score([{"messages": [{"role": "user", "content": "Say hello."}], "answer": "Hello!"}])
        print("ready after {:.0f}s: warm-up reward {:.4f}".format(time.time() - state["t0"], warm["rewards"][0]),
              flush=True)
        state["ready"] = True
        announce()
        task = asyncio.ensure_future(report())
        try:
            yield
        finally:
            task.cancel()
            withdraw()
            state["engine"].shutdown()

    app = FastAPI(lifespan=lifespan)
    app.state.withdraw = withdraw

    @app.get("/health")
    async def health():
        if not state["ready"]:
            raise HTTPException(status_code=503, detail="starting")
        return {"ok": True, "rm": fmt.info.get("run"), "tp": tensor_parallel_size, "max_len": fmt.max_len,
                "uptime": time.time() - state["t0"], **stats}

    # This module has postponed annotations, so FastAPI would see the string "Request" (imported only in this
    # function) and take `request` for a query parameter (HTTP 422). Set the real class before registering.
    async def score_endpoint(request):
        if token is not None and request.headers.get("authorization") != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="missing or wrong token")
        if not state["ready"]:
            raise HTTPException(status_code=503, detail="starting")
        body = await request.json()
        items = body.get("items")
        if not isinstance(items, list) or not items:
            raise HTTPException(status_code=400, detail="items must be a non-empty list")
        try:
            return await score(items)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail=f"an item exceeded {item_timeout:.0f}s")

    score_endpoint.__annotations__ = {"request": Request}
    app.post("/score")(score_endpoint)
    return app


# --------------------------------------------------------------------------------------------------- client


class RewardRequestRejected(ValueError):
    """A reward server rejected a request (HTTP 4xx): malformed items or a wrong token; retrying cannot help."""


class RewardClient:
    """Scores (conversation, answer) items on the reward servers listed in a registry directory (or given URLs).

    - Load is balanced across calls: each conversation goes to the server with the fewest answers in flight (from
      every caller of this client), ties broken by a stable hash of the conversation, so a prompt that comes back
      lands on the same server's prefix cache. The answers to one conversation always go to one server.
    - The registry is re-read at most every ``registry_ttl`` seconds, and after a failure.
    - A server that fails a request (connection error, timeout, 5xx, malformed reply) is avoided for
      ``down_seconds``, and the request is retried on another server, ``retries`` times, with backoff. A 4xx
      raises ``RewardRequestRejected`` (a ``ValueError``) at once: the items or the token are wrong.
    - One aiohttp session is kept per event loop (``aclose`` closes them).
    ``score`` works from plain code (it runs on a private event-loop thread); ``ascore`` is the async form. Both
    return ``rewards``, ``tokens``, ``cut`` and ``cached`` (prefix-cache hits), in item order.
    """

    def __init__(self, urls: Sequence[str] | None = None, registry: str | None = None,
                 token_file: str | None = None, timeout: float = 1200.0, retries: int = 4,
                 max_items: int = 512, backoff: float = 5.0, registry_ttl: float = 30.0,
                 down_seconds: float = 60.0) -> None:
        if not urls and not registry:
            raise ValueError("give urls or a registry directory")
        self.static = list(urls or [])
        self.registry = registry
        self.token = read_token(token_file)
        self.timeout, self.retries, self.max_items, self.backoff = timeout, retries, max_items, backoff
        self.registry_ttl, self.down_seconds = registry_ttl, down_seconds
        self._urls: tuple[float, list[str]] = (0.0, [])
        self._inflight: collections.Counter = collections.Counter()
        self._down: dict[str, float] = {}
        self._sessions: dict[Any, Any] = {}
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def urls(self, refresh: bool = False) -> list[str]:
        if self.static:
            return list(self.static)
        t, cached = self._urls
        if not refresh and cached and time.monotonic() - t < self.registry_ttl:
            return list(cached)
        out = []
        for path in sorted(glob.glob(os.path.join(self.registry or "", "*" + REGISTRY_SUFFIX))):
            try:
                out.append(json.loads(Path(path).read_text())["url"])
            except (OSError, ValueError, KeyError):
                pass                                   # being written or removed
        self._urls = (time.monotonic(), out)
        return list(out)

    @staticmethod
    def health(url: str, timeout: float = 10.0) -> dict | None:
        import urllib.request

        try:
            with urllib.request.urlopen(url + "/health", timeout=timeout) as response:
                return json.loads(response.read())
        except Exception:
            return None

    def wait(self, n: int = 1, timeout: float = 3600.0, poll: float = 10.0) -> list[str]:
        t0 = time.time()
        while True:
            ready = [url for url in self.urls(refresh=True) if self.health(url)]
            if len(ready) >= n:
                return ready
            if time.time() - t0 > timeout:
                raise TimeoutError(f"{len(ready)} of {n} reward servers ready after {timeout:.0f}s")
            time.sleep(poll)

    def _session(self):
        import aiohttp

        loop = asyncio.get_running_loop()
        session = self._sessions.get(loop)
        if session is None or session.closed:
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
            session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout), headers=headers)
            self._sessions[loop] = session
        return session

    async def aclose(self) -> None:
        session = self._sessions.pop(asyncio.get_running_loop(), None)
        if session is not None:
            await session.close()

    def _pick(self, urls: list[str], key: str, avoid: str | None = None, load: Any = None) -> str:
        """the least loaded server not marked down (any server if all are); call with the lock held"""
        load = self._inflight if load is None else load
        now = time.monotonic()
        others = [u for u in urls if u != avoid] or urls
        candidates = [u for u in others if self._down.get(u, 0.0) <= now] or others
        tie = int(key[:8], 16)
        return min(candidates, key=lambda u: (load[u], (urls.index(u) - tie) % len(urls)))

    async def ascore(self, items: Sequence[dict]) -> dict:
        items = list(items)
        out: dict[str, list] = {k: [None] * len(items) for k in ("rewards", "tokens", "cut", "cached")}
        if not items:
            return out
        urls = self.urls() or self.urls(refresh=True)
        if not urls:
            raise RuntimeError("no reward servers in the registry")
        session = self._session()
        groups: dict[str, list[int]] = {}
        for index, item in enumerate(items):
            groups.setdefault(_messages_key(item["messages"]), []).append(index)
        size = {key: len(json.dumps(items[idx[0]]["messages"])) + sum(len(items[i]["answer"]) for i in idx)
                for key, idx in groups.items()}
        share: dict[str, list[int]] = {}
        first_key: dict[str, str] = {}
        held: dict[int, str] = {}                  # request -> the server whose in-flight count holds it
        requests: list[tuple[str, list[int]]] = []
        with self._lock:                           # choose and reserve in one step: concurrent calls see the load
            load = collections.Counter({url: self._inflight[url] for url in urls})
            for key in sorted(groups, key=lambda k: -size[k]):
                url = self._pick(urls, key, load=load)
                load[url] += len(groups[key])
                share.setdefault(url, []).extend(groups[key])
                first_key.setdefault(url, key)
            for url, idx in share.items():
                for j in range(0, len(idx), self.max_items):
                    held[len(requests)] = url
                    requests.append((first_key[url], idx[j:j + self.max_items]))
                    self._inflight[url] += len(requests[-1][1])
        try:

            async def run(r: int, key: str, idx: list[int]) -> None:
                error: Exception | None = None
                for attempt in range(self.retries + 1):
                    if attempt:                    # back off, then move the request to another server
                        await asyncio.sleep(min(60.0, self.backoff * 2 ** (attempt - 1)))
                        fresh = self.urls(refresh=True) or urls
                        with self._lock:
                            new = self._pick(fresh, key, avoid=held[r])
                            self._inflight[held[r]] -= len(idx)
                            self._inflight[new] += len(idx)
                            held[r] = new
                    url = held[r]
                    try:
                        async with session.post(url + "/score", json={"items": [items[i] for i in idx]}) as response:
                            if 400 <= response.status < 500:
                                raise RewardRequestRejected(f"{url} rejected the items ({response.status}): "
                                                            f"{(await response.text())[:500]}")
                            response.raise_for_status()
                            body = await response.json()
                        if not isinstance(body, dict) or not all(
                                isinstance(body.get(k), list) and len(body[k]) == len(idx) for k in ("rewards", "cut")):
                            raise RuntimeError(f"{url} returned a malformed reply")
                        for k in out:
                            for i, value in zip(idx, body.get(k) or [0] * len(idx)):
                                out[k][i] = value
                        return
                    except RewardRequestRejected:
                        raise
                    except Exception as exc:      # connection error, timeout, 5xx, bad reply: another server
                        error = exc
                        with self._lock:
                            self._down[url] = time.monotonic() + self.down_seconds
                raise RuntimeError(f"reward scoring failed after {self.retries + 1} attempts: {error!r}")

            tasks = [asyncio.ensure_future(run(r, key, idx)) for r, (key, idx) in enumerate(requests)]
            try:
                await asyncio.gather(*tasks)
            finally:                               # one request failed or the call was cancelled: stop the others
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            with self._lock:
                for r, (key, idx) in enumerate(requests):
                    self._inflight[held[r]] -= len(idx)
        return out

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, daemon=True, name="rm-client").start()
        return self._loop

    def score(self, items: Sequence[dict]) -> dict:
        future = asyncio.run_coroutine_threadsafe(self.ascore(items), self._ensure_loop())
        return future.result()


# ------------------------------------------------------------------------------------------- policy answers


def extract_answer(token_ids: Sequence[int], finished: bool, tokenizer: Any, stop_ids: set[int],
                   think_end: str | None, require_nonempty_think: bool = False) -> tuple[str | None, str]:
    """The answer the RM judges, -> (answer or None, status). The answer is made as the RM's training answers
    were (prelude-reward-modeling ``collect-responses/smoke_test.py split_output``): trailing end-of-sequence and
    turn tokens dropped, in thinking mode everything up to the first ``think_end`` token sequence split off, the
    rest decoded without special tokens and stripped.

    status is ``ok`` or why there is no answer to score: ``truncated`` (the output did not finish, it was cut
    by the token budget), ``unclosed_think`` (thinking mode without ``think_end``), ``empty_think`` (when
    ``require_nonempty_think`` is set and the reasoning before ``think_end`` is blank) or ``think_tag`` (a think
    tag where the answer should be: anywhere in a default-mode output, or after the closed trace in thinking mode;
    oellm-rlvr's mode contract, and the RM's preference labels strongly disprefer such answers). An empty answer
    is ``ok``: the RM's training data has empty answers."""
    if not finished:
        return None, "truncated"
    ids = list(token_ids)
    special = set(getattr(tokenizer, "all_special_ids", []) or []) | set(stop_ids)
    while ids and ids[-1] in special:
        ids.pop()
    if think_end is not None:
        end = tokenizer.encode(think_end, add_special_tokens=False)
        k = next((i for i in range(len(ids) - len(end) + 1) if ids[i:i + len(end)] == end), -1) if end else -1
        if k < 0:
            return None, "unclosed_think"
        if require_nonempty_think:
            trace = tokenizer.decode(ids[:k], skip_special_tokens=False).replace("<think>", "").strip()
            if not trace:
                return None, "empty_think"
        ids = ids[k + len(end):]
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if "<think>" in raw or "</think>" in raw:
        return None, "think_tag"
    return tokenizer.decode(ids, skip_special_tokens=True).strip(), "ok"


def policy_stop_ids(tokenizer: Any, model_path: str | None = None, turn_starts: Sequence[str] = (
        "<|im_start|>", "<start_of_turn>", "<|turn>")) -> set[int]:
    """Token ids that end a policy answer, as in response sampling (prelude-reward-modeling ``stop_ids``): the
    generation config's and tokenizer's end-of-sequence ids plus turn-start tokens, keeping only special or markup
    tokens. (prelude-excellent-sft-v0.2's generation config lists 151645, an ordinary word piece in its tokenizer.)"""
    import re

    ids: set[int] = set()
    if model_path:
        path = Path(model_path) / "generation_config.json"
        if path.exists():
            eos = json.loads(path.read_text()).get("eos_token_id")
            ids.update(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids.add(tokenizer.eos_token_id)
    for name in turn_starts:
        with contextlib.suppress(Exception):
            i = tokenizer.convert_tokens_to_ids(name)
            if isinstance(i, int) and i >= 0 and i != getattr(tokenizer, "unk_token_id", None):
                ids.add(i)
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    decoder = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    special |= {i for i, t in decoder.items() if getattr(t, "special", False)}
    special |= {i for i in ids if re.fullmatch(r"<[^<>\s]+>", tokenizer.convert_ids_to_tokens(i) or "")}
    return ids & special
