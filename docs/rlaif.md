# RLAIF: a learned reward model as a reward source

RLVR rewards a rollout with a deterministic check. Most of what an assistant does (explaining, advising,
writing, refusing harmful requests, answering in the user's language) has no such check. This path adds a
**learned reward model** (RM) as a reward for those prompts, alongside the existing verifiers, on LUMI.

The Stage-5 plan deliberately left learned rewards out of its first version because of reward hacking
([Stage 5 RL plan](oellm9b-stage5-rl-plan.md), §5). This path is therefore opt-in, per row: only rows whose
`dataset` is `reward_model` use it. A run can be RLAIF-only or mix RM rows with verifiable rows.

## The reward model

The RM comes from [prelude-reward-modeling](https://github.com/OpenEuroLLM/prelude-reward-modeling)
(`train-reward-model/`). It is Gemma 4 31B with a linear head on the last hidden state of the answer's
end-of-turn token, trained with a Bradley–Terry loss on a panel of LLM judges' preferences over 127k
pairs of answers to prompts in 38 European languages.

| Property | Value |
|---|---|
| Agreement with Opus on the 935 consistent pilot pairs | 91.7 |
| RewardBench 2 / RM-Bench / M-RewardBench | 81.2 / 86.3 / 90.5 |
| Validation rewards | mean ≈ 0, std 1.68, range −3.8 to 3.2 |
| Length preference | none measurable: it prefers the longer answer as often as the labels do |

Its scores are logits that compare answers to the *same* prompt; their absolute level differs between prompts
and languages. Group-centred advantages (the launcher's `--advantage_normalization_type centered`) use them as
they are. Do not compare raw RM rewards across prompts or languages.

The RM sees the conversation and the final answer, never the reasoning. Its input is built exactly as in its
training data (`oellm_rlvr.reward_model.RewardModelFormat`):
- the conversation is rendered with the RM's own chat template as a generation prompt, thinking disabled;
- the answer is tokenized as plain text, so special-token strings stay text;
- the end-of-turn token follows;
- sequences are truncated as in training, at 16,384 tokens: the prompt keeps its first 16 and last tokens, the
  answer its start.

For all 2,016 validation sequences this reproduces the RM's training tokens exactly, including the 25 that are cut.

## Serving

`scripts/reward_model_server.py` serves the RM with vLLM's pooling runner. vLLM converts the text model to a
one-label classifier with the trained head and returns the raw last-token score. The server needs vLLM 0.26 or
newer: on LUMI that is the LAIFS `lumi-multitorch` image of 2026-10-28, which may differ from the training
container. The served directory comes from prelude-reward-modeling's `train-policy/prepare_rm.py`. It holds a
text config with one label, the weights renamed to vLLM's text-model keys, the tokenizer, and
`reward_model.json` with the input contract.

API:
- `POST /score` with `{"items": [{"messages": [...], "answer": "..."}]}` returns `rewards`, `tokens`, `cut` and
  `cached`. With `--token-file`, a request needs `Authorization: Bearer <token>`.
- `GET /health`.

The answers to one prompt share the prompt's computation through vLLM's prefix cache. `RewardClient`:
- keeps the answers to one prompt on one server;
- sends each prompt to the server with the fewest answers in flight, across all callers in the process, breaking
  ties by a stable hash of the conversation, so a returning prompt finds its prefix cache;
- avoids a server that failed for a minute, and retries the request on another server;
- raises `RewardRequestRejected` at once on a 4xx (malformed items or a wrong token).

### LUMI specifics

All of these were found on LUMI with vLLM 0.26, and all are handled in the code:

- **Hang at the maximum length.** vLLM caps the continuation of a chunked prefill at
  `max_model_len - computed - 1`. A pooling request exactly `max_model_len` long that gets chunked therefore
  never computes its last token: it never finishes, and the GPUs sit idle. The engine's limit is the RM's
  `max_len` + 1.
- **Fork is unsafe.** After `torch.cuda.is_available()`, a process on a LUMI GPU node can no longer fork GPU
  workers. torch still reports the GPU as uninitialised, so vLLM's own switch to spawn does not happen. The
  server sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`.
- **Weight names.** vLLM's pooling adapter clones every weight until one name matches a parameter. With the
  multimodal checkpoint's `model.language_model.*` names, each loader process copied the whole 62 GB model into
  host memory first, and loading took more than 12 minutes. The served directory uses `model.*`.
- **Loading from Lustre.** Compute nodes keep only about 8 GB of file cache, so reading ahead does not help.
  `scripts/reward_model_node.sh` copies the RM to the node's RAM disk (`/tmp`), which takes about 16 s for
  62 GB, and the weights then load in under 30 s.
- **Watching the servers.** The node script runs on the host, where bash is 4.4 (SLES). Its `wait -n` returned
  at once with status 0 after the background copies, while all four servers were still loading, and the node
  stopped them (job `24015133`). The copies now run in a subshell, every copy's status is checked, and the
  servers are watched by process id.

### Fidelity and throughput

`scripts/lumi_reward_model_check.sbatch` scores a check table on one node and compares with reference rewards.
With the 1,008 validation pairs (2,016 answers, 2.57M tokens) and the rewards the RM's training run computed, job
`24008187` on dev-g gave the following. Training used an fp32 residual stream; vLLM runs bf16 throughout.

| | Value |
|---|---|
| Correlation with the training run's rewards / pair differences | 0.99998 / 0.99998 |
| Mean / largest absolute reward difference (reward std 1.68) | 0.008 / 0.09 |
| Pairs whose winner changes | 2 of 1,008, none with a reference margin above 0.1 |
| Throughput, four TP=2 servers on one node | 12,800 tokens/s |

The same check in prelude-reward-modeling also scored accuracy against the vote majority (92.5 served, 92.6
in training) and agreement with Opus (91.66 both). Scoring the same answers twice moves a reward by about 0.007
on average, from batching. Two TP=4 servers per node give 11,000 tokens/s, so four TP=2 servers are the default.
A server is ready about 4 minutes after start: under 30 s for the weights, the rest compilation.

## The `reward_model` verifier

TMAX computes rewards inside each vLLM engine actor: one call per prompt, holding that prompt's n samples, on the
engine's own event loop. `OELLM_PATCH_REWARD_MODEL_VERIFIER=1` (`compat.patch_reward_model_verifier`) does two
things:
- it wraps `RewardConfig.build`, so each call first scores the prompt's samples with one request
  (`compat.score_reward_model_samples`);
- it registers a pass-through `reward_model` verifier that returns the reward written for the sample.

TMAX's own weighting, metrics and saved rollouts are unchanged. Rows opt in with `dataset: reward_model`. Their
label is a JSON string, `{"messages": [...], "mode": "default" | "thinking"}`: the conversation exactly as the
policy sees it, and the answer mode the template renders.

For each sample:

| Output | Reward | Status |
|---|---|---|
| finished (`finish_reason == "stop"`), answer extracted | the RM's score of (conversation, answer) x `weight` | `ok` |
| cut by the token budget | `truncated_reward` x weight (default −4) | `truncated` |
| thinking mode without `</think>` | `no_answer_reward` x weight (default −4) | `unclosed_think` |
| a think tag where the answer should be (any in default mode, after the trace in thinking mode) | `no_answer_reward` x weight | `think_tag` |

The answer is extracted as the RM's training answers were (`reward_model.extract_answer`):
- trailing end-of-sequence and turn tokens are dropped;
- thinking mode splits at the first `</think>`;
- the rest is decoded without special tokens and stripped.

Empty answers are scored, because the RM's training data has them. Identical answers are scored once. −4 is below
every finished answer of the baseline policy (lowest −3.46 on 2,016 answers).

Every sample's diagnostics go into `rollout_state["info"]`. TMAX averages the numbers into `env/reward_model/*`:
- `rm_raw`: the mean RM score of the scored answers, which is the RLAIF reward curve;
- `rm_scored`, `rm_truncated`, `rm_no_answer`, `rm_cut`: fractions of the samples;
- `rm_cached_fraction`, `rm_latency_s`, `rm_attempts`;
- `rm_infra_error`, `rm_data_error` and `rm_errors_total` (cumulative per engine).

They are also saved with each rollout. `oellm-rlvr inspect-rollouts` counts the reward-model samples, the
scored ones, the errors and the mean raw score.

At run time the hook also checks that the policy's prompt, which TMAX flattens as `role: content` lines, equals the
label's conversation. That enforces "no added system prompt" on every group. The config rejects
`task.system_prompt_file` and `--system_prompt_override_file` beforehand.

## Failure handling

An exception in a TMAX reward function kills the engine's completion worker. The run then crashes at the next step
or, with one engine, hangs until the walltime. The hook therefore never raises:

| Event | Rewards | Run |
|---|---|---|
| no servers yet, connection error, timeout, 5xx | the group is retried with backoff, for up to `deadline_seconds` (1,800) | continues; other prompts keep generating |
| still failing after the deadline | every sample of the group gets `not_scored_reward` (0): no advantage, no update from it | stops after `breaker_failures` (10) unscored groups among an engine's last `breaker_window` (50) |
| bad label, prompt ≠ label, 4xx | the same constant for the group | stops at once: systematic |
| a reward server exits | (requests move to the other servers) | the node's servers stop, and the run stops |
| the hook is missing in an actor | 0 | stops at once |

A run stops through a watchdog in the rendered job. The hook writes `OELLM_RM_FATAL_FILE`; the job script polls it
and the reward-model step. If the file appears or the step ends, it stops the driver and exits with code 6, and the
normal cleanup follows. Unscored groups have zero variance, so active sampling filters them out before the step
metrics. `rm_errors_total` on later samples and the saved filtered rollouts (`--save_filtered_rollouts`) still
record them.

## Data and the policy's template

Pools come from prelude-reward-modeling's prepared prompt sets (`train-policy/prepare_prompts.py`).
`scripts/build_rlaif_pool.py` writes rows with:
- `messages`, the conversation as it is;
- `ground_truth`, the label;
- `dataset: reward_model`;
- `id`, `language`, `category` and `prompt_tokens`.

It leaves out prompts longer than `max_prompt_tokens`, which TMAX would drop silently, and fails if a language loses
all its prompts. It also validates the turns and writes a manifest. With `--tools-column` it adds `tools: []`: in a
dataset mixed with tool rows, a row without that column is offered every tool.

TMAX renders prompts with the checkpoint's template and no template arguments. Response sampling for the RM ran
`prelude-threeway-dpo` in direct mode with `enable_thinking=False`, which puts an empty reasoning block into the
generation prompt; TMAX's default rendering leaves it out. So `scripts/stage_rl_policy.py`:
- stages a hard-linked copy whose template defaults to `enable_thinking=false`;
- renders every conversation both ways: TMAX's call on the staged copy, and response sampling's call on the
  original.

Results on LUMI (transformers 5.10.1, 2026-11-25):

| Pool | Prompts | Identical to response sampling | Unstaged template differs |
|---|---|---|---|
| train | 126,859 (38 languages) | all, and every token count equals the set's `prompt_tokens` | 200 of the first 200 |
| eval | 1,007 (one 25,965-token prompt left out) | all | 200 of 200 |
| eval_small | 76 (two per language) | all | 76 of 76 |

The staged tokenizer is what TMAX saves with its checkpoints. Restore the original template before a release.

## Running on LUMI

1. Build the runtime: `scripts/build_lumi_runtime.sh` ([LUMI runbook](lumi.md), section 2).
2. Stage the policy and build the pools (above); link the served RM into `${OELLM_SCRATCH}/oellm-rl/models`.
3. Build TMAX's dataset cache on a login node with `scripts/cache_tmax_dataset.py` ([LUMI runbook](lumi.md),
   section 2). Otherwise the first job spends 27 minutes tokenizing the pool, with every GPU idle.
4. Render and submit `configs/lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml` (8 nodes on `standard-g`: 32 learners
   on nodes 0–3, 24 vLLM rollout engines on nodes 4–6, and 4 TP=2 reward servers on node 7):
   ```bash
   source lumi.env
   oellm-rlvr render-slurm --config configs/lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml --output rendered/rlaif-e8-8node.sbatch
   sbatch rendered/rlaif-e8-8node.sbatch
   ```
   Check that:
   - `rm_infra_error` and `rm_data_error` are 0;
   - `rm_scored` is about 1 minus the truncation share;
   - `vllm_vs_local_logprob_diff_mean` stays small after weight syncs.

The settings follow from the RM's properties:

| Setting | Value | Why |
|---|---|---|
| advantages | group-centred (the launcher's default) | RM scores are relative to the prompt. Standard deviation normalisation would blow up near-ties: 22.5% of the baseline's answer pairs differ by less than 0.25. `maxrl` is rejected |
| `--non_stop_penalty` | off (rejected with `reward_model`) | it replaces the score of every truncated sample after the verifiers. That overrides `truncated_reward` and gives truncated samples of unscored groups an advantage |
| `--add_concave_length_penalty` | off | the RM has no measurable length preference; a length penalty is a separate decision |
| `--stop_strings "<|im_start|>" "<start_of_turn>"` | on | response sampling also stopped at turn starts |
| temperature, top-p | 1.0, 1.0 | as in response sampling |
| `max_prompt_tokens`, `response_tokens`, `pack_length` | 16,384, 8,192, 24,576 | the longest train prompt has 16,367 tokens; 1.6% of baseline answers exceed 8,192 tokens |
| `beta` | 0.01 | KL to the starting policy, against reward-model over-optimisation |
| `--mask_non_submitting_completions` | rejected | RM rows never submit through a tool, so all of them would be masked |

The reward node is mostly idle: about 90k RM tokens per update, or 7 s at 12,800 tokens/s. Two TP=2 servers on
part of a rollout node would also do, but that needs a change in how the Ray cluster's GPUs are partitioned.

### Asynchrony and answer length

TMAX generates up to `async_steps` updates ahead of the learner, with in-flight weight updates. It tags each
prompt's results with the policy version under which their requests were submitted. It drops them, and replaces the
prompt, when that version is more than `async_steps` updates behind the training step. A group finishes with its
longest answer, so the groups it drops are the ones with long answers. The drop is therefore a length filter.

With `async_steps` 2, the first 20-update throughput run (job `24017952`) dropped 67 of 387 finished groups:
- none in updates 1–4, then 1–9 of every 16;
- no trained answer above 2,246 tokens (p99 1,765, mean 361 over 2,560 answers), and none truncated;
- meanwhile the evaluation answers, which are never dropped, had a mean of 726 tokens, and 2 of 76 ran into the
  8,192-token limit.

The truncation reward never applied, and training would have pushed toward short answers through the data rather
than the reward.

`rollout.max_result_age_steps` (`OELLM_MAX_RESULT_AGE_STEPS`, `compat.patch_result_age_limit`) replaces
`async_steps` as that limit, and the RLAIF configs set it to 32. An 8,192-token answer takes about 11 updates at
the measured rates, so 32 keeps every slow group and still bounds staleness. Older results are statistically
sound:
- with in-flight updates, most of a long answer's tokens come from recent weights;
- the loss uses vLLM's per-token log-probabilities of the policy that generated each token, and DAPO clips the
  ratio.

The limit applies only to training batches; evaluation passes none. Configs that leave it unset keep TMAX's rule.

### Learner memory with long answers

Once long answers reached training, a learner ran out of memory at update 11 (job `24018627`). The failed
allocation was 23.84 GiB: the fp32 logits of a full 24,576-token pack over the 263,168-token vocabulary. The loss
itself is tiled and never builds them. TMAX's no-grad passes do, through `forward_for_logprobs`:
- the reference model's log-probabilities (the KL term);
- the saved trainer log-probabilities (`--save_trainer_logprobs`);
- the vLLM-vs-learner check in the tiled-loss path.

`OELLM_PATCH_CHUNKED_LOGPROBS=1` (`compat.patch_chunked_logprobs`, set in the RLAIF configs) computes these passes
in 8 pieces of the sequence (`OELLM_LOGPROB_SHARDS`), about 3 GiB of logits each for the largest pack. It runs the
backbone once, as the tiled loss does, and applies the same fp32-patched `lm_head` to each piece. On a small
Qwen3 model, the result equals TMAX's full pass to within 1e-4 with the fp32 head (`tests/test_chunked_logprobs.py`).
Passes with gradients, entropy or context parallelism keep the original function.

The number of pieces is fixed, never derived from the length. Under ZeRO-3, every `lm_head` call gathers the
weight collectively across the learners, and their packs differ in length. A first version with a fixed chunk
size gave the learners different numbers of calls and deadlocked the first update (job `24019187`).
`torch.tensor_split` always returns the same number of pieces, empty ones included, as TMAX's tiled loss does
with its 8 shards; a test checks the call count for short and long sequences.

**The worst case.** A pack can hold up to 24,576 tokens: a 16k-token prompt with an 8k-token answer.
A dev-g stress run on the 488 train prompts longer than 8,192 tokens (`stress_longest.parquet`) pushed packs close to
the limit:
- Without optimizer offload (job `24020831`), nothing failed, but the learners worked at the edge of GPU memory,
  with 22 and 49 PyTorch allocator cache flushes in the first two updates (1–6 per update in the throughput run).
- With the optimizer on the CPU (`--deepspeed_offload_optimizer True`, job `24021636`), four updates had 1–5
  flushes each, with answers up to 7,361 tokens next to prompts of up to 16,367. They ran at the same speed as
  without offload: 420–470 s per update.

The RLAIF configs therefore keep the optimizer on the CPU. These updates are slow because TMAX packs prompt and
answer per sample, so the learner processes each prompt once for each of its 8 samples. A 12k-token prompt costs
about 100k learner tokens, which the `tokens` metric counts once. In the training pool, prompts are short (median
112 tokens, 0.4% above 8,192), so such updates are rare.

### Throughput

The production layout (3 nodes, 8 learners, 8 compiled vLLM engines, one reward node) on dev-g, 20 updates of 16
prompts x 8 samples from the full pool. The last column is the production configuration:

| | `24017952`: TMAX's stale limit, no offload | `24020040`: both fixes, no offload | `24023080`: both fixes, optimizer on the CPU |
|---|---|---|---|
| groups dropped as stale | 67 of 387 | 0 | 0 |
| largest policy lag (updates) | 3 | 13 | 19 |
| trained answers: mean / p99 / max tokens | 361 / 1,765 / 2,246 | 593 / 7,149 / 8,192 | 640 / 8,192 / 8,192 |
| answers above 2,048 tokens; truncated | 5; 0 | 98; 20 | 116; 29 (1.1%) |
| seconds per update, updates 2–20 / 12–20 | 35 / — | 34 / 41 | 40 / 45 |
| learner waiting for samples | 17–28 s per update from update 8 | none after update 3 | none after update 2 |
| allocator cache flushes per update | 1–6 | 1–6 | 1–2 |

All truncated answers got the truncation reward of −4. Updates 12–20 are the steady state: by then the 8,192-token
answers started early have arrived, and 1–4% of the answers in each update are truncated, as in the evaluations.
The learner is the bottleneck at about 45 s per update:
- about 4 s of weight sync, over Libfabric across the two Ray nodes;
- the tiled-loss forward and backward, and the CPU optimizer step, which adds about 11%;
- three no-grad passes: the reference model (`beta` > 0), the saved trainer log-probabilities
  (`--save_trainer_logprobs`) and the vLLM-vs-learner check.

Generation stays ahead. A batch's slowest answer takes up to about 340 s, but the rest of the pipeline keeps the
learner busy. vLLM and learner log-probabilities stayed 0.01–0.02 apart (mean) through all three runs.

At that rate, the production run's 400 updates take about 5 hours. Add about 12 minutes of startup and the
checkpoint and state saves, and it fits well within the 24-hour walltime on 3 standard-g nodes. The three no-grad
passes are the largest remaining cost. Dropping the trainer log-probability traces or the vLLM check (both
diagnostics), or setting `beta` to 0, would each remove one pass.

Transient failures seen on dev-g, each fixed by resubmitting:
- a node that could not resolve the user (`--exclude=nid007967`);
- a GPU hang during start-up (nid005019);
- a TCP port collision between two engines starting on the same node.

## Open decisions

1. **Truncation reward.** −4 is a strong push against running into the budget. Under TMAX's token-level loss,
   the loss weight of an answer is about |advantage| x length. In the production-settings throughput run (job
   `24023080`), 9 updates had truncated answers, 2.5% of their answers on average, with a mean advantage of
   −2.42. Those answers carried 50% of their update's |advantage| x tokens (20–68% per update). The alternatives
   are a smaller constant, or a reward relative to the group (its lowest answer minus 1).
2. **Think tags.** A think tag in the answer gets the no-answer reward, as all of oellm-rlvr's default-mode
   verifiers do, and the preference labels strongly dispreferred such answers. The SkyRL prototype in
   prelude-reward-modeling scored them with the RM instead.
3. **Checkpoints whose mode switch is text.** `prelude-excellent-sft-v0.2` and the midtrain checkpoint select direct
   mode with `/no_think` in the system turn. That is an added instruction, so they are not set up here.
4. **Mixed runs** (RM rows next to verifiable rows): an RM `weight` of about 0.6–0.7 would make RM advantages as
   large as those of binary rewards at p = 0.5; calibrate it on a canary. A mixed run also has to do without
   `non_stop_penalty`.
5. **KL.** `beta` 0.01 (the SkyRL design) or oellm-rlvr's usual 0.

## What has been verified

- **RM fidelity and throughput:** the served RM against its training run, at 0.99998 correlation and
  12,800 tokens/s (job `24008187`, above).
- **The verifier inside TMAX's own reward path** (`tests/test_reward_model_tmax.py`), at commit 3f80d37: the
  registration rule, `RewardConfig.build`, `apply_verifiable_reward`, the `non_stop_penalty` interplay, the
  prompt check and the env metrics. Since the runtime exists, these tests run against TMAX with all its real
  dependencies, nothing stubbed.
- **Unit tests** for the client, the server, the hook, the failure semantics, the guards, the stale-result limit
  and the chunked log-probabilities. Rendered jobs pass `bash -n`.
- **Template parity** on all pools (above).
- **Canary** (job `24015478`, dev-g, 2 nodes, eager vLLM, CPU optimizer offload). It completed 4 updates, an
  evaluation of the 76 `eval_small` prompts, and the checkpoints at updates 1 and 4 and the final one:
  - reward model: every group scored, no infra or data errors, `rm_raw` 0.72–0.84 per update, about 1.3 s per
    request, a 29–44% prefix-cache share on the reward servers;
  - weight sync: 1.9 s, with vLLM and learner log-probabilities 0.01–0.02 apart (mean) after every sync;
  - answers stop on the same tokens as in response sampling (the EOS list from `generation_config.json`, plus
    turn starts as stop strings with special tokens kept), and the generation prompt ends with the empty
    reasoning block of direct mode;
  - updates took 43–78 s, learner-bound: 42–45 s each with the optimizer on the CPU.
- **Production layout** (job `24017952`, dev-g, 3 nodes, compiled vLLM, no offload):
  - all eight engines captured HIP graphs;
  - the cross-node weight transfer ran over Libfabric (Slingshot), at 3.9 s per sync;
  - learner compute was 15–24 s per update;
  - 20 updates averaged 35 s, but with the stale-result drops above. Its later runs are in the throughput
    section.
