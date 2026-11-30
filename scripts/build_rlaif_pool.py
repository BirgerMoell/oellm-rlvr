#!/usr/bin/env python3
"""Build a TMAX dataset of reward-model (RLAIF) rows from a prepared prompt set, and validate it.

  python scripts/build_rlaif_pool.py \\
      --prompts $PRM/data/policy/prompts/prelude-threeway-dpo-direct/train.parquet \\
      --out $OELLM_SCRATCH/oellm-rl/data/rlaif/prelude-threeway-dpo-direct/train.parquet --max-prompt-tokens 16384

Input: prelude-reward-modeling's prepared prompt sets (``train-policy/prepare_prompts.py``): a ``prompt`` column
(the conversation, ending with the user turn) and ``id``, ``language``, ``category`` and ``prompt_tokens`` (the
policy's prompt length in its sampling-time rendering). Output rows (docs/rlaif.md):

- ``messages``: the conversation exactly as in the input, role and content only (with ``--rl-mode``, an
  ``rl_mode`` field on the last user turn for the RL mixed templates; templates never render it);
- ``ground_truth``: the JSON string ``{"messages": [...], "mode": ...}`` that the ``reward_model`` verifier
  scores against; at run time the verifier checks that the policy's prompt is this conversation;
- ``dataset``: ``reward_model``;
- ``id``, ``language``, ``category``, ``prompt_tokens``; with ``--tools-column`` an empty ``tools`` list (a
  dataset mixed with tool rows must give RM rows ``tools: []``, or TMAX offers them every tool).

Prompts longer than ``--max-prompt-tokens`` are left out (TMAX would drop them silently); every input language
must keep prompts. The script fails on a conversation that does not end with a user turn, a non-text turn, a
think tag in an earlier assistant turn, a duplicate id or a label that does not reproduce the conversation, and
writes ``<out>.manifest.json`` (counts per language, sha256 of input and output).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROLES = {"system", "user", "assistant"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def problem(messages) -> str | None:
    if not isinstance(messages, list) or not messages:
        return "empty conversation"
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            return f"bad turn {str(m)[:80]}"
    if messages[-1]["role"] != "user":
        return "does not end with a user turn"
    if any(m["role"] == "assistant" and ("<think>" in m["content"] or "</think>" in m["content"]) for m in messages):
        return "think tag in an earlier assistant turn"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-prompt-tokens", type=int, required=True, help="the run's model.max_prompt_tokens")
    ap.add_argument("--mode", choices=["default", "thinking", "mixed"], default="default",
                    help="the answer mode the template renders for these rows ('mixed' picks default/thinking per prompt)")
    ap.add_argument("--thinking-prob", type=float, default=0.5,
                    help="probability of 'thinking' mode per prompt when --mode mixed (default: 0.5)")
    ap.add_argument("--seed", type=int, default=20261129, help="RNG seed for --mode mixed")
    ap.add_argument("--stratify-by-language", action="store_true",
                    help="with --mode mixed, balance default/thinking within each language (useful for small eval sets)")
    ap.add_argument("--rl-mode", action="store_true", help="put rl_mode=<mode> on the last user turn (auto-on for mixed)")
    ap.add_argument("--tools-column", action="store_true", help="add tools: [] (datasets mixed with tool rows)")
    args = ap.parse_args()
    if args.mode == "mixed":
        if not (0.0 <= args.thinking_prob <= 1.0):
            raise SystemExit(f"--thinking-prob must be in [0, 1], got {args.thinking_prob}")
        args.rl_mode = True

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(args.prompts)
    missing = {"prompt", "id", "language", "prompt_tokens"} - set(table.column_names)
    if missing:
        raise SystemExit(f"{args.prompts} lacks the columns {sorted(missing)}")
    rows = table.to_pylist()
    seen: set[str] = set()
    errors: list[str] = []
    kept, dropped, by_mode = collections.Counter(), collections.Counter(), collections.Counter()
    valid_rows = []
    for row in rows:
        messages = json.loads(row["prompt"]) if isinstance(row["prompt"], str) else row["prompt"]
        why = problem(messages)
        if why is None and row["id"] in seen:
            why = "duplicate id"
        if why is not None:
            errors.append(f"{row['id']}: {why}")
            continue
        seen.add(row["id"])
        if int(row["prompt_tokens"]) > args.max_prompt_tokens:
            dropped[row["language"]] += 1
            continue
        valid_rows.append((row, [{"role": m["role"], "content": m["content"]} for m in messages]))
    if errors:
        print(f"{len(errors)} invalid rows, first: {errors[:5]}", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    row_modes: list[str]
    if args.mode != "mixed":
        row_modes = [args.mode] * len(valid_rows)
    elif args.stratify_by_language:
        row_modes = ["default"] * len(valid_rows)
        by_lang: dict[str, list[int]] = collections.defaultdict(list)
        for idx, (row, _) in enumerate(valid_rows):
            by_lang[row["language"]].append(idx)
        for lang in sorted(by_lang):
            idxs = list(by_lang[lang])
            rng.shuffle(idxs)
            n_think = round(len(idxs) * args.thinking_prob)
            for j, idx in enumerate(idxs):
                row_modes[idx] = "thinking" if j < n_think else "default"
    else:
        row_modes = ["thinking" if rng.random() < args.thinking_prob else "default" for _ in valid_rows]

    out = []
    for (row, conversation), mode in zip(valid_rows, row_modes):
        label = json.dumps({"messages": conversation, "mode": mode}, ensure_ascii=False)
        if json.loads(label)["messages"] != conversation:
            errors.append(f"{row['id']}: the label does not reproduce the conversation")
            continue
        turns = [dict(m) for m in conversation]
        if args.rl_mode:
            for m in turns:
                m["rl_mode"] = None
            turns[-1]["rl_mode"] = mode
        record = {"id": row["id"], "messages": turns, "ground_truth": label, "dataset": "reward_model",
                  "language": row["language"], "category": row.get("category"),
                  "prompt_tokens": int(row["prompt_tokens"])}
        if args.tools_column:
            record["tools"] = []
        out.append(record)
        kept[row["language"]] += 1
        by_mode[mode] += 1
    if errors:
        print(f"{len(errors)} invalid rows, first: {errors[:5]}", file=sys.stderr)
        return 1
    lost = sorted(set(dropped) - set(kept))
    if lost:
        print(f"languages left without prompts: {lost}", file=sys.stderr)
        return 1

    turn = {"role": pa.string(), "content": pa.string()}
    if args.rl_mode:
        turn["rl_mode"] = pa.string()
    fields = [("id", pa.string()), ("messages", pa.list_(pa.struct(list(turn.items())))),
              ("ground_truth", pa.string()), ("dataset", pa.string()), ("language", pa.string()),
              ("category", pa.string()), ("prompt_tokens", pa.int64())]
    if args.tools_column:
        fields.append(("tools", pa.list_(pa.string())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(out, schema=pa.schema(fields)), args.out)
    manifest = {"source": str(args.prompts.resolve()), "source_sha256": sha256(args.prompts),
                "output": str(args.out.resolve()), "output_sha256": sha256(args.out), "rows": len(out),
                "languages": len(kept), "mode": args.mode, "by_mode": dict(sorted(by_mode.items())),
                "rl_mode": args.rl_mode, "tools_column": args.tools_column,
                "max_prompt_tokens": args.max_prompt_tokens, "dropped_too_long": sum(dropped.values()),
                "per_language": {k: {"rows": kept[k], "dropped_too_long": dropped.get(k, 0)} for k in sorted(kept)}}
    if args.mode == "mixed":
        manifest["thinking_prob"] = args.thinking_prob
        manifest["seed"] = args.seed
        manifest["stratify_by_language"] = args.stratify_by_language
    Path(str(args.out) + ".manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "per_language"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
