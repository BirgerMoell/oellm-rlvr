#!/usr/bin/env python3
"""Stage a policy checkpoint for TMAX with chat-template defaults, and prove the rendering unchanged.

TMAX renders prompts with ``tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_dict=False,
tools=...)`` and no other arguments (open_instruct/dataset_transformation.py ``rlvr_tokenize_v3``), so a template
switch such as ``enable_thinking`` keeps the template's default. Response sampling for the reward model ran
prelude-threeway-dpo in direct mode with ``enable_thinking=False`` (prelude-reward-modeling
``collect-responses/models.yaml``), which adds the empty reasoning block ``<think>\\n\\n</think>\\n\\n`` to the
generation prompt; TMAX would leave it out. This script makes a model directory whose template defaults to the
given values:

  python scripts/stage_rl_policy.py --source $PRM/data/models/prelude-threeway-dpo \\
      --dest $OELLM_SCRATCH/oellm-rl/models/prelude-threeway-dpo-direct --default enable_thinking=false \\
      --check $POOL/train.parquet

- every file of the checkpoint is hard-linked (no copy of the weights; same file system), except
  ``chat_template.jinja``, which gets one ``{%- set NAME = NAME if NAME is defined else VALUE -%}`` line per
  default in front of the original text;
- ``tokenizer_config.json`` must not carry its own ``chat_template`` (it would shadow the file);
- ``SOURCE.json`` records the source, the defaults and both templates' sha256;
- ``--check`` renders every conversation of a parquet file (``messages`` or ``prompt`` column) both ways and
  fails on any difference: TMAX's call on the staged checkpoint, and response sampling's call
  (``apply_chat_template(..., tokenize=False, **defaults)`` then ``encode(add_special_tokens=False)``,
  collect-responses/smoke_test.py ``render``) on the source. With a ``prompt_tokens`` column (the prepared prompt
  sets), the token counts must equal it too, which ties the check to the tokenizer version that made the set.

The staged tokenizer is what TMAX saves with its checkpoints: restore the source template before a release.
Run it in the container that runs TMAX (transformers version), on a login node with ``nice``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

TEMPLATE = "chat_template.jinja"


def jinja_literal(value: str) -> tuple[str, object]:
    """'false' -> ('false', False); '"x"' or 'x' -> ('"x"', 'x')"""
    lowered = value.strip().lower()
    if lowered in ("true", "false"):
        return lowered, lowered == "true"
    if lowered in ("none", "null"):
        return "none", None
    try:
        number = json.loads(value)
        if isinstance(number, (int, float)):
            return json.dumps(number), number
    except ValueError:
        pass
    text = value[1:-1] if len(value) >= 2 and value[0] == value[-1] == '"' else value
    return json.dumps(text), text


MIXED_RL_MODE_HEADER = (
    "{%- set enable_thinking = enable_thinking if enable_thinking is defined "
    "else not (messages and messages[-1].get('rl_mode') == 'default') -%}\n"
)
MIXED_RL_MODE_THINKING_INSTRUCTION_HEADER = (
    "{%- set _oellm_is_default = (messages and messages[-1].get('rl_mode') == 'default') -%}\n"
    "{%- set enable_thinking = enable_thinking if enable_thinking is defined else (not _oellm_is_default) -%}\n"
    "{%- set thinking_instruction = thinking_instruction if thinking_instruction is defined "
    "else ('no_think' if enable_thinking is false else 'think') -%}\n"
)


def stage(source: Path, dest: Path, defaults: dict[str, str], mixed_rl_mode: bool = False,
          mixed_thinking_instruction: bool = False, eos_token_ids: list[int] | None = None) -> dict:
    if not (source / TEMPLATE).is_file():
        raise SystemExit(f"{source} has no {TEMPLATE}")
    config = json.loads((source / "tokenizer_config.json").read_text())
    if config.get("chat_template"):
        raise SystemExit(f"{source}/tokenizer_config.json has its own chat_template; it would shadow {TEMPLATE}")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} exists and is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    skip_names = {TEMPLATE}
    if eos_token_ids is not None:
        skip_names.add("generation_config.json")
    linked = copied = 0
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name in skip_names:
            continue
        try:
            os.link(path.resolve(), dest / path.name)
            linked += 1
        except OSError:
            shutil.copy2(path, dest / path.name)
            copied += 1
    if eos_token_ids is not None:
        gcfg = json.loads((source / "generation_config.json").read_text())
        gcfg["eos_token_id"] = eos_token_ids
        (dest / "generation_config.json").write_text(json.dumps(gcfg, indent=2) + "\n")
    original = (source / TEMPLATE).read_text()
    if mixed_thinking_instruction:
        header = MIXED_RL_MODE_THINKING_INSTRUCTION_HEADER
    elif mixed_rl_mode:
        header = MIXED_RL_MODE_HEADER
    else:
        header = ""
    header += "".join(f"{{%- set {name} = {name} if {name} is defined else {jinja_literal(value)[0]} -%}}\n"
                      for name, value in defaults.items())
    (dest / TEMPLATE).write_text(header + original)
    record = {"source": str(source.resolve()), "defaults": {k: jinja_literal(v)[1] for k, v in defaults.items()},
              "mixed_rl_mode": mixed_rl_mode or mixed_thinking_instruction,
              "mixed_thinking_instruction": mixed_thinking_instruction,
              "eos_token_ids_override": eos_token_ids,
              "template_sha256": {"source": hashlib.sha256(original.encode()).hexdigest(),
                                  "staged": hashlib.sha256((header + original).encode()).hexdigest()},
              "linked": linked, "copied": copied, "staged_by": "oellm-rlvr scripts/stage_rl_policy.py",
              "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (dest / "SOURCE.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def conversations(path: Path, limit: int | None):
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    column = "messages" if "messages" in table.column_names else "prompt"
    counts = table.column("prompt_tokens").to_pylist() if "prompt_tokens" in table.column_names else None
    gts = table.column("ground_truth").to_pylist() if "ground_truth" in table.column_names else None
    ids = table.column("id").to_pylist() if "id" in table.column_names else list(range(table.num_rows))
    for k, value in enumerate(table.column(column).to_pylist()):
        if limit is not None and k >= limit:
            break
        messages = json.loads(value) if isinstance(value, str) else value
        gt_mode = None
        if gts is not None and isinstance(gts[k], str) and gts[k].startswith("{"):
            gt_mode = json.loads(gts[k]).get("mode")
        yield ids[k], messages, (counts[k] if counts else None), gt_mode


def check(source: Path, dest: Path, defaults: dict[str, str], path: Path, limit: int | None,
          mixed_rl_mode: bool = False, mixed_thinking_instruction: bool = False) -> int:
    from transformers import AutoTokenizer

    is_mixed = mixed_rl_mode or mixed_thinking_instruction
    kwargs = {k: jinja_literal(v)[1] for k, v in defaults.items()}
    reference = AutoTokenizer.from_pretrained(str(source))
    staged = AutoTokenizer.from_pretrained(str(dest), use_fast=True)   # TMAX: get_tokenizer_tulu_v2_2
    pad = staged.pad_token_id
    n = differ = count_differ = default_differs = 0
    by_mode: dict[str, int] = {}
    for row_id, raw_messages, count, gt_mode in conversations(path, limit):
        n += 1
        clean = [{"role": m["role"], "content": m["content"]} for m in raw_messages]
        if is_mixed:
            rl_mode = raw_messages[-1].get("rl_mode")
            expected_mode = "default" if rl_mode == "default" else "thinking"
            if gt_mode is not None and gt_mode != expected_mode:
                differ += 1
                if differ <= 3:
                    print(f"MODE MISMATCH {row_id}: rl_mode={rl_mode!r} vs ground_truth.mode={gt_mode!r}",
                          file=sys.stderr)
            row_kwargs = {**kwargs, "enable_thinking": expected_mode == "thinking"}
            if mixed_thinking_instruction:
                row_kwargs["thinking_instruction"] = "no_think" if expected_mode == "default" else "think"
            staged_input = raw_messages
            by_mode[expected_mode] = by_mode.get(expected_mode, 0) + 1
        else:
            row_kwargs = kwargs
            staged_input = clean
        text = reference.apply_chat_template(clean, add_generation_prompt=True, tokenize=False, **row_kwargs)
        want = reference.encode(text, add_special_tokens=False)
        got = staged.apply_chat_template(staged_input, add_generation_prompt=True, return_dict=False, tools=None)
        got = [t for t in got if t != pad]
        if got != want:
            differ += 1
            if differ <= 3:
                print(f"DIFFERENT {row_id}: TMAX {len(got)} tokens, sampling {len(want)}", file=sys.stderr)
                print("  TMAX     ...", repr(staged.decode(got[-40:])), file=sys.stderr)
                print("  sampling ...", repr(reference.decode(want[-40:])), file=sys.stderr)
        if not is_mixed and count is not None and int(count) != len(want):
            count_differ += 1
            if count_differ <= 3:
                print(f"COUNT {row_id}: {len(want)} tokens now, {count} when the set was made", file=sys.stderr)
        if is_mixed and count is not None and len(want) > int(count):
            count_differ += 1
            if count_differ <= 3:
                print(f"COUNT {row_id}: rendered {len(want)} > recorded direct prompt_tokens {count}", file=sys.stderr)
        if n <= 200:   # how often the unstaged default would differ (why staging is needed)
            plain = reference.apply_chat_template(clean, add_generation_prompt=True, return_dict=False, tools=None)
            default_differs += [t for t in plain if t != pad] != want
    result = {"checked": n, "different": differ, "prompt_tokens_different": count_differ,
              "unstaged_default_differs_in_first_200": default_differs}
    if is_mixed:
        result["by_mode"] = by_mode
    print(json.dumps(result))
    return 1 if differ or count_differ else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--default", action="append", default=[], metavar="NAME=VALUE",
                    help="template variable default, e.g. enable_thinking=false (repeatable)")
    ap.add_argument("--mixed-rl-mode", action="store_true",
                    help="select enable_thinking per row from messages[-1]['rl_mode'] ('default' -> false, else true)")
    ap.add_argument("--mixed-thinking-instruction", action="store_true",
                    help="also set thinking_instruction ('no_think' / 'think') from rl_mode (e.g. Propella-Excellent)")
    ap.add_argument("--eos-token-ids", type=str, default=None,
                    help="comma-separated eos_token_id override written to staged generation_config.json (e.g. '4,2')")
    ap.add_argument("--check", type=Path, default=None, help="parquet of conversations to compare token for token")
    ap.add_argument("--limit", type=int, default=None, help="check only the first N conversations")
    ap.add_argument("--check-only", action="store_true", help="the destination is already staged")
    args = ap.parse_args()
    defaults = {}
    for item in args.default:
        name, sep, value = item.partition("=")
        if not sep or not name.isidentifier():
            raise SystemExit(f"--default needs NAME=VALUE, got {item!r}")
        defaults[name] = value
    eos_ids = [int(x.strip()) for x in args.eos_token_ids.split(",") if x.strip()] if args.eos_token_ids else None
    if not args.check_only:
        print(json.dumps(stage(args.source, args.dest, defaults, mixed_rl_mode=args.mixed_rl_mode,
                               mixed_thinking_instruction=args.mixed_thinking_instruction, eos_token_ids=eos_ids)))
    return check(args.source, args.dest, defaults, args.check, args.limit,
                 mixed_rl_mode=args.mixed_rl_mode,
                 mixed_thinking_instruction=args.mixed_thinking_instruction) if args.check else 0


if __name__ == "__main__":
    sys.exit(main())
