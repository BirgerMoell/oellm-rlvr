#!/usr/bin/env python3
"""Score a table of (conversation, answer) items on running reward servers and compare with reference rewards.

  python scripts/check_reward_model.py --registry $RUN/reward_servers --items items.parquet --servers 4 \
      [--token-file $RUN/secrets/rm_token] [--out check.json]

items.parquet: ``messages`` (list of {role, content} or its JSON string), ``answer``, optionally ``reference``
(the reward the RM training run computed for the same item) and ``pair`` + ``side`` (``a``/``b``) to compare pair
differences. Reports throughput and, with references, the correlation of rewards and of pair differences, the
largest deviation, and how many pairs change their winner. A served RM should match its training run closely
(LUMI, Gemma 4 31B RM: correlation 0.99997, see docs/rlaif.md); a large deviation means the input format,
weights or engine differ.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from oellm_rlvr.reward_model import RewardClient  # noqa: E402


def pearson(x, y) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--servers", type=int, default=1, help="wait for this many servers")
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--wait", type=float, default=3600)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import pyarrow.parquet as pq

    rows = pq.read_table(args.items).to_pylist()
    items = [{"messages": json.loads(r["messages"]) if isinstance(r["messages"], str) else r["messages"],
              "answer": r["answer"]} for r in rows]
    client = RewardClient(registry=args.registry, token_file=args.token_file)
    urls = client.wait(n=args.servers, timeout=args.wait)
    t = time.time()
    out = client.score(items)
    seconds = time.time() - t
    tokens = sum(out["tokens"])
    result = {"servers": len(urls), "items": len(items), "tokens": tokens, "seconds": round(seconds, 1),
              "items_per_second": round(len(items) / seconds, 2), "tokens_per_second": round(tokens / seconds),
              "cut": int(sum(out["cut"]))}
    if rows and "reference" in rows[0]:
        got = out["rewards"]
        ref = [float(r["reference"]) for r in rows]
        result.update(reward_pearson=round(pearson(got, ref), 6),
                      reward_abs_diff_mean=round(sum(abs(a - b) for a, b in zip(got, ref)) / len(ref), 5),
                      reward_abs_diff_max=round(max(abs(a - b) for a, b in zip(got, ref)), 5))
        if "pair" in rows[0]:
            pairs: dict = {}
            for r, g in zip(rows, got):
                pairs.setdefault(r["pair"], {})[r["side"]] = (g, float(r["reference"]))
            full = [p for p in pairs.values() if set(p) == {"a", "b"}]
            gd = [p["a"][0] - p["b"][0] for p in full]
            rd = [p["a"][1] - p["b"][1] for p in full]
            result.update(pairs=len(full), diff_pearson=round(pearson(gd, rd), 6),
                          winner_changes=sum((x > 0) != (y > 0) for x, y in zip(gd, rd)),
                          winner_changes_ref_margin_over_0_1=sum((x > 0) != (y > 0) for x, y in zip(gd, rd)
                                                                 if abs(y) > 0.1))
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
