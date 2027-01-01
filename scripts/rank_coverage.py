"""Which material situations were actually represented in 045's training pairs?"""

import argparse
from collections import Counter
from pathlib import Path

from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import supported
from scripts.distill_teacher import games, prefix


def count(raw, folder, keys):
    result = Counter()
    for key in keys:
        for g, r in games(raw / key / "games.jsonl", folder / f"both-{key}.jsonl"):
            v, _ = prefix(g, r)
            n = mobile(v.board, 0)
            result["pairs"] += 1
            result["two"] += int(n == 2)
            result["six_or_fewer"] += int(n <= 6)
            result["past48"] += int(r["ply"] > 48)
            for k, (i, j) in enumerate(r["actions"]):
                if (i, j) not in v.actions:
                    raise ValueError("illegal recorded choice")
                if not k or v.board[j] != -13:
                    continue
                ranks = supported(Evidence(v.history))[j]
                if {combat(v.board[i], z) for z in ranks} == {2, 3}:
                    result["trade_or_loss"] += 1
                    result["trade_or_loss_late"] += int(n <= 6)
                    result["trade_or_loss_two"] += int(n == 2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    for k in ("ab", "c"):
        print(k, count(a.raw, a.folder, k), flush=True)
