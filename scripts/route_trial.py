"""Exploratory 082Q. Seek a likely mine with a preparatory move, without a collision gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.access_return import advantage
from junqi.models.policy import load_actor
from junqi.search.support import SupportSearch, comparison
from junqi.search.tree import Search
from junqi.training.storage import append
from scripts.access_rows import planned
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_arena import identical
from scripts.search_labels import replay_line
from scripts.support_arena import candidate


def eligible(w, z):
    # features[1] denotes an immediate attack. features[3] is 2 * (P(mine) - .5).
    return not z[1] and z[3] >= 0.5 and advantage(w, z) > 0


class RouteSearch(SupportSearch):
    def __init__(self, payload):
        super().__init__(payload)
        if self.gain is None:
            raise ValueError("route trial requires paired weights")

    def proposal(self, v, old, prior, prepared=None):
        value = comparison(self.layout_net, self.forecasts, v, old, prior, prepared)
        if value is not None and eligible(self.gain, value[3]):
            return value
        return None

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        # Compare against 061 itself, without applying the 082 collision rule first.
        base = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return base
        value = self.proposal(v, v.actions[base.index(max(base))], prior)
        if value is None:
            return base
        return [float(m == value[1]) for m in v.actions]


def players(root):
    torch.set_num_threads(1)
    paths = [root / k for k in ("061.pt", "full077.pt", "forecast.pt", "gain.pt")]
    trial = candidate(*paths)
    if not identical(load(root / "082.pt"), trial):
        raise ValueError("mismatched candidate")
    a = load_actor(paths[0])
    q = load_actor(paths[0])
    q.search = RouteSearch(trial)
    return a, q


def setup(root):
    global actors
    actors = players(root)


def group(row):
    a, q = actors
    out = []
    for f, r in enumerate(row["pair"]):
        visited = set()
        for t, p, v, old, prepared in planned(r):
            if p in visited or not prepared[-1]:
                continue
            value = q.search.proposal(v, old, neural_prior(a, v), prepared)
            if value is None:
                continue
            j, m, probs, z = value
            if choose(a, v) != old or choose(q, v) != m or v.board[m[1]]:
                raise ValueError("wrong route")
            visited.add(p)
            b = r["initial"] if not p else [-x for x in r["initial"][::-1]]
            line = finish(b, v, m, q, a)
            replay_line(b, v, m, line)
            out.append(
                {
                    "first": f,
                    "side": p,
                    "t": t,
                    "move": m,
                    "target": j,
                    "prob": probs,
                    "gain": advantage(q.search.gain, z),
                    "line": line,
                    "base": score(r, p),
                }
            )
    return {"key": row["key"], "route": out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "source", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        args.workers, initializer=setup, initargs=(args.root,)
    ) as pool:
        for n, row in enumerate(pool.map(group, inputs(args.source)), 1):
            append(args.output, [row])
            if n % 8 == 0:
                print(n, flush=True)
