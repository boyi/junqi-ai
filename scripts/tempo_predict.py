"""Choose from the dealt opening before reading either scored trajectory."""

import argparse
from dataclasses import asdict
from functools import lru_cache, partial
from pathlib import Path
from time import process_time

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.early_value import LATER
from junqi.search import advance140, early, paired, tempo_draws
from junqi.search import opening_vote as vote
from junqi.search.reflection import action
from scripts import early_predict, reflection_games, tempo_fit
from scripts import reexposure_games as games
from scripts import reexposure_match as match


class Always:
    @staticmethod
    def advance(actor, sims):
        paired.advance(actor.search.replies, sims)


@lru_cache(maxsize=1)
def assets(value, path):
    models, bank = early_predict.assets(value)
    if models[0].steps != LATER:
        raise ValueError("expected the long value model")
    return models, bank, tempo_fit.load(path)


@torch.no_grad()
def predict(base, models, bank, policy, own, f, h, *, verify, sampled=False):
    v = reconstruct(own, 0, f, h)
    old, post = base.step(own, 0, f, h)
    offer, reason = vote.inspect(base, v, old, post)
    result = {"prefix": h, "old": old, "reason": reason}
    chosen = old
    if sampled:
        policy = tempo_draws.Draws(policy)
    chosen_name = "sampled" if sampled else "distill"
    if offer:
        if post != advance140.State():
            raise ValueError("cannot discard a plan")
        moves = offer.leader, offer.revision
        result["offer"] = asdict(offer)
        methods = [(chosen_name, policy)]
        if not sampled:
            methods = [("long", None), ("always", Always()), *methods]
        for name, net in methods:
            t = process_time()
            p = early.forecast(base, models, bank, v, moves, policy=net)
            use = moves[int(vote.prefer(p.public))]
            result[name] = {
                "move": use,
                "gains": p.public,
                "archived": p.archived,
                "seconds": process_time() - t,
            }
        if len({result[k]["archived"] for k, _ in methods}) != 1:
            raise ValueError("different draw counts")
        chosen = result[chosen_name]["move"]
        if verify:
            q = early.forecast(
                base,
                models,
                bank,
                vote.mirror(v),
                tuple(map(action, moves)),
                policy=policy,
            )
            if q.public != result[chosen_name]["gains"]:
                raise ValueError("different mirror result")
    if verify:
        inputs = list(match.test_views(v, f, h))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        player = early.Player(base, models, bank, policy=policy)
        match.verify_choice(player, inputs, None, (chosen, post))
    return result


def run(job, *, value, path, sampled=False):
    key, b = job
    base = games.ev.web.player
    f = key[3]
    h = reflection_games.prefix(base, b, f)
    return dict(
        key=key,
        **predict(
            base,
            *assets(value, path),
            private_setup(b, 0),
            f,
            h,
            verify=key[0] == "175",
            sampled=sampled,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("value", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("group", choices=("172", "173", "175"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--sampled", action="store_true")
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, value=a.value, path=a.model, sampled=a.sampled),
        reflection_games.jobs((a.group,)),
    )
