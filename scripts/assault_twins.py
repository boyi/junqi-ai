"""Stress the six examples under other armies consistent with the same observation."""

from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, reconstruct
from junqi.models.assault import attack, choose
from junqi.models.choice_belief import distribution
from junqi.models.policy import encode, load_actor
from junqi.search.engineer_entry import estimates
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import assault_arena as arena
from scripts.assault_study import STUDIES, pack


@torch.no_grad()
def rollout(v, boards):
    """Compare the same three policies. Each simulated player sees its own pieces."""
    actor = arena.games.arena.players["plain"]
    sims = []
    for board in boards:
        for limit in arena.LIMITS:
            sim = Simulation(board, v.history)
            if sim.game.is_terminal() or sim.decision() != v:
                raise ValueError("mismatched initial observation")
            sims.append((sim, limit))
    live = sims
    while live:
        views = [s.decision() for s, _ in live]
        logits = actor(encode(views, informed=True))
        selected = logits.argmax(1).tolist()
        choices = {}
        next_turn = []
        for i, ((s, left), u, k) in enumerate(zip(live, views, selected, strict=True)):
            if left and s.game.current_player() == 0 and attack(u, u.actions[k]):
                if u not in choices:
                    p = logits[i, : len(u.actions)].softmax(0).tolist()
                    choices[u] = choose(u, p, arena.games.nets, arena.model)
                k, used = choices[u]
                left -= int(used)
            s.move(u.actions[k])
            if not s.game.is_terminal():
                next_turn.append((s, left))
        live = next_turn
    scores = [(1 + s.game.get_rewards()[0]) / 2 for s, _ in sims]
    return np.asarray(scores).reshape(len(boards), len(arena.LIMITS))


@torch.no_grad()
def run():
    arena.setup(Path("configs/assault123.json"))
    search = load_actor(arena.games.BASE).search
    groups = [
        item for group in arena.games.blocks("test", 128, 4500123) for item in group
    ]
    for n, first, *_ in STUDIES:
        study = pack(groups[n], first)
        history = study["games"][0]["moves"][: study["at"]]
        v = reconstruct([0] * 30 + study["own"], 0, first, history)
        # All six forks occur at the first eligible decision. A later fork
        # would require replaying and restoring the consumed opportunities.
        prior = arena.games.arena.players["plain"]
        memory = Memory([0] * 30 + study["own"], 0, first)
        for e in history:
            if e[0] == 0 and e[2] < 10:
                u = memory.decision()
                if attack(u, tuple(e[1:3])):
                    p = prior(encode([u], informed=True))[0].softmax(0).tolist()
                    if choose(u, p, arena.games.nets, arena.model)[1]:
                        raise ValueError("earlier opportunity")
            memory.push(e)
        ev = Evidence(v.history, stable_sampling=True)
        layout = distribution(arena.games.nets, v.history).tolist()
        boards = []
        for i, rows in enumerate(estimates(search, v, ev)):
            boards.extend(
                complete(
                    v, Sampler(ev, rows.tolist()), layout, seed=12380 + i, count=24
                )
            )
        scores = rollout(v, boards)
        print(
            n,
            len({tuple(b) for b in boards}),
            scores.sum(0),
            int((scores[:, 2] > scores[:, 0]).sum()),
            int((scores[:, 2] < scores[:, 0]).sum()),
            flush=True,
        )


if __name__ == "__main__":
    run()
