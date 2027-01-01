"""Host-only aggregate diagnostics from verified voluntary 114 records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import advance140, commander_trade, front_cover, regroup, tempo_cover
from scripts import flag_trade_fit, regroup_trial, tempo_check
from scripts import reexposure_games as games
from scripts.reexposure_audit import human


def quiet(v, m, reply):
    rank = v.board[m[0]]
    if v.board[m[1]] or rank not in (7, 8, 10) or not reply:
        return Counter()
    key = "bomb" if rank == 10 else "officer"
    out = Counter({key: 1})
    hazards = tempo_cover.hazards(v, m)
    out[key + "_exposed"] += bool(hazards)
    # Public immediate losses, without inferring the true price of a bomb trade.
    if reply[2] == m[1] and reply[3] == (3 if rank == 10 else 1):
        out[key + "_hit"] += 1
        out[key + "_hit_from_warning"] += reply[1] in hazards
    return out


@torch.no_grad()
def scan(base, risk, model, own, f, h, *, shadow):
    """Never pass the other player's own formation to a forecast or print a game."""
    counts = Counter()
    mem = Memory(own, 0, f)
    for t, e in enumerate(h):
        if not e[0]:
            v = mem.decision()
            a = tuple(e[1:3])
            reply = h[t + 1] if t + 1 < len(h) else None
            counts.update(quiet(v, a, reply))
            if v.board[a[0]] == 9 and v.board[a[1]] == -13:
                y = flag_trade_fit.revealed(e, reply)
                if y is not None:
                    counts["exchanges"] += 1
                    counts["both"] += y
            if shadow:
                prefix = h[:t]
                m, state = base.step(own, 0, f, prefix)
                if state == advance140.State() and front_cover.offer(base, risk, v, m):
                    counts["offers"] += 1
                    for name, bot in (
                        ("wait", regroup.Player(base, risk, "develop")),
                        ("selective", commander_trade.Player(base, risk, model)),
                        ("covered", tempo_cover.Player(base, risk)),
                    ):
                        pair = bot.step(own, 0, f, prefix)
                        regroup_trial.verify(bot, v, f, prefix, None, pair)
                        counts[name] += pair[0] != m
        mem.push(e)
    return counts


def tally(base, risk, model, records):
    out = Counter()
    for b, f, h in records:
        out["games"] += 1
        for s, name in enumerate(("computer", "human")):
            board, first, path = games.orient(b, f, h, s)
            c = scan(
                base, risk, model, private_setup(board, 0), first, path, shadow=not s
            )
            out.update({name + "_" + k: v for k, v in c.items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    player = challenge140.load()[1].player
    games.ev.web.player = player
    counts = tally(
        player,
        tempo_check.frozen(a.policy),
        json.loads(a.model.read_text()),
        human(a.folder),
    )
    print(json.dumps(counts, sort_keys=True))
