"""Aggregate the archived, consented games locally on the host. No record export."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.search import advance140
from junqi.search import last_bomb as bomb
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from scripts import last_audit
from scripts import reexposure_match as match
from scripts.reexposure_audit import free, human


def response(b, f, h, move, reply):
    """Hold the next enemy move fixed only when legal with the same public result."""
    env = Game(b, f)
    for event in h:
        last_audit.step(env, event)
    env.step(move)
    if env.is_terminal():
        return Counter(terminal=1)
    legal = env.get_legal_actions()
    stats = Counter(exposed=int(bool(free(env.get_global_state()[0], legal))))
    if reply and tuple(reply[1:3]) in legal:
        event = env.step(tuple(reply[1:3]))
        if event == list(reply):
            stats.update(
                same_reply=1, taken=int(event[3] == 1), flag=int(event[3] == 4)
            )
    return stats


def substitutes(v, target):
    """Can another unit remove the same target for every supported identity?"""
    ranks = Guard(v, Evidence(v.history)).known[target]
    attacks = [v.board[i] for i, j in v.actions if j == target and 1 <= v.board[i] <= 9]
    exchange = [r for r in attacks if all(combat(r, q) in (1, 3) for q in ranks)]
    return Counter(
        another_attack=int(bool(attacks)),
        certain_removal=int(bool(exchange)),
        small_removal=int(any(r <= 4 for r in exchange)),
        survives=int(any(all(combat(r, q) == 1 for q in ranks) for r in exchange)),
    )


@torch.no_grad()
def tally(base, items):
    # Every prefix starts independently with no commitment. A choice is never
    # substituted back into the next archived prefix.
    counts = Counter()
    modes = {mode: Counter() for mode in (*bomb.MODES, "covered")}
    for b, f, h in items:
        counts["games"] += 1
        r = last_audit.depletion(b, f, h)
        if r:
            counts["passive" if r["passive"] else "active"] += 1
            counts["unmatched"] += r["unmatched"]
            counts["small"] += r["victim"] <= 4
        own = private_setup(b, 0)
        mem = Memory(own, 0, f)
        for t, e in enumerate(h):
            if not e[0]:
                counts["decisions"] += 1
                v = mem.decision()
                if any(bomb.eligible(v.board, a) for a in v.actions):
                    counts["possible"] += 1
                    prefix = h[:t]
                    move, post = base.step(own, 0, f, prefix)
                    if post == advance140.State() and bomb.eligible(v.board, move):
                        counts["candidate"] += 1
                        counts.update(substitutes(v, move[1]))
                        why, _offer = bomb.assess(base, v, move)
                        counts["agrees"] += move == tuple(e[1:3])
                        counts[why] += 1
                        if r and t == r["t"] and move == tuple(e[1:3]):
                            counts["exchanged_for_small"] += r["victim"] <= 4
                            counts["other_stronger"] += r["unmatched"]
                        choices = list(match.test_views(v, f, prefix))
                        match.verify_choice(base, choices, None, (move, post))
                        for mode, c in modes.items():
                            agent = (
                                bomb.Covered(base)
                                if mode == "covered"
                                else bomb.Player(base, mode)
                            )
                            alt = agent.change(v, move)
                            match.verify_choice(
                                agent, choices, None, (alt or move, post)
                            )
                            if alt:
                                c["changes"] += 1
                                c["agree_with_archive_before"] += move == tuple(e[1:3])
                                reply = h[t + 1] if t + 1 < len(h) else None
                                for label, m in (("base", move), ("new", alt)):
                                    for k, n in response(
                                        b, f, prefix, m, reply
                                    ).items():
                                        c[label + "_" + k] += n
            mem.push(e)
    return {"archive": counts, "policies": modes}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    match.ev.web.player = base
    print(json.dumps(tally(base, human(args.folder)), sort_keys=True))
