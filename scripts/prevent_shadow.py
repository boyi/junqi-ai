"""On-host aggregate for consented games. Do not publish individual histories."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge182
from junqi.envs.game import private_setup, reconstruct
from junqi.search import pursuit_check, pursuit_trap
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from scripts import cost_shadow, route_variants
from scripts import reexposure_match as match
from scripts.reexposure_audit import audit, human


def status(board, first, prefix, move, reply):
    """Separately count blocked moves and moves that turned into combat."""
    referee = Game(board, first)
    for e in prefix:
        if referee.step(tuple(e[1:3])) != e:
            raise ValueError("incorrect prefix")
    if referee.step(move)[3]:
        raise ValueError("expected quiet move")
    if referee.is_terminal():
        return "terminal"
    action = tuple(reply[1:3])
    if action not in referee.get_legal_actions():
        return "blocked"
    event = referee.step(action)
    if event == reply:
        return "identical"
    return f"changed_outcome_{event[3]}"


@torch.no_grad()
def tally(base, records, *, mode="double"):
    counts = Counter()
    player = pursuit_check.Player(base, match.ev.web.player, mode=mode)
    for board, first, events in records:
        counts["games"] += 1
        own = private_setup(board, 0)
        decisions = []
        for t, e in enumerate(events):
            if e[0]:
                continue
            counts["positions"] += 1
            # Each historical decision stands alone, with no plan carried
            # across a move that the counterfactual player never played.
            prefix = events[:t]
            raw, state = base.step(own, 0, first, prefix)
            if raw != tuple(e[1:3]):
                counts["different_control"] += 1
                continue
            v = reconstruct(own, 0, first, prefix)
            proposal = player.proposal(v, raw)
            if not proposal:
                continue
            selected, post = player.step(own, 0, first, prefix)
            if selected == raw:
                counts["committed"] += 1
                continue
            if selected != proposal.new or post != state:
                raise ValueError("incorrect plan")
            inputs = list(match.test_views(v, first, prefix))
            match.verify_choice(base, inputs, None, (raw, state))
            match.verify_choice(player, inputs, None, (selected, post))
            forcing = pursuit_trap.traps(Guard(v, Evidence(v.history)), raw)
            decisions.append((t, proposal, forcing))

        hits = {t for t, _, _, hit in audit(board, first, events) if hit}
        counts["free_captures"] += len(hits)
        for t, change, forcing in decisions:
            counts["changes"] += 1
            counts["lost_contacts"] += change.lost_contacts
            if t + 1 >= len(events):
                continue
            reply = events[t + 1]
            if change.chase is None:
                counts["direct"] += 1
                counts["direct_hit"] += int(t in hits)
                if t in hits:
                    v = reconstruct(own, 0, first, events[:t])
                    for b in (board, *route_variants.draws(v, 12, 18401)):
                        referee = Game(b, first)
                        for e in events[:t]:
                            if referee.step(tuple(e[1:3])) != e:
                                raise ValueError("different public prefix")
                        _, risk = cost_shadow.grade(referee, change.new)
                        counts["remaining_direct"] += int(risk)
                        counts["checked_direct"] += 1
                continue
            counts["pursued"] += tuple(reply[1:3]) in forcing and not reply[3]
            if t + 2 not in hits:
                continue
            counts["before_loss"] += 1
            counts[status(board, first, events[:t], change.new, reply)] += 1
            for key, agent, move in (
                ("original", base, change.old),
                ("rescue", player, change.new),
            ):
                result = cost_shadow.replay(
                    agent, board, first, events[:t], move, reply
                )
                for name, value in result.items():
                    counts[f"{key}_{name}"] += value
    return dict(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--mode", choices=pursuit_check.MODES, default="double")
    args = p.parse_args()
    torch.set_num_threads(1)
    baseline = challenge182.load()[1].player
    match.ev.web.player = baseline.base.base
    print(tally(baseline, human(args.folder), mode=args.mode))
