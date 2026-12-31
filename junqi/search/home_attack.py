"""A two-turn flag defence shared across indistinguishable combat outcomes."""

from junqi.envs.game import reconstruct, rotate
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def safer_attack(v, move):
    """Prefer a strict reduction in possible forced losses at our home end."""
    check(v)
    i, j = move
    if move not in v.actions:
        raise ValueError("illegal proposal")
    if (
        v.board[j] != -13
        or not v.moved[j]
        or (j < 45 and i not in entrances(v.board.index(12)))
    ):
        return move
    attacks = [m for m in v.actions if m[1] == j]
    if len(attacks) < 2:
        return move
    d = Defence(v)
    original = d.masks[j]
    if d.check([move], 2, True):
        return move
    losses = dict.fromkeys(attacks, 0)
    for rank in sorted(d.guard.known[j]):
        d.masks[j] = 1 << rank
        for action in d.check(attacks, 2, False):
            losses[action] |= 1 << rank
    if not losses[move]:
        return move

    choices = []
    for action, mask in losses.items():
        if mask == losses[move] or mask & ~losses[move]:
            continue
        # A single defence must work over the whole complement. Separate proofs
        # per rank could require choosing different moves on identical evidence.
        d.masks[j] = original & ~mask
        if d.check([action], 2, True):
            choices.append(action)
    d.masks[j] = original
    if not choices:
        return move
    lost = d.check(choices, 3, False)
    return min(
        (m for m in choices if m not in lost),
        key=lambda m: (losses[m].bit_count(), m),
        default=move,
    )


class ProtectFlagPlayer:
    def __init__(self, player):
        self.player = player

    def step(self, own, side, first, events, used=False):
        chosen, state = self.player.step(own, side, first, events, used)
        v = reconstruct(own, side, first, events)
        return rotate(safer_attack(v, rotate(chosen, side)), side), state


class ProtectTrialPlayer:
    """Only cancel a proposed switch when the certified alternative is the baseline."""

    def __init__(self, player):
        self.player = player

    def step(self, own, side, first, events, used=False):
        chosen, state = self.player.step(own, side, first, events, used)
        if not state or used:
            return chosen, state
        v = reconstruct(own, side, first, events)
        move = rotate(chosen, side)
        better = safer_attack(v, move)
        if better != move:
            from junqi.agents.inference import probabilities

            p = probabilities(self.player.actor, v)
            if v.actions[p.index(max(p))] == better:
                return rotate(better, side), state
        return chosen, state
