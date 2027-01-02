"""Independent referee for the missed immobilisation and both new defences."""

from collections import Counter
from itertools import product
from random import Random

from junqi._engine import Game

from junqi.envs.game import rotate
from junqi.search import tempo205 as policy
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from scripts import certificate204, study205
from scripts.branch_audit import unchanged
from scripts.partition_check import position
from scripts.route_check import replies


def witnesses():
    # Condition two identities together while preserving the captured inventory.
    b, f, h = study205.case()
    v = study205.view(b, f, h)
    e = Evidence(v.history)
    state = position(v)
    state.board[34] = state.board[9] = 0
    del state.known[9]
    sample = Sampler(e, [[1] * 12] * 25)
    rng = Random(20500)
    for (x, y), possible in replies(state):
        if y != 7:
            continue
        for r, s in product(sorted(e.options[e.at[9]]), sorted(possible)):
            try:
                ranks = sample.draw(rng, fixed={e.at[9]: r, e.at[x]: s})
            except ValueError:
                continue
            army = opening(v)
            for token, rank in ranks.items():
                army[token] = -rank
            game = Game(army, f)
            for event in h:
                if game.step(tuple(event[1:3])) != event:
                    raise ValueError("inconsistent army")
            if game.step((34, 9))[3] != 3 or game.is_terminal():
                continue
            if (x, y) not in game.get_legal_actions():
                continue
            game.step((x, y))
            if game.result() != (1, "blocked"):
                continue
            for _, seat, first, history in unchanged(v, army, f, h):
                a = study205.games.flip(army) if seat else army
                trial = Game(a, first)
                for ev in history:
                    if trial.step(tuple(ev[1:3])) != ev:
                        raise ValueError("different prefix")
                for m in ((34, 9), (x, y)):
                    trial.step(rotate(m, seat))
                if trial.result() != (1 - seat, "blocked"):
                    raise ValueError("seat-dependent loss")
            yield (x, r, s), army


def prove():
    b, f, h = study205.case()
    root = study205.view(b, f, h[:125])
    plan = policy.choose(root, (7, 11), policy.State())
    pairs = plan.answers.copy()
    counts = Counter()
    certificate204.hold(position(root), plan.move, 4, counts, pairs)
    if pairs:
        raise ValueError("unreachable response")
    print("return", plan.move, counts)
    v = study205.view(b, f, h)
    shelter = policy.choose(v, (34, 9), policy.State())
    counts = Counter()
    certificate204.hold(position(v), shelter, 2, counts)
    print("shelter", shelter, counts)
    print("trade", [key for key, _ in witnesses()])


if __name__ == "__main__":
    prove()
