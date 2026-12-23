"""Root tactics based on what all consistent enemy formations have in common."""

from math import exp

from junqi._engine import moves
from junqi.agents.baselines import threats
from junqi.envs.game import CAMPS
from junqi.models.informed import exchange
from junqi.search.clearance import clearance_prior
from junqi.search.defence import camp_prior
from junqi.search.evidence import ORIGINS, combat, turns
from junqi.search.sampling import supported


def entrances(flag):
    return {flag - 1, flag + 1, flag + (5 if flag < 30 else -5)}


def after(board, i, j):
    b = board.copy()
    b[j], b[i] = b[i], 0
    return b


def prefer(actions, subset):
    return actions & subset or actions


def invasion(board, flag, known, prediction, occupied, quiet):
    """Find attackers that can enter an undefended flag approach and survive.

    Reserve 1 for a breach by a single attacker with every supported rank.
    Without predictions only report these rank-independent threats.
    """
    danger = entrances(flag)
    peak = 0.0
    for x, z in moves(board, 1):
        if z not in danger or (not board[z] and quiet >= 68):
            continue
        possible = known[x]
        limit = 1 if turns(x, z, occupied) else 10
        attack = {r for r in possible if r <= limit and (not board[z] or combat(r, board[z]) == 1)}
        if not attack:
            continue
        replies = moves(after(board, x, z), 0)
        # A counterattack against either enemy HQ can win the race.
        if any(j in (1, 3) and 12 in known.get(j, ()) for _, j in replies):
            continue
        for i, j in replies:
            if j == z:
                attack = {r for r in attack if combat(board[i], r) == 2}
        if attack == possible:
            return 1.0
        if attack and prediction is not None:
            row = prediction[x]
            peak = max(peak, min(0.99, sum(row[r - 1] for r in attack)))
    return peak


class Guard:
    def __init__(self, v, evidence):
        self.known = known = supported(evidence)
        self.legal = legal = set(v.actions)
        self.danger = danger = threats(v)
        b = v.board
        self.wins, self.saves, self.attempts, self.probes = set(), set(), set(), set()
        self.losses, self.waste, self.hangs, self.mates = set(), set(), set(), set()
        draws = set()
        # One board underestimates enemy reach (proof of an attack). The
        # other overestimates it (proof an attack cannot happen).
        certain, possible = list(b), list(b)
        for cell, ranks in known.items():
            certain[cell] = -max(ranks)
            possible[cell] = -min(ranks)
        self.possible = possible
        entry = set().union(*(entrances(i) for i in known if known[i] == {12}))
        for a in v.actions:
            i, j = a
            rank = b[i]
            if j in known:
                targets = known[j]
                remove, survive = exchange(rank, tuple(targets))
                if targets == {12}:
                    self.wins.add(a)
                elif 12 in targets:
                    self.probes.add(a)
                if remove == 0:
                    self.losses.add(a)
                if j in danger and remove:
                    self.attempts.add(a)
                    if remove == 1:
                        self.saves.add(a)
                if (
                    rank == 10
                    and max(targets) <= 5
                    and any(z == j and max(targets) < b[x] < 10 for x, z in v.actions)
                ):
                    self.waste.add(a)
                if survive != 1:
                    continue
            elif v.quiet == 69:
                draws.add(a)
                continue
            elif j not in CAMPS and rank < 9:
                # A quiet move allows a reply that wins the piece outright,
                # even if the opponent holds the weakest compatible attacker.
                if any(
                    z == j and all(combat(r, rank) == 1 for r in known[x])
                    for x, z in moves(after(certain, i, j), 1)
                ):
                    self.hangs.add(a)
            if j in entry and not danger and (j in known or v.quiet < 68):
                if not any(
                    z == j and any(r <= 10 and combat(r, rank) != 2 for r in known[x])
                    for x, z in moves(after(possible, i, j), 1)
                ):
                    self.mates.add(a)
        safe = legal - self.losses
        urgent = set()
        if danger:
            if len(danger) == 1:
                urgent = self.saves or (self.attempts | self.probes)
            urgent = urgent or draws or self.probes
        self.forced = self.wins or urgent or self.mates
        allowed = self.forced or safe or legal
        allowed = prefer(allowed, legal - self.hangs)
        allowed = prefer(allowed, legal - self.waste)
        self.allowed = allowed

    def exposure(self, v, prediction, *, breaches=None):
        """Return estimated risks, optionally recording unavoidable breaches."""
        risks = {}
        if self.forced or 12 not in v.board:
            return risks
        flag = v.board.index(12)
        occupied = {i for i, r in enumerate(v.board) if r}
        for i, j in self.allowed:
            if not v.board[j] and v.quiet == 69:
                continue
            branches = {0: 1.0}
            if j in self.known:
                branches = {}
                for r in self.known[j]:
                    result = combat(v.board[i], r)
                    chance = prediction[j][r - 1] if prediction is not None else 0.0
                    branches[result] = branches.get(result, 0.0) + chance
            risk = 0.0
            certain = True
            for outcome, chance in branches.items():
                if outcome == 4:
                    certain = False
                    continue
                b = self.possible.copy()
                b[i] = 0
                if outcome != 2:
                    b[j] = 0 if outcome == 3 else v.board[i]
                cells = occupied - {i, j}
                if b[j]:
                    cells.add(j)
                score = invasion(
                    b, flag, self.known, prediction, cells, 0 if outcome else v.quiet + 1
                )
                # Check every compatible outcome, even with zero model mass.
                certain &= score == 1.0
                risk += chance * score
            risks[i, j] = risk
            if certain and breaches is not None:
                breaches.add((i, j))
        return risks

    def adjust(
        self, v, prior, evidence, prediction, *, defend=False, clearance=False, flag_route=False,
        risks=None,
    ):
        # The old mask can force a now disproved defence. Fall back only
        # within the narrowed legal set when no old probability remains.
        live = {a for a, p in zip(v.actions, prior) if p > 0}
        allowed = prefer(self.allowed, live)
        probs = dict(zip(ORIGINS, prediction, strict=True))
        by_cell = {cell: probs[t] for cell, t in evidence.at.items()}
        if risks is None:
            risks = self.exposure(v, by_cell)
        board = v.board
        weights = []
        for (i, j), p in zip(v.actions, prior):
            if (i, j) not in allowed:
                weights.append(0.0)
                continue
            delta = 0.0
            if j in self.known and 12 not in self.known[j]:
                options = self.known[j]
                rank = board[i]
                # Temper the classifier with a uniform component. Learned
                # odds must never turn a possible identity into a certainty.
                row = probs[evidence.at[j]]
                mass = sum(row[r - 1] for r in options)
                win = remove = 0.0
                for r in options:
                    w = 0.8 * row[r - 1] / max(mass, 1e-12) + 0.2 / len(options)
                    result = combat(rank, r)
                    remove += w * (result != 2)
                    win += w * (result == 1)
                base_remove, base_win = exchange(rank, tuple(options))
                delta = 2.2 * (remove - base_remove) + 1.7 * (win - base_win)
                if rank >= 7 and rank < 10 and j < 10 and 11 in options:
                    delta -= 1.5 * row[10]
                if j in self.danger:
                    delta += 3 * remove
            weights.append((p or 1.0) * exp(delta - 6 * risks.get((i, j), 0)))
        if clearance:
            weights = clearance_prior(v, self, weights, risks, by_cell, flag_route=flag_route)
        if defend:
            weights = camp_prior(v, self, weights, risks)
        total = sum(weights)
        return [w / total for w in weights]
