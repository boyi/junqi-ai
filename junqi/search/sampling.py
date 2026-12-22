"""Generate complete enemy formations from constrained, learned rank estimates."""

from math import log

from junqi.models.informed import COUNTS
from junqi.search.evidence import ORIGINS


class Sampler:
    """Weighted matching of original pieces to the 25 available rank slots.

    Independent classification can produce a second commander or leave no
    place for a mine. Matching also works at the end of a long game when
    rejection sampling would rarely generate a valid opening.
    """

    def __init__(self, evidence, probabilities):
        self.choices = {}
        for token, row in zip(ORIGINS, probabilities, strict=True):
            self.choices[token] = [
                (r, max(row[r - 1], 1e-9)) for r in sorted(evidence.options[token])
            ]

    def draw(self, rng):
        # Exponential races give a weighted random preference order. Process
        # tight constraints first, randomizing ties to avoid a left/right bias.
        prefs = {
            t: [r for r, _ in sorted(opts, key=lambda x: -log(1 - rng.random()) / x[1])]
            for t, opts in self.choices.items()
        }
        occupants = [[] for _ in COUNTS]

        def assign(token, visited):
            for r in prefs[token]:
                if len(occupants[r]) < COUNTS[r]:
                    occupants[r].append(token)
                    return True
            for r in prefs[token]:
                if r in visited:
                    continue
                visited.add(r)
                for k, other in enumerate(occupants[r]):
                    if assign(other, visited):
                        occupants[r][k] = token
                        return True
            return False

        for t in sorted(ORIGINS, key=lambda i: (len(prefs[i]), rng.random())):
            if not assign(t, set()):
                raise ValueError("no formation consistent with evidence")
        return {t: r for r, slots in enumerate(occupants) for t in slots}


def opening(v):
    """Undo our own moves and losses using only our side of the transcript."""
    own = [max(x, 0) for x in v.board]
    for away, i, j, outcome, rank, _, _ in reversed(v.history):
        if not away:
            own[i], own[j] = rank, 0
        elif outcome:
            own[j] = rank
    return own
