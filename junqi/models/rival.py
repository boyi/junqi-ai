"""Rival forecasts over feasible public actions and the rank making each move."""

from collections import Counter
from math import log

import torch

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models import reaction
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import after, entrances
from junqi.search.sampling import supported

WIDTH = reaction.WIDTH + 10 + 20


def tracks(own):
    # Information that player has given away through actions of surviving pieces.
    steps = Counter()
    kills = Counter()
    for away, i, j, out, *_ in own:
        if away:
            if out in (1, 3):
                steps.pop(j, None)
                kills.pop(j, None)
            elif out == 2:
                kills[j] += 1
        else:
            n, k = steps.pop(i, 0), kills.pop(i, 0)
            if out in (0, 1):
                steps[j] = n + 1
                kills[j] = k + int(out == 1)
    return steps, kills


@torch.no_grad()
def encode(search, board, history, quiet):
    """board and history belong to the observer immediately before a rival turn."""
    if any(x < 0 and x not in (-12, -13) for x in board):
        raise ValueError("unmasked rival rank")
    acts, base = reaction.encode(board, history, quiet)
    if not acts:
        return (), torch.empty((0, WIDTH))
    ev = Evidence(history, stable_sampling=True)
    ranks = supported(ev)
    dist = search.distribution(ev, history).tolist()
    home = entrances(board.index(12))
    src_count = Counter(i for i, _ in acts)
    target_count = Counter(j for _, j in acts)
    steps, kills = tracks(history)
    stats = {}
    rows = []
    for (i, j), x in zip(acts, base, strict=True):
        tok = ev.at[i]
        key = i, bool(x[20])
        if key not in stats:
            p = dist[ORIGINS.index(tok)]
            options = {1} if key[1] else ranks[i]
            raw = [max(1e-7, p[r - 1]) if r in options else 0 for r in range(1, 11)]
            mass = sum(raw)
            if not mass:
                raise ValueError("infeasible move")
            stats[key] = ([v / mass for v in raw], mass)
        prior, mass = stats[key]
        target = board[j]
        fight = [0.0] * 5
        if target:
            for r, prob in enumerate(prior, 1):
                fight[combat(r, target)] += prob
        b = after(list(board), i, j)
        defenders = [b[a] for a, z in moves(b, 0) if z == j] if j not in CAMPS else []
        rows.append(
            x
            + prior
            + [
                log(mass) / 8,
                mass,
                src_count[i] / 16,
                target_count[j] / 8,
                tok // 5 / 5,
                abs(tok % 5 - 2) / 2,
                steps[j] > 0,
                min(steps[j], 8) / 8,
                min(kills[j], 4) / 4,
                target in (7, 8, 9),
                target == 9,
                *fight[1:],
                len(defenders) / 6,
                10 in defenders,
                max(defenders, default=0) / 10,
                board.index(12) in (j - 1, j + 1) and j in home,
                sum(prior[6:9]),
            ]
        )
    x = torch.tensor(rows, dtype=torch.float32)
    if x.shape != (len(acts), WIDTH) or not torch.isfinite(x).all():
        raise ValueError("invalid observation")
    return tuple(acts), x


MODES = ("basic", "local", "context")


def priors(x):
    return x[:, reaction.WIDTH : reaction.WIDTH + 10]


def pool(z, group, n):
    # Only actions of this observer in this position. Compact using occupied
    # candidate groups rather than averaging over padded or infeasible moves.
    sums = z.new_zeros((n, z.size(1))).index_add_(0, group, z)
    sizes = torch.bincount(group, minlength=n).clamp_min(1)
    return (sums / sizes[:, None])[group]


class Rival(torch.nn.Module):
    """Each reply competes with alternatives from both of its endpoints."""

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("invalid rival model")
        self.mode = mode
        if mode == "basic":
            self.basic = reaction.Reaction()
        else:
            self.embed = torch.nn.Sequential(
                torch.nn.Linear(WIDTH, 48), torch.nn.SiLU()
            )
            self.head = torch.nn.Sequential(
                torch.nn.Linear(192 if mode == "context" else 48, 32),
                torch.nn.SiLU(),
                torch.nn.Linear(32, 11),
            )

    def forward(self, x, endpoints, group, n):
        prior = priors(x).log()
        if self.mode == "basic":
            return self.basic(x[:, : reaction.WIDTH]), prior
        z = self.embed(x)
        if self.mode == "context":
            src, dst = (endpoints.long() + 60 * group[:, None]).unbind(1)
            z = torch.cat(
                (z, pool(z, src, n * 60), pool(z, dst, n * 60), pool(z, group, n)), 1
            )
        out = self.head(z)
        r = prior + out[:, 1:]
        # The joint mass of a move is the sum over feasible ranks.
        return out[:, 0] + r.logsumexp(-1), r


@torch.no_grad()
def predict(model, actions, x):
    if not actions:
        raise ValueError("no possible responses")
    scores, rank = model(
        x, torch.tensor(actions), torch.zeros(len(actions), dtype=torch.long), 1
    )
    return scores.softmax(0)[:, None] * rank.softmax(-1)


def load(folder, mode):
    model = Rival(mode)
    model.load_state_dict(
        torch.load(folder / f"rival-{mode}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()
