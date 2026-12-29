"""Learn the paired terminal gain from simulations and conditional loss proofs."""

import torch

from junqi.models.contrast import event, worlds
from junqi.search.evidence import Evidence
from junqi.search.pursuit import continue_games
from junqi.search.tree import Simulation, estimates

DRAWS = 16
WIDTH = 18


def vulnerable(cells, conditions, army):
    """Union of sufficient conditions, counting a simultaneous hit just once."""
    return any(-army[cells[x]] in ranks for x, ranks in conditions)


@torch.no_grad()
def features(actor, v, plan, prior):
    moves = plan["moves"]
    if len(set(moves)) != 2 or any(m not in v.actions for m in moves):
        raise ValueError("expected two distinct legal moves")
    cells = Evidence(v.history).at
    samples = []
    sims = []
    for src, b in worlds(actor.search, v, tag="shelter071", count=DRAWS):
        if src != len(samples) // DRAWS:
            raise ValueError("unexpected sample order")
        samples.append(vulnerable(cells, plan["conditions"], b))
        for m in moves:
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("inconsistent sampled army")
            s.move(m)
            sims.append(s)
    hits = torch.tensor(samples, dtype=torch.float32).reshape(2, DRAWS)
    rates = hits.mean(1)
    outcomes = []
    for k in range(2, 9):
        continue_games(actor.search.replies if k <= 3 else actor, sims)
        if k in (2, 4, 8):
            x = torch.tensor(list(estimates(actor.search, sims))).reshape(2, DRAWS, 2)
            outcomes.append(x)
    # Keep the observed effects separate from the loss that could be forced
    # if the adversary were to exploit a sufficient rank condition.
    x = torch.stack(outcomes)
    diff = x[..., 1] - x[..., 0]
    first, other = moves

    def captured(s):
        return event(s.prefix) in (1, 2)

    captures = torch.tensor([float(captured(s)) for s in sims]).reshape(-1, 2)
    flag = v.board.index(12)

    def dist(i):
        return (abs(i // 5 - flag // 5) + abs(i % 5 - flag % 5)) / 15

    p, q = (prior[v.actions.index(m)] for m in moves)
    return torch.tensor(
        [
            *rates.tolist(),
            *diff.mean((1, 2)).tolist(),
            diff[2, 0].mean(),
            diff[2, 1].mean(),
            (x[..., 0] * hits).mean(),
            (diff * hits).mean(),
            captures[:, 0].mean(),
            captures[:, 1].mean(),
            p,
            q,
            float(plan["depth"] == 3),
            float(v.board[first[1]] < 0),
            float(v.board[other[1]] < 0),
            dist(first[1]) - dist(other[1]),
            float(-12 in v.board),
        ],
        dtype=torch.float32,
    )


def fit(x, y, penalty):
    """Regularized least squares with an unpenalized intercept."""
    if x.shape != (len(y), WIDTH) or not len(y) or penalty <= 0:
        raise ValueError("invalid design matrix or regularization")
    x, y = x.double(), y.double()
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(0.1)
    z = (x - mean) / scale
    weight = (
        torch.linalg.solve(
            z.T @ z + penalty * torch.eye(WIDTH, dtype=z.dtype), z.T @ (y - y.mean())
        )
        / scale
    )
    return torch.cat((weight, (y.mean() - mean @ weight).view(1))).float()


def gain(x, weights):
    return (x @ weights[:-1] + weights[-1]).clamp(-1, 1)
