"""A learned public reply distribution and values conditional on each response."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from junqi.models.price import WIDTH as STATIC
from junqi.search.aftermath import WIDTH

TARGETS = ("score", "loss", "home", "away")
SEEDS = (16101, 16102)
MODES = ("static", "uniform", "reply", "guarded", "balance")


@dataclass
class Output:
    logits: torch.Tensor
    local: torch.Tensor
    static: torch.Tensor
    uniform: torch.Tensor
    reply: torch.Tensor


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(STATIC))
        self.register_buffer("scale", torch.ones(STATIC))
        self.direct = nn.Sequential(
            nn.Linear(STATIC, 48),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 4),
        )
        self.state = nn.Sequential(
            nn.Linear(STATIC, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 24)
        )
        self.embed = nn.Sequential(nn.Linear(WIDTH, 40), nn.SiLU(), nn.Linear(40, 24))
        self.choice = nn.Sequential(nn.SiLU(), nn.Linear(24, 1))
        self.conditional = nn.Sequential(
            nn.SiLU(), nn.Linear(24, 20), nn.SiLU(), nn.Linear(20, 4)
        )

    def forward(self, state, rows, group, mask):
        """Only sum over the possible responses to the same candidate."""
        s = ((state - self.center) / self.scale).clamp(-5, 5)
        z = self.embed(rows)
        raw = self.choice(z).squeeze(1)
        logits = raw.new_full(mask.shape, -torch.inf).masked_scatter(mask, raw)
        prob = logits.softmax(1)[mask]
        local = self.conditional(z + self.state(s)[group])
        q = local.sigmoid()
        total = q.new_zeros((len(state), 4))
        uniform = total.index_add(0, group, q) / mask.sum(1, keepdim=True)
        value = total.index_add(0, group, q * prob[:, None])
        return Output(logits, local, self.direct(s), uniform, value)


def load(folder):
    nets = []
    for seed in SEEDS:
        net = Net()
        net.load_state_dict(
            torch.load(
                Path(folder) / f"{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        if (
            not all(torch.isfinite(t).all() for t in net.state_dict().values())
            or (net.scale <= 0).any()
        ):
            raise ValueError("invalid reply weights")
        nets.append(net.eval())
    return nets


@torch.no_grad()
def estimate(nets, x):
    if not nets or any(n.training for n in nets):
        raise ValueError("expected frozen networks")
    n = len(x.actions)
    if x.rows.shape != (n, WIDTH) or len(x.state) != STATIC or len(set(x.actions)) != n:
        raise ValueError("invalid response set")
    if not n:
        return {k: [1.0, 0.0, 0.0, 0.0] for k in ("static", "uniform", "reply")} | {
            "prob": []
        }
    mask = torch.ones((1, n), dtype=torch.bool)
    group = torch.zeros(n, dtype=torch.long)
    fields = []
    for net in nets:
        out = net(torch.tensor([x.state], dtype=torch.float32), x.rows, group, mask)
        fields.append(
            torch.cat(
                (out.static.sigmoid(), out.uniform, out.reply, out.logits.softmax(1)), 1
            )[0]
        )
    y = torch.stack(fields).mean(0)
    if not torch.isfinite(y).all():
        raise ValueError("non-finite forecast")
    return dict(
        zip(
            ("static", "uniform", "reply", "prob"),
            [v.tolist() for v in y.split([4, 4, 4, n])],
            strict=True,
        )
    )


def select(pair, mode):
    if mode not in MODES:
        raise ValueError("bad reply mode")
    field = mode if mode in ("static", "uniform") else "reply"
    a, b = pair
    score, loss, home, away = [y - x for x, y in zip(a[field], b[field], strict=True)]
    if mode == "guarded":
        return score >= -0.03 and loss <= -0.10 and home <= 0.05 and away >= -0.05
    if mode == "balance":
        return score + 0.1 * (away - home - loss) > 0
    return score > 0
