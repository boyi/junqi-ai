"""Learn rank odds from public piece tracks and distil public tactical decisions."""

from pathlib import Path
import argparse
import torch
from torch import nn
from torch.nn import functional as F

from junqi.agents.inference import probabilities
from junqi.envs.game import bucket, replay
from junqi.search.evidence import Evidence, ORIGINS
from junqi.training.branches import decision
from junqi.training.storage import records, save
from scripts.scale_eval import Proof, read


class Track(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Embedding(61, 12)
        self.net = nn.Sequential(nn.Linear(38, 48), nn.ReLU(), nn.Linear(48, 12))

    def forward(self, x):
        parts = [self.cell(x[..., 0]), self.cell(x[..., 1]), x[..., 2:].float()]
        return self.net(torch.cat(parts, -1)).masked_fill(x[..., 4:] == 0, -torch.inf)


def action_features(v, e):
    features = []
    for i, j in v.actions:
        token = e.at.get(j)
        opts = e.options[token] if token is not None else set()
        features.append(
            [
                v.board[i] / 10,
                v.board[i] == 10,
                v.board[i] == 1,
                i // 5 / 11,
                j // 5 / 11,
                v.board[j] < 0,
                j in (1, 3),
                j in (56, 58),
                v.moved[j],
                v.quiet / 70,
                e.steps.get(token, 0) / 10,
                e.kills.get(token, 0) / 4,
                len(opts) / 12,
                12 in opts,
                11 in opts,
                9 in opts,
            ]
        )
    return features


def student():
    return nn.Sequential(nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 1))


def train(base, games, out, limit=1024):
    torch.manual_seed(428004)
    torch.set_num_threads(1)
    actor, _, _ = read(base)
    teacher = Proof()
    rank, head = Track(), student()
    x, y, lessons = [], [], []
    for n, r in enumerate(records(games)):
        if n >= limit:
            break
        b = r["initial"]
        if max(bucket(b[30:]), bucket([-t for t in b[:30][::-1]])) >= 8:
            raise ValueError("training data required")
        replay(r)
        for k in range(n % 6, len(r["events"]), 6):
            v = decision(r, k)
            e = Evidence(v.history)
            prior = probabilities(actor, v)
            after = teacher.refine(actor, v, prior)
            changed = after != prior
            if changed or k % 7 == 0:
                lessons.append((action_features(v, e), prior, after.index(max(after)), changed))
            x.append(e.features())
            side = r["events"][k][0]
            y.append([abs(b[59 - i if side else i]) - 1 for i in ORIGINS])
    x, y = torch.tensor(x), torch.tensor(y)
    opt = torch.optim.AdamW(rank.parameters(), lr=0.005)
    for _ in range(8):
        for ids in torch.randperm(len(x)).split(128):
            logits = rank(x[ids])
            loss = F.cross_entropy(logits.flatten(0, 1), y[ids].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
    pad = nn.utils.rnn.pad_sequence
    feats = pad([torch.tensor(a) for a, _, _, _ in lessons], batch_first=True)
    scores = pad(
        [torch.tensor(p).clamp_min(1e-5).log() for _, p, _, _ in lessons],
        batch_first=True,
        padding_value=-torch.inf,
    )
    labels = torch.tensor([i for _, _, i, _ in lessons])
    weights = torch.tensor([10 if c else 1 for _, _, _, c in lessons])
    opt = torch.optim.AdamW(head.parameters(), lr=0.005)
    for _ in range(16):
        for ids in torch.randperm(len(feats)).split(128):
            delta = head(feats[ids]).squeeze(-1)
            loss = F.cross_entropy(scores[ids] + delta, labels[ids], reduction="none")
            opt.zero_grad()
            ((loss * weights[ids]).mean() + 0.03 * delta.square().mean()).backward()
            opt.step()
    print(len(x), len(lessons), int((weights > 1).sum()))
    save(out, dict(rank=rank.state_dict(), head=head.state_dict()))


class Reserve:
    def __init__(self, path, mode):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.rank, self.head = Track(), student()
        self.rank.load_state_dict(ck["rank"])
        self.head.load_state_dict(ck["head"])
        self.mode = mode

    @torch.no_grad()
    def refine(self, actor, v, prior):
        # Preserve any immediate win or urgent defence, including a necessary sacrifice.
        e = Evidence(v.history)
        p = torch.tensor(prior)
        delta = self.head(torch.tensor(action_features(v, e))).flatten().clamp(-2, 2)
        if self.mode == "reserve":
            delta.zero_()
        if self.mode != "student":
            odds = self.rank(torch.tensor(e.features())).softmax(-1)
            for k, (i, j) in enumerate(v.actions):
                if v.board[i] != 10 or not prior[k]:
                    continue
                if j in e.at:
                    row = odds[ORIGINS.index(e.at[j])]
                    delta[k] -= 2.5 * row[:5].sum() + 0.5 * row[5] - row[7:9].sum()
                elif len(v.history) < 20:
                    delta[k] -= 0.5
        scaled = p * delta.exp()
        scores = (scaled / scaled.sum()).tolist()
        return Proof().refine(actor, v, scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "games", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
