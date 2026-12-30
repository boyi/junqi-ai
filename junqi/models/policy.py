"""Separate actor and critic. Neither receives the referee's full state."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from junqi.envs.game import CAMPS, BASES, View
from junqi.models.informed import PRIOR, assess
from junqi.models.tactics import INITIAL, features


class Inputs(NamedTuple):
    state: torch.Tensor
    actions: torch.Tensor
    mask: torch.Tensor
    history: torch.Tensor
    tactics: torch.Tensor

    def select(self, idx):
        return Inputs(*(x[idx] for x in self))

    def on(self, device):
        return Inputs(*(x.to(device) for x in self))


def encode(views: list[View], history=False, pad=0, tactical=False, informed=False) -> Inputs:
    n = len(views)
    width = max(len(v.actions) for v in views) + pad
    actions = np.zeros((n, width, 2), dtype=np.int64)
    valid = np.zeros((n, width), dtype=bool)
    length = max(len(v.history) for v in views) + 1 if history else 0
    events = np.zeros((n, length, 7), dtype=np.int64)
    features_count = len(PRIOR) if informed else len(INITIAL) if tactical else 0
    extra = np.zeros((n, width, features_count), dtype=np.float32)
    for i, v in enumerate(views):
        count = len(v.actions)
        if not count:
            raise ValueError("terminal position has no policy")
        actions[i, :count] = v.actions
        valid[i, :count] = True
        if informed:
            extra[i, :count], valid[i, :count] = assess(v)
        elif tactical:
            extra[i, :count] = features(v)
        if history and v.history:
            # Reserve the first token for the empty prefix.
            events[i, 1 : len(v.history) + 1] = v.history
            events[i, 1 : len(v.history) + 1] += 1
    states = np.asarray([v.board + v.moved + (v.quiet,) for v in views], dtype=np.int64)
    states[states == -13] = 13
    states[states == -12] = 14
    return Inputs(*(torch.from_numpy(x) for x in (states, actions, valid, events, extra)))


def terrain():
    return torch.tensor(
        [
            [
                i // 5 / 11,
                i % 5 / 4,
                i in CAMPS,
                i in BASES,
                i // 5 in (1, 5, 6, 10) or (5 <= i < 55 and i % 5 in (0, 4)),
            ]
            for i in range(60)
        ],
        dtype=torch.float32,
    )


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.fields = nn.ModuleList(nn.Embedding(n, 16) for n in (3, 61, 61, 6, 14, 61, 61))
        self.pos = nn.Embedding(3501, 16)
        self.layer = nn.TransformerEncoderLayer(16, 2, 32, dropout=0, batch_first=True)

    def forward(self, events):
        n, length, _ = events.shape
        positions = torch.arange(length, device=events.device)
        x = self.pos(positions) + sum(layer(events[..., i]) for i, layer in enumerate(self.fields))
        mask = positions[None, :] > positions[:, None]
        x = self.layer(x, src_mask=mask)
        last = (events[..., 0] > 0).sum(dim=1)
        return x[torch.arange(n, device=x.device), last]


class Encoder(nn.Module):
    def __init__(self, history=False):
        super().__init__()
        self.rank = nn.Embedding(15, 6)
        self.register_buffer("terrain", terrain())
        self.history = History() if history else None
        self.mlp = nn.Sequential(
            nn.Linear(421 + 16 * history, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh()
        )

    def forward(self, data):
        state = data.state
        pieces = torch.cat((self.rank(state[:, :60]), state[:, 60:120, None].float()), -1)
        fields = [pieces.flatten(1), state[:, -1:].float() / 70]
        if self.history:
            fields.append(self.history(data.history))
        return self.mlp(torch.cat(fields, dim=1)), pieces


class Actor(nn.Module):
    def __init__(self, history=False, tactical=False, informed=False):
        super().__init__()
        self.encoder = Encoder(history)
        self.informed = informed
        prior = PRIOR if informed else INITIAL
        self.prior = (
            nn.Parameter(torch.tensor(list(prior.values()))) if tactical or informed else None
        )
        self.head = nn.Sequential(
            nn.Linear(48 + 24, 48), nn.Tanh(), nn.Linear(48, 24), nn.Tanh(), nn.Linear(24, 1)
        )

    def forward(self, data):
        context, pieces = self.encoder(data)
        n, width, _ = data.actions.shape
        indices = torch.arange(n, device=pieces.device)[:, None, None]
        ends = torch.cat((pieces[indices, data.actions], self.encoder.terrain[data.actions]), -1)
        x = torch.cat((context[:, None, :].expand(-1, width, -1), ends.flatten(2)), -1)
        scores = self.head(x).squeeze(-1)
        if self.prior is not None:
            scores = scores + data.tactics @ self.prior
        return scores.masked_fill(~data.mask, -torch.inf)


class Critic(nn.Module):
    def __init__(self, history=False):
        super().__init__()
        self.encoder = Encoder(history)
        self.head = nn.Linear(48, 1)

    def forward(self, data):
        return self.head(self.encoder(data)[0]).squeeze(-1)


class ProbeNet(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, outputs))

    def forward(self, data):
        return self.net(data.state).squeeze(-1)


def networks(kind):
    if kind == "probe":
        return ProbeNet(2), ProbeNet(1)
    if kind not in ("mlp", "history", "tactical", "informed"):
        raise ValueError(kind)
    return Actor(kind == "history", kind == "tactical", kind == "informed"), Critic(
        kind == "history"
    )


def load_actor(path, device="cpu"):
    # Strategy manifests pin the tensors they reuse. Load the bytes we checked.
    if isinstance(path, (str, Path)) and Path(path).suffix == ".json":
        manifest = Path(path)
        spec = json.loads(manifest.read_text())
        kind = spec.get("kind")
        intercept = kind in ("intercept", "coverage", "joint")
        base = "tactic010.pt" if intercept else "guarded.pt"
        if (
            kind not in ("defended", "clearance", "endgame", "intercept", "coverage", "joint")
            or spec.get("weights") != base
        ):
            raise ValueError("unsupported policy manifest")
        data = manifest.with_name(spec["weights"]).read_bytes()
        if sha256(data).hexdigest() != spec.get("sha256"):
            raise ValueError("wrong base weights for policy")
        payload = torch.load(BytesIO(data), map_location=device, weights_only=True)
        if payload["kind"] != ("endgame" if intercept else "guarded"):
            raise ValueError("unexpected base policy")
        if intercept:
            payload["intercept"] = True
            payload["coverage"] = kind in ("coverage", "joint")
            if kind == "joint":
                payload["joint"] = spec["joint"]
        else:
            payload["kind"] = kind
    else:
        payload = torch.load(path, map_location=device, weights_only=True)
    search = payload["kind"] in ("search", "guarded", "defended", "clearance", "endgame")
    actor = networks("informed" if search else payload["kind"])[0].to(device)
    actor.load_state_dict(payload["actor"])
    if "paired088" in payload:
        from junqi.search.paired_plan import PairedSearch

        actor.search = PairedSearch(payload)
    elif "camp087" in payload:
        from junqi.search.camp_plan import CampSearch

        actor.search = CampSearch(payload)
    elif "matched086" in payload:
        from junqi.search.matched_plan import MatchedSearch

        actor.search = MatchedSearch(payload)
    elif "intent085" in payload:
        from junqi.search.intent_plan import IntentSearch

        actor.search = IntentSearch(payload)
    elif "clearance084" in payload:
        from junqi.search.clearance_plan import ClearanceSearch

        actor.search = ClearanceSearch(payload)
    elif "reaction083" in payload:
        from junqi.search.timing import TimingSearch

        actor.search = TimingSearch(payload)
    elif "support082" in payload:
        from junqi.search.support import SupportSearch

        actor.search = SupportSearch(payload)
    elif "mine_risk081" in payload:
        from junqi.search.mine_choice import MineSearch

        actor.search = MineSearch(payload)
    elif search:
        from junqi.search.tree import Search

        actor.search = Search(payload)
    return actor.eval()
