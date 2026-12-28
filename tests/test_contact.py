"""No future actions or referee identities in the contact features."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.envs.game import BOARD, RULES, Memory, deal, private_setup
from junqi.models.contact import LIMIT, WIDTH, Contact, encode, quotas, restore
from junqi.models.informed import COUNTS
from junqi.search import contact
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.training.storage import append
from scripts import fit_contact
from scripts.safe_replay import alternate


def view():
    b = deal(Random(32), "train", "advanced", "screen")
    return Memory(private_setup(b, 0), 0, 0).decision()


def test_supported_logits_and_finite_stock():
    v = view()
    ev = Evidence(v.history)
    rows = [[1 / 12] * 12] * 25
    x = torch.tensor(encode(v, ev, rows), dtype=torch.float32)
    assert x.shape == (len(ORIGINS), WIDTH)
    net = restore(Contact().state_dict())
    p = net(x)
    assert (p[x[..., -24:-12] == 0] == 0).all()
    assert torch.isfinite(p).all()
    q = quotas(p, 80)
    assert torch.allclose(q.sum(0), torch.tensor(COUNTS[1:]).float(), atol=1e-4)
    assert torch.allclose(q.sum(-1), torch.ones(25))
    for _, other in alternate(v, Random(13)):
        assert other == v
        assert torch.equal(
            torch.tensor(encode(other, Evidence(other.history), rows)), x
        )
    for bad in [
        None,
        {},
        dict(net.state_dict(), power=torch.ones(11)),
        dict(net.state_dict(), power=torch.full((12,), float("nan"))),
    ]:
        with pytest.raises(ValueError):
            restore(bad)


def test_no_future_action_or_label_as_input(monkeypatch, tmp_path):
    from junqi._engine import Game

    class Base:
        @staticmethod
        def distribution(*args):
            return torch.full((25, 12), 1 / 12)

    monkeypatch.setattr(
        fit_contact, "actor", SimpleNamespace(search=Base()), raising=False
    )
    v = view()
    a, b = list(alternate(v, Random(5)))[:2]
    samples = []
    for k, (board, obs) in enumerate((a, b)):
        env = Game(board, 0)
        r = {
            "rules": RULES,
            "board": BOARD,
            "initial": board,
            "first": 0,
            "events": [env.step(obs.actions[k])],
        }
        x, y, _ = fit_contact.examples(r)
        assert y.tolist() == [[-board[t] - 1 for t in ORIGINS]]
        samples.append((x, y))
    assert (samples[0][0] == samples[1][0]).all()
    assert (samples[0][1] != samples[1][1]).any()
    path = tmp_path / "games.jsonl"
    b = deal(Random(32), "train")
    append(path, [{"initial": b}, {"initial": [-x for x in b[::-1]]}])
    for allowed in ([8], range(8)):
        with pytest.raises(ValueError, match="partition"):
            list(fit_contact.jobs(path, allowed, set()))


def test_require_material_and_two_votes(monkeypatch):
    v = view()
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    dist = [0.8, 0.2] + [0.0] * (len(v.actions) - 2)
    rows = [[1 / 12] * 12] * 25
    actor = SimpleNamespace(
        search=SimpleNamespace(
            material=(), protect_contact=False, contact=restore(Contact().state_dict())
        )
    )
    assert contact.pair(SimpleNamespace(history=(None,) * LIMIT), guard, dist) is None
    guard.danger = {52}
    assert contact.pair(v, guard, dist) is None
    monkeypatch.setattr(contact, "pair", lambda *a: v.actions[:2])
    for gains, votes, accept in [
        ((1, 1), [], False),
        ((2, 1), [], False),
        ((0, 1), [None], False),
        ((0, 1), [0.1, -0.1], False),
        ((0, 1), [0.2, None], False),
        ((0, 1), [0.1, 0.01], True),
    ]:
        monkeypatch.setattr(contact, "material", lambda *a, g=gains: g)
        calls = []

        def compare(*args, calls=calls, votes=votes):
            calls.append(args[-1])
            return votes[len(calls) - 1]

        monkeypatch.setattr(contact, "compare", compare)
        result = contact.reconsider(actor, v, ev, guard, rows, dist)
        assert calls == ["contact", "contact-check"][: len(votes)]
        assert result[:2] == ([0.2, 0.8] if accept else [0.8, 0.2])
        assert dist[:2] == [0.8, 0.2]


def test_same_contact_for_bomb_and_nonbomb_across_seats():
    import json
    from pathlib import Path

    from junqi.agents.inference import probabilities
    from junqi.envs.game import reconstruct
    from junqi.models.policy import load_actor
    from junqi.search.balanced import assignments
    from junqi.search.sampling import opening
    from junqi.search.tree import Simulation
    from scripts.teach_probe import best

    case = json.loads(Path(__file__).with_name("contact_case.json").read_text())
    own = [0] * 30 + case["own"]
    events = case["events"]
    mirror = [
        [1 - p, 59 - i, 59 - j, k, 59 - b if b >= 0 else b, 59 - a if a >= 0 else a]
        for p, i, j, k, a, b in events
    ]
    v = reconstruct(own, 0, 0, events)
    assert v == reconstruct(own[::-1], 1, 1, mirror)
    assert v.board[36] == 9 and v.board[35] == 8 and v.board[30] == -13
    ev = Evidence(v.history)
    rows = [[1 / 12] * 12] * 25
    reconstructions = {}
    for ranks in assignments(v, ev, rows, tag="opening-contact", count=128):
        b = opening(v)
        for cell, rank in zip(ORIGINS, ranks, strict=True):
            b[cell] = -rank
        alternate = Simulation(b, v.history).decision()
        assert alternate == v
        reconstructions[ranks[ORIGINS.index(ev.at[30])] == 10] = alternate
        if len(reconstructions) == 2:
            break
    assert len(reconstructions) == 2
    d = Path(__file__).parents[1] / "experiments"
    if not all((d / p).exists() for p in ["047.pt", "048.pt"]):
        pytest.skip("optional 047 and 048 weights")
    old, new = map(load_actor, [d / "047.pt", d / "048.pt"])
    assert best(v, probabilities(old, v)) == (36, 30)
    expected = probabilities(new, v)
    assert best(v, expected) == (35, 30)
    for other in reconstructions.values():
        assert probabilities(new, other) == expected


def test_contact_load_requires_outcome_and_material(tmp_path):
    from pathlib import Path

    from scripts.build_verified import build

    w = Path(__file__).parents[1] / "junqi/web/tactic016.pt"
    if not w.exists():
        pytest.skip("optional 016 weights")
    with pytest.raises(ValueError, match="requires 047"):
        build(w, tmp_path / "bad.pt", contact=tmp_path / "missing.pt")

    with pytest.raises(ValueError, match="requires 048"):
        build(w, tmp_path / "bad.pt", protect_contact=True)


def test_bomb_must_reach_a_surviving_senior(monkeypatch):
    b = [0] * 60
    b[35], b[30], b[20] = 9, -3, -10
    attack = (35, 30)
    snap = b.copy()
    assert contact.exposed(b, attack) and b == snap
    for square, rank in [(25, -2), (35, 6), (30, -10), (30, -11), (30, -9)]:
        other = b.copy()
        other[square] = rank
        assert not contact.exposed(other, attack)
    # The two estimators must both see a strict increase.
    clear = b.copy()
    clear[20] = -2
    actions = ((35, 36), attack)
    v = SimpleNamespace(board=b)
    monkeypatch.setattr(contact, "sample", lambda v, ev, w, **kw: [w])
    assert contact.risk_increases(v, None, b, b, actions)
    for x, y in [(clear, b), (b, clear), (clear, clear)]:
        assert not contact.risk_increases(v, None, x, y, actions)
    assert not contact.risk_increases(v, None, b, b, actions[::-1])


def test_protected_reply_restores_move_from_public_prefix():
    import json
    from pathlib import Path

    from junqi.envs.game import reconstruct
    from junqi.models.policy import load_actor
    from scripts.safe_replay import invariant
    from scripts.teach_probe import best

    case = json.loads(Path(__file__).with_name("bomb_reply.json").read_text())
    v = reconstruct([0] * 30 + case["own"], 0, 1, case["events"])
    assert v.board[40] == 8 and v.board[25] == -13
    d = Path(__file__).parents[1] / "experiments"
    files = [d / f"{name}.pt" for name in ("047", "048", "048R")]
    if not all(f.exists() for f in files):
        pytest.skip("optional contact weights")
    for f, move in zip(files, [(36, 32), (40, 25), (36, 32)], strict=True):
        assert best(v, invariant(load_actor(f), v, Random(3551))) == move
