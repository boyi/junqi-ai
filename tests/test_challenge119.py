"""Independent trial with a pinned model and private replay from each seat."""

import json
from random import Random
from types import SimpleNamespace

import pytest
import torch
from junqi._engine import Game

from deploy.duel_link import linked119
from junqi import challenge119 as duel
from junqi import challenge140
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.choice_belief import distribution
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.web.service import Service
from scripts.breakthrough_audit import cases

ROOT = duel.ROOT
FIXTURES = ROOT / "tests/choice_views.json"
LOCAL = pytest.mark.skipif(
    not all((ROOT / key).is_file() for key in duel.FILES),
    reason="optional 061 and 119 checkpoints",
)


def test_manifest_fails_closed_before_player_setup(tmp_path, monkeypatch):
    for name in duel.FILES:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"invalid")
    key = "configs/challenge119.json"
    (tmp_path / key).write_bytes((ROOT / key).read_bytes())
    monkeypatch.setattr(
        duel, "ChoicePlayer", lambda *_a, **_kw: pytest.fail("unexpected load")
    )
    with pytest.raises(ValueError, match="weights"):
        duel.load(tmp_path)


def test_invitation_keeps_other_entries():
    page = (ROOT / "junqi/web/index.html").read_text()
    home = '  </style><a href="./duel.html"></a><a href="./duel-114.html"></a><button id="begin"></button>      <div id="board"></div>'
    new = linked119(home, page)
    for slug in ("duel", "duel-114", "duel-119"):
        assert new.count(f'href="./{slug}.html"') == 1
    with pytest.raises(ValueError):
        linked119(new, page)
    with pytest.raises(ValueError):
        linked119(home, page.replace("./119/api", "./114/api"))


def test_verifier_uses_only_past_public_events_and_rejects_rotated_disagreement():
    event = (1, 17, 22, 3, 58, -1)
    reverse = duel.reverse(event)
    assert reverse == (0, 42, 37, 3, -1, 1)
    assert duel.reverse(reverse) == event
    initial = [-7] * 30 + [2] * 30
    rec = {
        "initial": initial,
        "side": 1,
        "first": 1,
        "events": [event, (0, 30, 25, 0, -1, -1), (1, 9, 8, 0, -1, -1)],
    }
    seen = []

    def step(own, side, first, events, pending):
        seen.append((own, side, first, events, pending))
        return rotate((30, 25), side), None

    assert duel.verifier(SimpleNamespace(step=step))(rec) == {
        "verified_games": 1,
        "verified_ai_moves": 1,
    }
    assert seen == [
        ([0] * 30 + [2] * 30, 0, 1, (event,), None),
        ([2] * 30 + [0] * 30, 1, 0, (reverse,), None),
    ]
    with pytest.raises(ValueError, match="both seats"):
        duel.verifier(SimpleNamespace(step=lambda *_: ((30, 25), None)))(rec)


@pytest.fixture(scope="module")
def trial():
    torch.set_num_threads(1)
    return duel.load()


@LOCAL
def test_masked_engineer_decision_on_two_different_hidden_targets(
    trial, tmp_path, monkeypatch
):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    service = Service(trials={duel.TAG: trial})
    catalog = service.catalog()
    assert catalog["models"] == [duel.TAG] and not catalog["logs"]
    with pytest.raises(ValueError):
        service.handle({"op": "new", "model": "TACTIC-114", "side": 0, "first": 1})
    v, _ = list(cases(FIXTURES))[1]
    events = json.loads(FIXTURES.read_text())[1]["events"]
    evidence = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(evidence, (torch.ones(25, 12) / 12).tolist())
    q = distribution(trial[1].player.nets, v.history)
    boards = complete(v, sampler, q.tolist(), seed=11977, count=8)
    for mine in (True, False):
        b = next(b for b in boards if (b[5] == -11) == mine)
        for ai in (0, 1):
            first = events[0][0] ^ ai
            initial = [-x for x in b[::-1]] if ai else b
            token = service.handle(
                {"op": "new", "model": duel.TAG, "side": 1 - ai, "first": first}
            )["token"]
            m = service.matches[token]
            m.setup = False
            m.initial = initial
            m.game = Game(initial, first)
            m.memories = [Memory(private_setup(initial, p), p, first) for p in (0, 1)]
            for event in events:
                m.move(rotate(event[1:3], ai))
            assert m.memories[ai].decision() == v
            state = service.handle({"op": "show", "token": token, "reveal": True})
            assert tuple(state["events"][-1][1:3]) == rotate((33, 5), ai)
            assert "opening" not in state and all(
                x >= 0 or x in (-12, -13) for x in state["cells"]
            )
            assert service.handle({"op": "show", "token": token}) == state
    assert not list(tmp_path.iterdir())


@LOCAL
@pytest.mark.parametrize("version", [duel, challenge140])
def test_verified_summary_filters_guests_and_tracks_incomplete_legs(
    version, tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    trial = version.load()
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    monkeypatch.setattr("junqi.web.service.SystemRandom", lambda: Random(215))
    service = Service(trials={version.TAG: trial})
    service.catalog()
    rng = Random(115)
    count = 0
    for side, uid in [(0, None), (0, "a"), (1, "a"), (0, "b")]:
        tok = service.handle(
            {"op": "new", "model": version.TAG, "side": side, "first": 0}
        )["token"]
        kw = {"volunteer": True, "participant": uid * 32} if uid else {}
        state = service.handle(dict(op="begin", token=tok, **kw))
        if uid == "b":
            break
        while not state["result"]:
            assert "opening" not in state
            state = service.handle(
                {"op": "move", "token": tok, "action": rng.choice(state["legal"])}
            )
        assert -13 in state["opening"]
        assert (
            -13
            not in service.handle({"op": "show", "token": tok, "reveal": True})[
                "opening"
            ]
        )
        if uid is None:
            assert not list(tmp_path.iterdir())
        else:
            count += sum(e[0] != side for e in state["events"])
    stats = version.report(trial[1])
    assert stats["completed"] == stats["audit"]["verified_games"] == 2
    assert stats["audit"]["verified_ai_moves"] == count
    assert stats["matched_browsers"] == stats["unfinished"] == 1
    assert stats["started"] == 3 and stats["browsers"] == 2
    assert stats["balanced_score"] == stats["matched_score"] / 2
    assert "a" * 32 not in json.dumps(stats)
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in tmp_path.iterdir())
