import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import reconstruct
from junqi.models.camp_value import (
    WIDTH,
    Output,
    ReplyValue,
    estimate,
    feasible,
    inputs,
    restore,
)
from junqi.models.policy import load_actor
from junqi.search.camp_plan import Choice, keep_cycle
from junqi.search.camp_reply import BRANCH, PLAN, Tree, event_key
from junqi.web.service import Service
from scripts.challenge_routes import totals as human_totals
from scripts.challenge_routes import trials
from scripts.mine_flip import worlds
from scripts.safe_replay import invariant
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1] / "experiments"


def branch(*names):
    return tuple(float(k in names) for k in BRANCH)


def test_future_commander_reveal_never_uses_flag_square():
    e = (1, 17, 11, 3, -1, -1)
    assert event_key(e) == e
    assert event_key((*e[:-1], 1)) == event_key((*e[:-1], 3)) == (1, 17, 11, -1, -1, -1)


def test_possible_public_continuations():
    base = ["probe_available", "old_available"]
    rows = [branch(), branch("probe_available"), branch(*base), branch("new_flag")]
    rows.extend(
        branch(*base, "has_reply_search", action)
        for action in ["search_probe", "search_old", "search_capture"]
    )
    assert feasible(torch.tensor(rows)).int().tolist() == [
        [1, 0, 0, 0],
        [0, 1, 0, 1],
        [0, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def test_permutation_and_padding_preserve_phase_and_value():
    base = (0.0,) * WIDTH
    a = (0.25, branch())
    b = (0.75, branch("probe_available"))
    data = inputs([(base, [a, b]), (base, [b, a]), (base, [(1.0, branch())])])
    mass, phase, points = estimate([ReplyValue(), ReplyValue()], data)
    torch.testing.assert_close(mass[0], mass[1].flip(0))
    torch.testing.assert_close(phase[0], phase[1])
    torch.testing.assert_close(points[0], points[1])
    assert mass[2].tolist() == [1, 0]
    assert phase[2].tolist() == [1, 0, 0, 0]
    assert phase[:, 2].sum() == 0
    torch.testing.assert_close(phase.sum(1), torch.ones(3))
    with pytest.raises(ValueError):
        inputs([(base, [a])])


def test_marginal_uses_each_members_joint_response():
    def member(i):
        def predict(_):
            replies = torch.tensor([[0.75, 0.25]]).roll(i, 1)
            phase = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]).roll(i, 2)
            return Output(
                replies.log(), phase.log(), torch.tensor([[[1.0, -1.0], [0.0, 1.0]]])
            )

        return predict

    mass, phase, points = estimate([member(0), member(1)], None)
    torch.testing.assert_close(mass, torch.tensor([[0.5, 0.5]]))
    torch.testing.assert_close(phase, torch.tensor([[0.75, 0.25]]))
    torch.testing.assert_close(points, torch.tensor([[1.0, -0.25]]))


def test_rejects_incomplete_or_broken_ensemble():
    state = ReplyValue().state_dict()
    with pytest.raises(ValueError):
        restore([state] * 3)
    state["scale"][0] = 0
    with pytest.raises(ValueError):
        restore([state] * 4)


def test_require_a_contest_or_unanimous_veto():
    def tree(*flags):
        return Tree(tuple(float(k in flags) for k in PLAN), ())

    d = Choice(
        tree("contestable", "old_camp"),
        (),
        (0, 0.1, 0.9, 0),
        (0.02, -0.5, -0.1, -0.1),
        0.4,
    )
    assert d.reason() == "camp"
    assert d.reason("087V") is None
    assert d.reason("087G") is None
    for plan in [tree("contestable"), tree("old_camp")]:
        assert replace(d, tree=plan).reason() is None
    same = replace(d, phases=(0, 0.5, 0.5, 0))
    assert same.reason() is None
    assert replace(same, gains=(0.0, -0.5, -0.1, -0.1)).reason() == "gain"
    with pytest.raises(ValueError):
        d.reason("typo")


def view(key):
    data = json.loads(
        Path(__file__)
        .with_name(f"matched_{key}.json" if isinstance(key, str) else "camp_cases.json")
        .read_text()
    )
    x = data if isinstance(key, str) else data[str(key)]
    assert (
        set(x) == {"first", "own", "events"}
        and len(x["own"]) == 30
        and min(x["own"]) >= 0
    )
    return reconstruct([0] * 30 + x["own"], 0, x["first"], x["events"])


def models():
    if not (ROOT / "087.pt").is_file():
        pytest.skip("requires frozen response weights")
    torch.set_num_threads(1)
    return (
        load_actor(ROOT / "087.pt"),
        load_actor(ROOT / "086.pt"),
        load_actor(ROOT / "061.pt"),
    )


@pytest.mark.parametrize(
    ("key", "reason"),
    [(65, None), (85, "gain"), (247, "camp"), (394, "camp"), (399, None)],
)
def test_review_and_policy_stable_under_hidden_replacement(key, reason):
    a, b, base = models()
    v = view(key)
    old = best(v, probabilities(base, v))
    before = best(v, probabilities(b, v))
    d = a.search.review(a, v, old, neural_prior(a, v))
    assert (d.action("086") or old) == before
    assert (d.action() or old) == (old if reason else before)
    if key == 399:
        assert d.choice is None and before == old
    else:
        assert old != before and d.choice.reason() == reason
        assert sum(d.choice.phases) == pytest.approx(1)
        assert sum(d.choice.replies) == pytest.approx(1)
        if key == 247:
            assert max(d.choice.gains) > 0
            assert d.action("087V") == before and d.action("087P") is None
    dist = probabilities(a, v)
    assert best(v, dist) == (d.action() or old)
    for _, u in worlds(v, d.parent.proposal.target, 8792):
        assert u == v
        assert a.search.review(a, u, old, neural_prior(a, u)) == d
        assert probabilities(a, u) == dist


@pytest.mark.parametrize(
    ("key", "old", "move"),
    [("shelter", (11, 5), (11, 17)), ("exit", (36, 35), (36, 35))],
)
def test_cycle_requires_an_established_shuttle_and_unique_safe_return(key, old, move):
    a, b, _ = models()
    v = view(key)
    assert best(v, probabilities(b, v)) == old
    assert keep_cycle(v, old) == move
    assert best(v, invariant(a, v, Random(871))) == move
    frozen = a.search.refine(a, v, neural_prior(a, v), allow_rescue=False)
    assert best(v, frozen) == old
    for q in (47, 69):
        assert keep_cycle(replace(v, quiet=q), old) == old


def test_requires_explicit_route_and_separate_consent(tmp_path, monkeypatch):
    models()
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    f = tmp_path / "TACTIC-087"
    f.mkdir()
    (f / "actor.pt").touch()
    (f / "replay.jsonl").write_text('{"events":[]}\n')
    assert "TACTIC-087" not in Service(tmp_path).catalog()["models"]
    assert "TACTIC-087" not in trials(ROOT, include_086=True)
    current = trials(ROOT, include_087=True)
    service = Service(trials=current)
    assert service.catalog()["models"][-1] == "TACTIC-087"
    for opted in (False, True, False):
        token = service.handle(
            {"op": "new", "model": "TACTIC-087", "first": 0, "side": 1}
        )["token"]
        state = service.handle(
            {"op": "begin", "token": token, "volunteer": opted, "participant": "0" * 32}
        )
        assert "initial" not in state and "opening" not in state
        assert all(x >= 0 or x in (-13, -12) for x in state["cells"])
    row = list(human_totals(current))[-1]
    assert (row["started"], row["completed"]) == (1, 0)
    assert not service.catalog()["logs"]
