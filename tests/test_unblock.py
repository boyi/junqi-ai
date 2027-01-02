"""A pinned rail guard, alternative enemy ranks, and private decision inputs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from junqi.search import advance140, mine_guard, rail_alarm, rail_intent, unblock
from junqi.search.evidence import Evidence
from junqi.search.sampling import opening
from scripts import mine_guard_audit as audit
from scripts import route_variants, unblock_audit, unblock_scan

CASES = {tag: (v, old) for tag, v, old in unblock_audit.fixtures()}


@pytest.mark.parametrize(
    "tag,move,counts",
    [
        ("151b-15", (40, 25), (8, 20, 63, 4273)),
        ("152-128", (41, 36), (9, 30, 65, 5242)),
    ],
)
def test_exit_opens_a_real_rail_attack_on_both_seats(tag, move, counts):
    v, old = CASES[tag]
    gate = v.board.index(12) - 5
    x = v.history[-1][2]
    assert not rail_alarm.reaches(v.board, x, gate)
    assert not mine_guard.options(v, old)
    assert unblock.vacates(v, old)
    r = audit.verify(v, old, move, options=unblock.choices)
    assert old[0] in r["path"][1:-1]
    assert tuple(r[k] for k in ("ranks", "lines", "first", "second")) == counts
    assert audit.defend(audit.ck.position(v), old, 2) is None
    h = route_variants.public(v)
    g = {
        "group": "example",
        "board": opening(v),
        "game": 1,
        "side": 0,
        "first": h[0][0],
        "events": h + [[0, *old, 0, -1, -1]],
        "score": 0,
    }
    assert len(h) in unblock_scan.screen(g)["opportunities"]


def test_every_early_stop_agrees_with_all_remaining_votes():
    n = rail_intent.COUNT
    for prior in (0, 0.004, 0.03, 1 / 12, 0.2, 1):
        for done in range(n + 1):
            for a in range(done + 1):
                for b in range(done + 1):
                    x = unblock.Votes(prior, a, b, done)
                    pending = range(n - done + 1)
                    answers = {
                        x.accepts(a + i, b + j) for i in pending for j in pending
                    }
                    assert x.decision() == (
                        answers.pop() if len(answers) == 1 else None
                    )


def test_never_accept_unmasked_knowledge_or_an_unproved_defence(monkeypatch):
    v, m = CASES["151b-15"]
    with pytest.raises(ValueError, match="illegal"):
        unblock.choices(v, (0, 0))
    b = list(v.board)
    b[v.history[-1][2]] = -1
    with pytest.raises(ValueError, match="unmasked"):
        unblock.choices(replace(v, board=tuple(b)), m)
    with pytest.raises(ValueError, match="surviving"):
        unblock.read(None, replace(v, history=()))
    assert not unblock.choices(replace(v, quiet=66), m)
    monkeypatch.setattr(mine_guard, "coverage_status", lambda *args: None)
    assert not unblock.choices(v, m)


def test_rank_certainty_skips_inference_and_impossibility_is_rejected(monkeypatch):
    v, _ = CASES["152-128"]
    token = Evidence(v.history).at[v.history[-1][2]]
    monkeypatch.setattr(unblock, "token_support", lambda ev: {token: {1}})
    assert unblock.read(None, v) == (True, None)
    monkeypatch.setattr(unblock, "token_support", lambda ev: {token: {2, 3}})
    with pytest.raises(ValueError, match="infeasible"):
        unblock.read(None, v)


def test_do_not_override_another_commitment_or_unpersuasive_evidence(monkeypatch):
    v, old = CASES["167-220"]
    h = route_variants.public(v)
    original = advance140.State()
    pending = advance140.State(base=object())
    player = unblock.Player(
        SimpleNamespace(
            base=SimpleNamespace(actor=None), step=lambda *args: (old, original)
        )
    )
    calls = []

    def reject(actor, v):
        calls.append(1)
        return False, None

    monkeypatch.setattr(unblock, "read", reject)
    args = opening(v), 0, h[0][0], h
    assert player.step(*args, pending) == (old, original)
    assert not calls
    assert player.step(*args) == (old, original)
    assert calls == [1]


def test_counterfactual_opponent_sees_only_its_sampled_ranks(monkeypatch):
    v, _ = CASES["151b-15"]
    visits = []

    def predict(actor, other):
        assert all(r >= 0 or r in (-12, -13) for r in other.board)
        assert len(other.history) + 1 == len(v.history)
        visits.append(other)
        return [1.0 / len(other.actions)] * len(other.actions)

    monkeypatch.setattr(unblock, "probabilities", predict)
    actor = SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *a: torch.ones((25, 12)))
    )
    _, votes = unblock.read(actor, v, full=True)
    assert votes.pairs == 8 and len(visits) == 16
    assert all(a != b for a, b in zip(visits[::2], visits[1::2], strict=True))


def test_detect_missing_layout_or_reordered_sides_before_scoring():
    rows = [{"key": k, "base": 0.5} for k in unblock_scan.keys("fresh")]
    assert len(rows) == 192
    unblock_scan.validate(rows, "fresh")
    with pytest.raises(ValueError, match="misaligned"):
        unblock_scan.validate(rows[4:], "fresh")
    with pytest.raises(ValueError, match="misaligned"):
        unblock_scan.validate(rows, "rival")
    rows[0]["opportunities"] = [1]
    with pytest.raises(ValueError, match="missing screened"):
        unblock_scan.validate(rows, "fresh")
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError, match="misaligned"):
        unblock_scan.validate(rows, "fresh")
