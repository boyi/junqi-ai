from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.models.informed import COUNTS
from junqi.search import engineer_entry as entry
from junqi.search import engineer_race as race
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.flag_probe import ProbePlayer
from junqi.search.inventory import fit, project
from junqi.search.last_contact import RacePlayer
from junqi.search.rescue import Defence
from junqi.search.sampling import token_support
from scripts.breakthrough_audit import cases
from scripts.engineer_entry_audit import prefix
from scripts.inventory_report import predict, summary
from scripts.last_contact_audit import decide

FIXTURES = ROOT / "tests/engineer_views.json"
WEIGHTS = pytest.mark.skipif(
    not (ROOT / FILES[0]).is_file(), reason="optional local 061 weights"
)


def test_fit_keeps_dead_tokens_hard_zeros_and_inventory():
    v, _ = prefix()
    ev = Evidence(v.history, stable_sampling=True)
    support = token_support(ev)
    assert len(ev.at) < len(ORIGINS)
    rows = np.zeros((25, 12))
    rows[:, 10] = 1
    before = rows.copy()
    actual = project(ev, rows)
    np.testing.assert_array_equal(rows, before)
    np.testing.assert_allclose(actual.sum(0), COUNTS[1:], atol=1e-8, rtol=0)
    np.testing.assert_allclose(actual.sum(1), 1, atol=1e-12, rtol=0)
    for t, row in zip(ORIGINS, actual, strict=True):
        assert set(np.flatnonzero(row) + 1) == set(support[t])
    np.testing.assert_allclose(fit(actual, support), actual, atol=1e-7)


def test_invalid_or_infeasible_projection():
    all_ranks = dict.fromkeys(ORIGINS, range(1, 13))
    rows = np.ones((25, 12))
    for x in (rows[:24], rows[:, :11], -rows, rows * np.nan, rows * 1.01):
        with pytest.raises(ValueError, match="probabilities"):
            fit(x, all_ranks)
    for support in (all_ranks | {0: ()}, dict.fromkeys(ORIGINS, range(1, 12))):
        with pytest.raises(ValueError, match="empty"):
            fit(rows, support)
    with pytest.raises(ArithmeticError, match="converge"):
        fit(rows, dict.fromkeys(ORIGINS, (1,)) | {0: range(1, 13)})


def test_public_input_and_legality():
    v, _ = prefix()
    b = list(v.board)
    b[6] = -11
    leaked = replace(v, board=tuple(b))
    for fn in (entry.consider, race.handoff, predict):
        with pytest.raises(ValueError, match="unmasked"):
            fn(None, leaked, (11, 6))
    with pytest.raises(ValueError, match="illegal"):
        entry.consider(None, v, (11, 11))
    assert entry.consider(None, replace(v, quiet=69), (11, 6)) is None
    assert entry.consider(None, v, (57, 52)) is None
    assert entry.consider(None, prefix(82)[0], (11, 15)) is None


def test_plan_and_race_priority(monkeypatch):
    player = object.__new__(entry.EntryPlayer)
    v, h = prefix()
    old = (11, 6)
    earlier = object()
    monkeypatch.setattr(RacePlayer, "proposal", lambda *_: earlier)
    assert player.proposal(v, old) is earlier
    for pending, state in ((earlier, None), (None, earlier)):
        monkeypatch.setattr(ProbePlayer, "step", lambda *_, saved=state: (old, saved))
        assert player.step(None, 0, h[0][0], h, pending) == (old, state)


def test_choice_requires_both_estimates_and_a_margin(monkeypatch):
    v, _ = prefix()
    old = (11, 6)
    actor = SimpleNamespace(search=None)
    matrix = np.zeros((2, 25, 12))
    for j in (5, 6, 7):
        matrix[:, ORIGINS.index(j), 10] = 0.65
    monkeypatch.setattr(entry, "estimates", lambda *_: matrix)
    monkeypatch.setattr(entry, "neural_prior", lambda *_: [0] * len(v.actions))

    def fake(*args):
        assert args[-1][0] == old
        return next(results)

    monkeypatch.setattr(entry, "panel", fake)
    for gains in ((None,), (-1,), (4, -1), (4, None), (0, 1), (2, 0), (4, 0)):
        results = iter(gains)
        decision = entry.consider(actor, v, old)
        if gains == (4, 0):
            assert decision.gains == gains
            assert decision.move in v.actions and v.board[decision.move[0]] == 1
            assert decision.targets
        else:
            assert decision is None
        assert not list(results)
    matrix[1, ORIGINS.index(6), 10] = 0.5
    assert entry.consider(actor, v, old) is None
    matrix[1, ORIGINS.index(6), 10] = 0.65
    matrix[:, [ORIGINS.index(j) for j in (5, 7)], 10] = 0.5
    assert entry.consider(actor, v, old) is None

    def fail(*_):
        raise ArithmeticError

    monkeypatch.setattr(entry, "estimates", fail)
    assert entry.consider(actor, v, old) is None


def test_new_enemy_relay_vetoes_even_one_sample(monkeypatch):
    v, old = list(cases(FIXTURES))[2]
    ev = Evidence(v.history, stable_sampling=True)
    matrix = project(ev, np.ones((25, 12)))
    draws = iter(((False, False), (True, True), (False, True)))
    monkeypatch.setattr(entry, "relays", lambda *_: next(draws))
    assert entry.panel(None, v, ev, matrix, (old, (37, 32))) is None
    assert not list(draws)


def test_report_uses_brier_loss_for_each_prediction():
    assert summary([(42, 0, [0, 0, 0.5, 0.75]), (13, 1, [0, 1, 0.5, 0.25])]) == {
        "contacts": 2,
        "mines": 1,
        "mean": [0, 0.5, 0.5, 0.5],
        "brier": [0.5, 0, 0.25, 0.5625],
    }
    assert summary([]) == {"contacts": 0}


@WEIGHTS
def test_public_choices_both_seats_and_negative_controls():
    torch.set_num_threads(1)
    load()
    before, after = [
        cls(*(ROOT / x for x in FILES)) for cls in (RacePlayer, race.GatePlayer)
    ]
    v, _ = prefix()
    values = predict(after.actor.search, v, (11, 6))
    assert values == pytest.approx([0.86065, 0.95384, 0.03063, 0.52852], abs=1e-4)
    checks = [(v, (11, 6), (57, 52)), (prefix(82)[0], (11, 15), (11, 15))]
    for (v, old), new in zip(
        cases(FIXTURES), ((9, 8), (55, 50), (13, 8), (52, 6)), strict=True
    ):
        checks.append((v, old, new))
    for v, old, new in checks:
        for seat in (0, 1):
            assert decide(before, v, seat) == old
            assert decide(after, v, seat) == new

    v, old = list(cases(FIXTURES))[3]
    handoff = after.proposal(v, old)
    assert handoff.win_floor == pytest.approx((0.57563, 0.45679), abs=1e-4)
    assert handoff.old_ceiling == pytest.approx((0.39152, 0.43432), abs=1e-4)
    stage = entry.EntryPlayer(*(ROOT / x for x in FILES))
    for side in (0, 1):
        assert decide(stage, v, side) == old


def test_gate_certificates_charge_all_exceptions_and_require_both_models(monkeypatch):
    v, old = list(cases(FIXTURES))[3]
    ev = Evidence(v.history, stable_sampling=True)
    d = Defence(v)
    original = d.masks.copy()
    rows = np.zeros((2, 25, 12))
    rows[:, :, 2] = 1

    def set_mass(cell, rank, mass):
        i = ORIGINS.index(ev.at[cell])
        rows[:, i, rank - 1] = mass
        rows[:, i, 2] = 1 - rows[:, i, rank - 1]

    set_mass(6, 11, 0.625)
    set_mass(7, 7, 0.03125)
    set_mass(9, 10, 0.03125)
    set_mass(54, 1, 0.0625)
    moves = [(52, 6)]
    choice = race.bounds(d, ev, rows, old, moves)
    assert choice.win_floor == (0.5625, 0.5625)
    assert choice.old_ceiling == (0.4375, 0.4375)
    assert original == d.masks
    set_mass(54, 1, [0.0625, 0.1875])
    assert race.bounds(d, ev, rows, old, moves) is None
    set_mass(54, 1, 0.0625)
    with monkeypatch.context() as patch:
        patch.setattr(race, "forced_lines", lambda *_: (0, []))
        assert race.bounds(d, ev, rows, old, moves) is None
    with monkeypatch.context() as patch:
        patch.setattr(race, "defence_lines", lambda *_: [False])
        assert race.bounds(d, ev, rows, old, moves) is None
    set_mass(6, 11, [0.625, 0.5])
    assert race.bounds(d, ev, rows, old, moves) is None


def test_gate_never_assumes_an_empty_identity():
    v, _ = list(cases(FIXTURES))[3]
    d = Defence(v)
    masks = d.masks.copy()

    def cannot_prove(current):
        assert all(current[i] for i in d.guard.known)
        return False

    assert race.certificate(d, 6, range(1, 13), cannot_prove, lambda *_: 1) is None
    assert masks == d.masks
    assert race.handoff(None, v, (52, 6)) is None


def test_mine_label_scored_after_the_same_masked_observation(monkeypatch):
    import json

    from junqi.envs.game import rotate
    from junqi.search.sampling import opening
    from scripts import inventory_report

    v, old = list(cases(FIXTURES))[3]

    def masked(search, u, action):
        if len(u.history) != len(v.history):
            return None
        assert (u, action) == (v, old)
        return [0.625] * 4

    monkeypatch.setattr(inventory_report, "predict", masked)
    h = json.loads(FIXTURES.read_text())[3]["events"]
    for rank in (3, 11):
        b = opening(v)
        b[6] = -rank
        events = h + [[0, 11, 6, 2 if rank == 11 else 1, -1, -1]]
        for p in (0, 1):
            setup = [-r for r in reversed(b)] if p else b
            line = []
            for side, i, j, o, x, y in events:
                if p:
                    x, y = [59 - k if k >= 0 else -1 for k in (y, x)]
                line.append((side ^ p, *rotate((i, j), p), o, x, y))
            actual = list(inventory_report.score(None, setup, line[0][0], line, (p,)))
            assert actual == [(len(h), int(rank == 11), [0.625] * 4)]


def test_public_gate_lines_against_independent_referee():
    from scripts.engineer_gate_audit import audit

    assert audit() == {
        "assignments": 358,
        "loss_cases": 269,
        "win_cases": 228,
        "winning_lines": 15141,
        "losing_lines": 9684,
    }
