from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.search import last_contact as contact
from junqi.search.endgame import mobile
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.flag_probe import ProbePlayer
from junqi.search.sampling import supported
from scripts import last_contact_trial
from scripts.last_contact_audit import FIXTURES, audit, cases, decide


def test_actual_mobility_and_blocked_company():
    for (v, old), nominal, lost in zip(
        list(cases(FIXTURES))[:2], (1, 2), (tuple(range(2, 9)), (6, 7, 9)), strict=True
    ):
        assert mobile(v.board, 0) == nominal
        assert contact.last(v, old)
        ev = Evidence(v.history, stable_sampling=True)
        assert contact.exposed(v, old, ev, supported(ev)) == lost
    # Removing the K1 mine would free the L1 company. Even with only the
    # H2 moves supplied, the independent mobility check must then reject.
    b = list(v.board)
    b[50] = 0
    assert not contact.last(replace(v, board=tuple(b)), old)
    assert contact.last(v, (36, 41))
    assert contact.assess(None, v, (36, 41)) is None
    assert not contact.last(replace(v, actions=(old,)), old)


def test_reject_illegal_and_unmasked_boards():
    v, old = next(cases(FIXTURES))
    b = list(v.board)
    b[old[1]] = -2
    with pytest.raises(ValueError, match="unmasked"):
        contact.assess(None, replace(v, board=tuple(b)), old)
    with pytest.raises(ValueError, match="illegal"):
        contact.assess(None, v, (34, 1))


def test_only_supported_ranks_count_and_ties_keep_the_attack(monkeypatch):
    v, old = next(cases(FIXTURES))
    actor = SimpleNamespace(search=SimpleNamespace(distribution=lambda *_: None))
    rows = torch.zeros(len(ORIGINS), 12)
    ev = Evidence(v.history)
    row = rows[ORIGINS.index(ev.at[old[1]])]
    monkeypatch.setattr(contact, "posterior", lambda *_: rows)
    row[8:] = 1000  # impossible on F5
    assert contact.assess(actor, v, old) is None
    row[0] = 7
    row[1:8] = 1
    assert contact.assess(actor, v, old) is None
    row[0] = 6
    risk = contact.assess(actor, v, old)
    assert risk.mass == pytest.approx(7 / 13)
    assert (risk.move, risk.depth) == ((34, 38), 1)
    assert contact.assess(actor, v, old, race_only=True) is None


def test_incoming_and_new_commitments_take_priority(monkeypatch):
    p = object.__new__(contact.MobilePlayer)
    marker = object()
    move = (34, 29)
    monkeypatch.setattr(ProbePlayer, "step", lambda *args: (move, marker))
    assert p.step(None, 0, 0, ()) == (move, marker)
    monkeypatch.setattr(ProbePlayer, "step", lambda *args: (move, None))
    assert p.step(None, 0, 0, (), marker) == (move, None)


def test_independent_engine_on_every_feasible_live_assignment_both_seats():
    v, old = next(cases(FIXTURES))
    assert audit(v, old, (34, 38)) == Counter(
        armies=664,
        old_exposed=552,
        new_exposed=0,
        old_replies=20728,
        old_losing=18600,
        new_replies=25168,
        new_losing=0,
    )
    with pytest.raises(ValueError, match="unsupported"):
        audit(replace(v, quiet=68), old, (34, 38))


@pytest.mark.skipif(
    not (ROOT / FILES[0]).is_file(), reason="optional local 061 weights"
)
def test_decisions_with_frozen_weights_both_seats():
    load()
    base = ProbePlayer(*(ROOT / name for name in FILES))
    player = contact.MobilePlayer(*(ROOT / name for name in FILES))
    conservative = contact.RacePlayer(*(ROOT / name for name in FILES))
    for (v, old), move in zip(
        cases(FIXTURES), ((34, 38), (36, 30), (9, 4), (9, 13), (7, 2)), strict=True
    ):
        for side in (0, 1):
            assert decide(base, v, side) == old
            assert decide(player, v, side) == move
            assert decide(conservative, v, side) == (
                move if old in ((9, 8), (7, 12)) else old
            )


def test_comparison_rejects_asymmetry_and_skipped_divergence(monkeypatch):
    base = object()
    player = object()
    line = [[0, 34, 29]]
    alternative = [[0, 34, 38]]

    def replay(who, board, first, seat):
        return (line, 0) if who is base else (alternative, 0.5)

    monkeypatch.setattr(last_contact_trial, "play", replay)
    args = base, player, None, 0, line, 0
    assert last_contact_trial.compare(*args, 0) == (1, [34, 29], [34, 38], 1, 1, 0, 0.5)
    with pytest.raises(ValueError, match="earlier"):
        last_contact_trial.compare(*args, 1)
    monkeypatch.setattr(
        last_contact_trial, "play", lambda who, *args: (line, int(who is player))
    )
    with pytest.raises(ValueError, match="different scores"):
        last_contact_trial.compare(*args, 0)
    monkeypatch.setattr(last_contact_trial, "play", lambda *args: (line, args[-1]))
    with pytest.raises(ValueError, match="rotation"):
        last_contact_trial.compare(*args, 0)


def test_conditioned_games_must_match_every_public_event():
    from scripts.breakthrough_audit import formations
    from scripts.flag_probe_trial import play

    v, _ = next(cases(FIXTURES))
    board, _ = next(formations(v))
    prefix = [list(e[:4] + e[5:]) for e in v.history]
    prefix[-1][3] = (prefix[-1][3] + 1) % 4
    for side in (0, 1):
        with pytest.raises(ValueError, match="incompatible public history"):
            play(None, board, prefix[0][0], side, prefix=prefix)


def test_agreement_is_required_as_well_as_both_proofs(monkeypatch):
    v, old = list(cases(FIXTURES))[2]
    ev = Evidence(v.history)
    rows = torch.zeros(len(ORIGINS), 12)
    a5, b4 = (ORIGINS.index(ev.at[i]) for i in (4, 8))
    rows[a5, 0] = 4
    rows[a5, 10] = 6
    rows[b4, 0] = 2
    rows[b4, 10] = 8
    prior = rows.clone()
    actor = SimpleNamespace(search=SimpleNamespace(distribution=lambda *_: prior))
    monkeypatch.setattr(contact, "posterior", lambda *_: rows)
    attack = contact.assess(actor, v, old)
    assert attack.move == (9, 4)
    assert contact.assess(actor, v, old, race_only=True) == attack
    assert attack.other_ceiling == pytest.approx((0.2, 0.2))
    assert attack.attack_floor == pytest.approx((0.4, 0.4))
    prior[a5] = prior[b4]
    assert contact.assess(actor, v, old, race_only=True) is None
    assert contact.assess(actor, v, old).move == (9, 13)
    prior.copy_(rows)
    with monkeypatch.context() as patch:
        patch.setattr(contact, "forced_lines", lambda *args: (0, []))
        assert contact.assess(actor, v, old).move == (9, 13)

    def uncertain(board, masks, quiet, others, depth, hold):
        assert (9, 4) not in others and set(others) == set(v.actions) - {(9, 4)}
        return [m != (9, 13) for m in others]

    monkeypatch.setattr(contact, "defence_lines", uncertain)
    assert contact.assess(actor, v, old).move == (9, 13)


def test_every_feasible_entrance_pair_against_independent_referee():
    from scripts.last_contact_race import audit as race_audit

    v, _ = list(cases(FIXTURES))[2]
    assert race_audit(v) == Counter(
        pairs=47,
        weak=21,
        blocked=26,
        winning_replies=306,
        other_moves=286,
        losses=29718,
    )


def test_horizontal_reflection_of_flag_race(monkeypatch):
    from junqi.envs.game import reconstruct
    from junqi.search.sampling import opening

    def flip(i):
        return i // 5 * 5 + 4 - i % 5 if i >= 0 else i

    v, _ = list(cases(FIXTURES))[2]
    own = opening(v)
    history = [
        (side, flip(i), flip(j), o, flip(x), flip(y))
        for side, i, j, o, _, x, y in v.history
    ]
    mirrored = reconstruct([own[flip(i)] for i in range(60)], 0, history[0][0], history)
    ev = Evidence(mirrored.history)
    rows = torch.zeros(len(ORIGINS), 12)
    for cell, number in [(0, 4), (6, 2)]:
        row = rows[ORIGINS.index(ev.at[cell])]
        row[0] = number
        row[10] = 10 - number
    actor = SimpleNamespace(search=SimpleNamespace(distribution=lambda *_: rows))
    monkeypatch.setattr(contact, "posterior", lambda *_: rows)
    assert contact.assess(actor, mirrored, (5, 6)).move == (5, 0)


def blocked_gate():
    """Move the D4 visitor aside so the regiment can test B4 instead of B3."""
    from junqi.envs.game import reconstruct
    from junqi.search.sampling import opening

    v, _ = list(cases(FIXTURES))[2]
    h = [list(e[:4] + e[5:]) for e in v.history]

    def quiet(p, i, j):
        return [p, i, j, 0, -1, -1]

    h[40:44] = [
        quiet(0, 32, 38),
        quiet(1, 13, 18),
        quiet(0, 38, 32),
        h[41],
        quiet(0, 17, 13),
        h[43],
        [0, 13, 8, 2, -1, -1],
        quiet(1, 18, 13),
    ]
    return reconstruct(opening(v), 0, 0, h), h


def test_only_chance_when_a_gate_is_always_blocked(monkeypatch):
    from junqi._engine import Game

    from scripts.last_contact_race import audit as race_audit
    from scripts.last_contact_race import pairs

    v, history = blocked_gate()
    # Verify the constructed variation with a legal complete opening.
    _, _, board, _ = next(pairs(v))
    game = Game(board, 0)
    for e in history:
        assert tuple(e[1:3]) in game.get_legal_actions()
        assert game.step(tuple(e[1:3])) == e
    ev = Evidence(v.history)
    assert supported(ev)[8] == {7, 11}
    assert not contact.blockade.replacements(v, (9, 8), "exact")
    rows = torch.ones(len(ORIGINS), 12)
    actor = SimpleNamespace(search=SimpleNamespace(distribution=lambda *_: rows))
    monkeypatch.setattr(contact, "posterior", lambda *_: rows)
    for proposal in ((9, 8), (9, 19), (9, 13)):
        for mode in (True, False):
            choice = contact.assess(actor, v, proposal, race_only=mode)
            assert choice.move == (9, 4)
            assert choice.other_ceiling == (0, 0)
            assert min(choice.attack_floor) > 0
    result = race_audit(v)
    assert result["blocked"] == result["pairs"] > 0
    assert result["other_moves"] == 11 * result["pairs"]


@pytest.mark.skipif(
    not (ROOT / FILES[0]).is_file(), reason="optional local 061 weights"
)
def test_real_quiet_proposal_when_only_one_race_can_win():
    v, _ = blocked_gate()
    base = ProbePlayer(*(ROOT / name for name in FILES))
    conservative = contact.RacePlayer(*(ROOT / name for name in FILES))
    for side in (0, 1):
        assert decide(base, v, side) == (9, 19)
        assert decide(conservative, v, side) == (9, 4)
