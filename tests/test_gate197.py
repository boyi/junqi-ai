"""Exchange decisions and paired rollouts must depend only on the masked root."""

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import challenge191
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import gate_return as est
from junqi.models.flag_signal import draws
from junqi.search import gate_trade as trade
from junqi.search import intercept, rail_escape
from junqi.search.advance140 import Promise, State
from junqi.search.rescue import Defence
from scripts import learn197, route_check, trap196
from scripts.branch_audit import unchanged

OLD = (35, 25)


def case():
    _, b, f, h, _ = trap196.case(79)
    prefix = h[:51]
    return b, f, prefix, reconstruct(private_setup(b, 0), 0, f, prefix)


def raids(s):
    return {i for (i, j), rs in route_check.replies(s) if j == 53 and 1 in rs}


def test_exchange_adds_one_source_with_two_already_open():
    _, _, _, v = case()
    d, before, added, _ = trade.opening(v, OLD)
    root = route_check.State(list(v.board), d.guard.known, v.quiet)
    assert raids(root) == before == {26, 28}
    assert d.guard.known[25] == {4, 5, 6, 8}
    assert added == {20} and len(d.guard.known[20]) > 1
    assert not trade.confirmed(v, OLD)
    assert est.identified(None, v, OLD) is None
    for m in v.actions:
        for _, s in route_check.advance(root, m):
            assert (20 in raids(s)) == (m == OLD)
    choices = trade.alternatives(v, OLD)
    assert (40, 46) in {o.move for o in choices}
    for o in choices:
        assert o.before == (26, 28) and o.opened == (20,) and not o.fixed
        ((_, away),) = route_check.advance(root, o.move)
        assert set(o.remaining) == raids(away) <= before
        assert intercept.holds(d, [o.move], 2) == {o.move}


def test_bypass_quiet_moves_unmasked_input_and_uncertain_trades():
    _, _, _, v = case()
    assert trade.alternatives(v, (35, 30)) is None
    with pytest.raises(ValueError, match="illegal"):
        trade.alternatives(v, (20, 53))
    b = list(v.board)
    b[20] = -1
    with pytest.raises(ValueError, match="unmasked"):
        trade.alternatives(replace(v, board=tuple(b)), OLD)
    b = list(v.board)
    b[35] = 8
    assert not trade.opening(replace(v, board=tuple(b)), OLD)
    b[35], b[53] = 10, 0
    assert not trade.opening(replace(v, board=tuple(b)), OLD)


def test_veto_and_per_match_state_do_not_cancel_prior_promises():
    b, f, h, v = case()
    args = private_setup(b, 0), 0, f, h
    proposal = trade.alternatives(v, OLD)[0]
    tied = State(promise=Promise(v, OLD))
    base = SimpleNamespace(step=lambda *args: (OLD, State()), actor=None)
    p = trade.Player(base, selector=lambda *args: proposal)
    assert p.step(*args, tied) == (OLD, State()) and p.trial is None
    base.step = lambda *args: (OLD, tied)
    assert p.step(*args) == (OLD, tied) and p.trial is None
    base.step = lambda *args: (OLD, State(warned=True))
    assert p.step(*args) == (
        proposal.move,
        State(promise=Promise(v, proposal.move), warned=True),
    )
    assert p.step(*args) == (OLD, State(warned=True))
    veto = trade.Player(
        base, accept=lambda *args: False, selector=lambda *args: proposal
    )
    assert veto.step(*args) == (OLD, State(warned=True))
    assert not veto.trial[-1]


def test_require_repeatable_improvement_and_control_the_worst_batch():
    assert not est.pick([[0.5, 1], [0.5, 0.5]], ["a"])
    assert not est.pick([[0.5, 0.95], [0.5, 0.25]], ["a"])
    assert not est.pick([[0.5, 0.54], [0.5, 0.54]], ["a"])
    assert est.pick([[0.5, 1, 0.7], [0.5, 0.6, 0.7]], ["a", "b"]) == "b"
    with pytest.raises(ValueError, match="two matched"):
        est.pick([[0.5, 0.7]], ["a"])


def test_equal_minimum_uses_total_half_points_then_prior_order():
    names = ["A", "B"]
    # Both candidates guarantee one point, despite different floating baselines.
    assert est.pick([[5 / 12, 6 / 12, 7 / 12], [6 / 12, 1, 7 / 12]], names) == "A"
    assert est.pick([[5 / 12, 6 / 12, 7 / 12], [6 / 12, 8 / 12, 7 / 12]], names) == "A"
    assert est.pick([[5 / 12, 6 / 12, 1], [6 / 12, 8 / 12, 7 / 12]], names) == "B"
    # Exactly two points total including a half-point in the weaker batch.
    assert est.pick([[5 / 12, 5.5 / 12], [6 / 12, 7.5 / 12]], ["A"]) == "A"
    assert est.pick([[5 / 12, 5.5 / 12], [6 / 12, 7 / 12]], ["A"]) is None


def test_fit_requires_whole_training_groups_and_constant_features_are_finite():
    x = np.array([[0, 1], [0, 2], [0, 3]], dtype=float)
    model = learn197.ridge(x, np.array([-1, 0, 1]), 4)
    assert model.weights[0] == 0 and model.predict([0, 3]) > model.predict([0, 1])
    with pytest.raises(ValueError, match="training groups"):
        learn197.fit([{"key": ["172", 1, 0]}])
    with pytest.raises(ValueError):
        model.predict([1])


@pytest.fixture(scope="module")
def player():
    root = Path(__file__).resolve().parents[1]
    if not all((root / name).is_file() for name in challenge191.FILES):
        pytest.skip("requires frozen weights")
    torch.set_num_threads(1)
    return rail_escape.Player(challenge191.load()[1].player)


def test_paired_search_does_not_see_the_original_army(player):
    b, f, h, v = case()
    for army in (b, *draws(v, 1, 19701)):
        for args in unchanged(v, army, f, h):
            p = trade.Player(player, selector=est.select)
            action, state = p.step(*args)
            assert rotate(action, args[1]) == (40, 46) and p.trial[1] == OLD
            assert state.promise == Promise(v, (40, 46))


def test_verify_replayed_exchange_before_using_its_score(player):
    b, f, h, v = case()
    a = trade.propose(player.actor, v, OLD)
    assert a.move == (40, 36)
    k = len(h)
    job = (("163", 1, 0), b, f, h + [[0, *OLD, 3, -1, -1]], 0, k)
    row = {
        "key": ["163", 1, 0],
        "base": 0,
        "screen": k,
        "k": k,
        "old": list(OLD),
        "take": True,
        "offer": asdict(a),
    }
    row["offer"]["opened"] = []
    with pytest.raises(ValueError, match="alternative"):
        learn197.validate(job, row, player.actor)


@pytest.mark.parametrize(
    "i,seat,old,alt,protect",
    [(24, 0, (52, 51), (41, 40), False), (67, 1, (23, 28), (23, 29), True)],
)
def test_confirmed_engineer_and_possible_marshal_require_different_responses(
    i, seat, old, alt, protect
):
    import json

    from scripts import open195

    raw = json.loads(Path(__file__).with_name("public197.json").read_text())[str(i)]
    _, _, b, f = list(open195.schedule(i == 24))[i - 1]
    b, f, prefix = open195.games.orient(b, f, raw, seat)
    v = reconstruct(private_setup(b, 0), 0, f, prefix)
    offer = next(o for o in trade.alternatives(v, old) if o.move == alt)
    assert trade.preserve_attack(None, v, old, offer) is not protect
    assert trade.confirmed(v, old) == (i == 24)
    d = Defence(v)
    if i == 24:
        assert offer.fixed == (33,) and offer.opened == (6, 33, 49)
        assert offer.remaining == offer.before == (48,)
        assert d.guard.known[33] == {1}
        assert intercept.holds(d, [old, alt], 3) == {alt}
    else:
        assert 9 in d.guard.known[old[1]] and offer.fixed == ()
        assert intercept.holds(d, [old, alt], 3) == {old, alt}
    base = SimpleNamespace(actor=None, step=lambda *args: (old, State()))
    p = trade.Player(base, trade.preserve_attack, lambda *args: offer)
    action, post = p.step(private_setup(b, 0), 0, f, prefix)
    assert action == (old if protect else alt)
    assert post.promise == (None if protect else Promise(v, alt))


def test_only_the_later_capture_certifies_a_loss_in_three_enemy_turns():
    import json

    from junqi._engine import Game, extended_defence

    from junqi.search.evidence import combat
    from scripts import open195, proof196

    prefix = json.loads(Path(__file__).with_name("public197.json").read_text())["24"]
    _, _, b, f = list(open195.schedule(True))[23]
    v = reconstruct(private_setup(b, 0), 0, f, prefix)
    d = Defence(v)
    old = (52, 51)
    # Limit only the initial move. Every continuation remains legal to the verifier.
    root = SimpleNamespace(v=replace(v, actions=(old,)), guard=d.guard)
    possible = d.guard.known[48]
    assert possible == {1, 2, 3, 4, 5, 6, 7, 8, 10}
    assert proof196.certificate(root, 48, possible)[old] is None
    assert not extended_defence(v.board, d.masks, v.quiet, old, 3, False, 100000)

    # Only the retrospective verifier is given the subsequent public exchange.
    game = Game(b, f)
    for event in prefix:
        assert game.step(tuple(event[1:3])) == event
    for move, result in [
        (old, 3),
        ((33, 53), 1),
        ((54, 53), 1),
        ((48, 53), 1),
        ((8, 3), 1),
        ((53, 58), 4),
    ]:
        assert game.step(move)[1:4] == [*move, result]
    ranks = frozenset(r for r in possible if combat(r, v.board[54]) == 1)
    assert ranks == {4, 5, 6, 7, 8}
    assert proof196.certificate(root, 48, ranks)[old] == 3
    masks = d.masks.copy()
    masks[48] = sum(1 << r for r in ranks)
    assert extended_defence(v.board, masks, v.quiet, old, 3, False, 100000)


def test_identified_engineer_search_with_other_armies_and_both_seats(player):
    import json

    from scripts import open195

    h = json.loads(Path(__file__).with_name("public197.json").read_text())["24"]
    _, _, b, f = list(open195.schedule(True))[23]
    v = reconstruct(private_setup(b, 0), 0, f, h)
    for army in (b, *draws(v, 1, 19793)):
        for args in unchanged(v, army, f, h):
            p = trade.Player(player, selector=est.identified)
            action, state = p.step(*args)
            assert rotate(action, args[1]) == (41, 40)
            assert p.trial[1] == (52, 51) and p.trial[2].fixed == (33,)
            assert state.promise == Promise(v, (41, 40))
