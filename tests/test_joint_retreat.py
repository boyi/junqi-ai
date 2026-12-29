"""Correlated armies must admit one response for each observable event."""

import json
from pathlib import Path
from random import Random

import pytest
from junqi._engine import joint_defence

from junqi.agents.inference import neural_prior
from junqi.search import follow, refuge
from junqi.search.endgame import mobile
from junqi.search.rescue import Defence
from junqi.search.short_plan import step
from junqi.search.tree import Simulation
from scripts import joint_pairs
from scripts.refuge_audit import exits, position, public_conflicts
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

DIR = Path(__file__).parent
WEIGHTS = DIR.parent / "experiments"


def flag_case(back=1):
    row = json.loads((DIR / "refuge_flag.json").read_text())
    d, m = Defence(observe(row)).past(back)
    return d.v, m


def pair(conflict):
    z = json.loads((DIR / "joint_examples.json").read_text())[int(conflict)]
    v = observe(z["view"])
    boards = [example + z["view"]["own"] for example in z["examples"]]
    masks = [[1 << -r if r < 0 else 0 for r in position(v, b)] for b in boards]
    return v, tuple(z["move"]), boards, masks


@pytest.mark.parametrize("conflict", [False, True])
def test_joint_plan_matches_independent_referee(conflict):
    v, m, boards, rows = pair(conflict)
    lost, clashes = public_conflicts(v, boards, m)
    assert lost == set() and bool(clashes) == conflict
    assert all(Simulation(b, v.history).decision() == v for b in boards)
    assert not refuge.common_cover(v, m, rows, set())
    for order in (rows, rows[::-1], rows * 2):
        assert joint_defence(v.board, order, v.quiet, m) == (not conflict, [])
    for row in rows:
        assert joint_defence(v.board, [row], v.quiet, m) == (True, [])


def test_all_followups_are_intersections_of_indistinguishable_events():
    v, m, boards, rows = pair(False)
    expected = {}
    for b in boards:
        _, game, _, _ = step(position(v, b), 0, m, v.quiet)
        for reply in game.get_legal_actions():
            event, safe = exits(v, b, m, reply)
            expected.setdefault(event, safe.copy()).intersection_update(safe)
    assert expected
    for e, safe in expected.items():
        assert safe
        assert joint_defence(v.board, rows, v.quiet, m, e) == (True, sorted(safe))
    # A different flag revelation on the same squares is different evidence.
    e = next(iter(expected))
    impossible = (*e[:4], 56, 1)
    assert impossible not in expected
    assert joint_defence(v.board, rows, v.quiet, m, impossible) == (True, [])


def test_condition_on_event_even_when_an_army_has_already_finished():
    v, m, _, rows = pair(False)
    assert joint_defence(v.board, rows, 69, m) == (True, [])
    with pytest.raises(ValueError):
        joint_defence(v.board, rows, 70, m)
    with pytest.raises(ValueError):
        joint_defence(v.board, rows, v.quiet, (m[0], m[0]))
    with pytest.raises(ValueError):
        joint_defence(v.board, [], v.quiet, m)


def test_no_merged_rank_mask_or_empty_enemy_cell_in_joint_army():
    v, m, _, rows = pair(False)
    merged = [a | b for a, b in zip(*rows, strict=True)]
    assert merged not in rows
    with pytest.raises(ValueError, match="singleton"):
        joint_defence(v.board, [merged], v.quiet, m)
    merged[next(i for i, k in enumerate(merged) if k)] = 0
    with pytest.raises(ValueError):
        joint_defence(v.board, [merged], v.quiet, m)


def test_boxed_officer_is_not_an_available_third_mover():
    v, m = flag_case()
    assert m == (11, 6) and mobile(v.board, 0) == 3
    assert {i for i, _ in v.actions} == {11, 46}
    assert not refuge.eligible(v, m, "joint")
    assert refuge.eligible(v, m, "reserve")
    assert refuge.alternatives(v, m, "follow") == [(46, 52)]
    assert not refuge.eligible(v, (46, 52), "reserve")


@pytest.fixture(scope="module")
def models():
    files = WEIGHTS / "models"
    if not (WEIGHTS / "061.pt").exists() or not all(
        (files / (s + ".pt")).exists() for s in joint_pairs.VERSIONS.values()
    ):
        pytest.skip("requires frozen 061 and derived policies")
    joint_pairs.setup(WEIGHTS / "061.pt", files)
    return joint_pairs.players


@pytest.mark.parametrize("back", [1, 2, 3])
def test_earlier_interception_is_not_a_fixed_placement_rule(models, back):
    v, m = flag_case(back)
    for name, actor in models.items():
        result = invariant(actor, v, Random(7300 + back))
        expected = (46, 52) if back == 1 and name in ("reserve", "follow") else m
        assert best(v, result) == expected


def test_earlier_decision_recovers_without_a_match_cache(models):
    v, _ = flag_case()
    actor = models["follow"]
    block = (46, 52)
    from junqi.models.contrast import worlds

    _, b = next(worlds(actor.search, v, tag="clock072"))
    sim = Simulation(b, v.history)
    sim.move(block)
    sim.move((6, 5))  # K4 to K5 in the lower player's coordinates.
    child = sim.decision()
    assert follow.previous(actor.search, actor, Defence(child)) == (v, block)
    assert best(child, invariant(actor, child, Random(7345))) in child.actions


def test_new_interception_keeps_control_on_sampling_failure(monkeypatch, models):
    v, m = flag_case()
    actor = models["follow"]

    def unavailable(*args):
        raise ArithmeticError

    monkeypatch.setattr(refuge, "armies", unavailable)
    probs = [float(x == m) for x in v.actions]
    assert (
        refuge.reconsider(actor.search, v, probs, neural_prior(actor, v), actor=actor)
        is probs
    )


def race():
    return observe(json.loads((DIR / "joint_flag_race.json").read_text()))


def test_previous_commitment_must_not_allow_a_proven_flag_loss():
    v = race()
    d = Defence(v)
    camp = (24, 23)
    rail = (24, 29)
    assert d.check([camp, rail], 2, True) == {camp, rail}
    assert d.check([camp, rail], 3, False) == {camp}
    assert v.quiet == 25 and v.board[24] == 9 and v.board[58] == 12


def test_third_turn_flag_race_against_the_referee():
    from junqi.search.evidence import ORIGINS, Evidence
    from junqi.search.sampling import Sampler, opening
    from scripts.refuge_audit import losses

    v = race()
    ev = Evidence(v.history)
    b = opening(v)
    army = Sampler(ev, [[1.0] * 12 for _ in ORIGINS]).draw(
        Random(73139), fixed={ev.at[i]: r for i, r in ((42, 2), (38, 6), (13, 3))}
    )
    for token, rank in army.items():
        b[token] = -rank
    board = position(v, b)
    for m, exit_move in [((24, 23), None), ((24, 29), (29, 54))]:
        _, away, q, _ = step(board, 0, m, v.quiet)
        _, home, left, done = step(away.get_global_state()[0], 1, (42, 48), q)
        assert done is None
        after = home.get_global_state()[0]
        options = home.get_legal_actions()
        if exit_move is None:
            assert len(options) == 8
            assert all(losses(after, left, x, 2) for x in options)
        else:
            assert exit_move in options and not losses(after, left, exit_move, 2)


def test_guarded_continuation_keeps_rail_access(models):
    from junqi.models.policy import load_actor

    path = WEIGHTS / "models" / "073G.pt"
    if not path.exists():
        pytest.skip("requires guarded follow-up weights")
    v = race()
    a = load_actor(path)
    assert best(v, invariant(models["reserve"], v, Random(732))) == (24, 14)
    assert best(v, invariant(models["follow"], v, Random(733))) == (24, 23)
    assert best(v, invariant(a, v, Random(734))) == (24, 29)
    assert a.search.refuge == "guarded"
    # The previous search is reconstructed, not switched off on the actor.
    assert best(v, invariant(a, v, Random(735))) == (24, 29)


def camp():
    return observe(json.loads((DIR / "joint_camp.json").read_text()))


def test_third_turn_tie_uses_compatible_armies(models):
    from junqi._engine import third_defence

    from junqi.models.policy import load_actor

    v = camp()
    ms = [(18, 17), (18, 23)]
    rows = refuge.armies(models["base"].search, v)
    assert refuge.failures(v, ms, rows, 2) == [{17, 24}, {17, 24}]
    hits = [third_defence(v.board, r, v.quiet, ms) for r in rows]
    assert all(None not in pair for pair in hits)
    assert [sum(not pair[j] for pair in hits) for j in (0, 1)] == [6, 32]
    files = WEIGHTS / "models"
    if not all((files / f"073{s}.pt").exists() for s in "GT"):
        pytest.skip("requires guarded and tie-breaking policies")
    for suffix, m in zip(("G", "T"), reversed(ms), strict=True):
        a = load_actor(files / f"073{suffix}.pt")
        assert best(v, invariant(a, v, Random(737))) == m


def test_third_turn_rejects_incomplete_or_nonquiet_proposals(models):
    from junqi._engine import third_defence

    v = camp()
    row = refuge.armies(models["base"].search, v)[0]
    with pytest.raises(ValueError):
        third_defence(v.board, row, v.quiet, [(18, 17), (18, 0)])
    merged = [x | 6 if x else x for x in row]
    with pytest.raises(ValueError, match="singleton"):
        third_defence(v.board, merged, v.quiet, [(18, 17), (18, 23)])


@pytest.mark.parametrize(
    "unknown", [(None, True), (False, None), (None, None), (True, None)]
)
def test_tie_needs_confirmed_improvement_in_both_groups(monkeypatch, unknown):
    v = camp()
    rows = list(range(32))
    moves = [(18, 13), (18, 23), (18, 17)]
    ranked = [(10, 20, 0.9, -1, 1), (10, 20, 0.1, -2, 2)]
    risks = [set(), set(), set()]

    def select():
        return refuge.break_tie(v, rows, moves, ranked, risks, risks)

    monkeypatch.setattr(
        refuge, "third_defence", lambda b, r, q, m: (False, True) if r < 16 else unknown
    )
    assert select() == 1
    monkeypatch.setattr(
        refuge,
        "third_defence",
        lambda b, r, q, m: (False, True) if r else (True, False),
    )
    assert select() == 1
    monkeypatch.setattr(refuge, "third_defence", lambda b, r, q, m: (False, True))
    assert select() == 2
    risks[2].add(1)
    assert select() == 1
