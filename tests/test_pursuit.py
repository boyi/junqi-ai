import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest
import torch
from junqi._engine import Game

from junqi.envs.game import bucket, rotate
from junqi.models.pursuit import (
    conditions,
    encode,
    mask,
    network,
    possible,
    probabilities,
    routes,
)
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.pursuit import accept, clear_support, propose, screen
from junqi.search.sampling import supported
from junqi.search.tree import Search, Simulation
from scripts.fit_pursuit import losses
from scripts.last_exit_audit import examine
from scripts.posterior_games import mixed_half
from scripts.pursuit_examples import labels
from scripts.pursuit_pairs import load
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1]
CASES = json.loads(Path(__file__).with_name("pursuit_cases.json").read_text())


def succeeds(initial, v, m):
    """Test the actual entry and every legal reply using the full game clock."""
    sim = Simulation(initial, v.history)
    sim.move(m)
    if sim.game.get_global_state()[0][m[1]] != v.board[m[0]]:
        return False
    if sim.game.is_terminal():
        return sim.game.result()[0] == 0
    for reply in sim.game.get_legal_actions():
        child = Simulation(initial, v.history)
        child.move(m)
        child.move(rotate(reply, 1))
        take = (m[1], v.board.index(-12))
        if child.game.is_terminal() or take not in child.game.get_legal_actions():
            return False
        child.move(take)
        assert child.game.result()[0] == 0
    return True


@pytest.mark.parametrize("name", ["open", "mine", "recapture"])
def test_masks_equal_all_referee_replies_even_on_different_hidden_layouts(name):
    v = observe(CASES[name])
    actions = routes(v)
    assert actions
    ev = Evidence(v.history)
    model = network()
    scores = probabilities(model, v, ev, actions)
    seen = set()
    for initial, other in alternate(v, Random(5912)):
        assert v == other and scores == probabilities(model, other, ev, actions)
        seen.add(tuple(initial))
        actual = labels(
            Simulation(initial, v.history).game.get_global_state()[0], v, actions
        )
        for m, y in zip(actions, actual, strict=True):
            ok = conditions(v, ev, m)
            assert y == all(-initial[t] in ranks for t, ranks in ok.items())
            assert y == succeeds(initial, v, m)
            assert not y or possible(ev, ok)
    assert len(seen) > 1


def test_blocker_must_have_a_legal_rank_and_the_entry_may_be_mined():
    v = observe(CASES["open"])
    ev = Evidence(v.history)
    good = conditions(v, ev, (9, 8))
    assert set(range(1, 5)) <= good[ev.at[13]]
    assert not (good[ev.at[13]] & {5, 6, 7, 8, 9, 10})
    assert 11 not in conditions(v, ev, (9, 4))[ev.at[4]]
    assert possible(ev, good)
    assert not possible(ev, {ev.at[13]: {11}})
    with pytest.raises(ValueError, match="visible flag"):
        conditions(v, ev, (9, 7))
    assert (9, 8) in screen(v, (9, 7), [(9, 8)])


def test_do_not_reveal_a_flag_or_ignore_the_draw_clock():
    v = observe(CASES["open"])
    flag = v.board.index(-12)
    hidden = tuple(-13 if x == -12 else x for x in v.board)
    assert not routes(replace(v, board=hidden))
    assert not routes(replace(v, quiet=68))
    assert not routes(replace(v, actions=((8, flag), *v.actions)))
    assert routes(replace(v, quiet=67))
    assert propose(network(), v, [1.0] * len(v.actions)) is None
    assert propose(network(), v, [float(m == (9, 8)) for m in v.actions]) is None


def test_preserve_a_defence_when_the_apparent_winning_line_has_a_counterexample():
    v = observe(CASES["exposed"])
    assert not routes(v)
    w = examine(v, (11, 15))["witness"]
    assert tuple(w["reply"]) == (50, 15)
    sim = Simulation(w["initial"], v.history)
    assert sim.decision() == v
    sim.move((11, 15))
    sim.move(rotate(w["reply"], 1))
    assert sim.game.result()[0] == 1
    assert not examine(v, (11, 6))["can_lose"]


def test_active_ranks_and_score_loss_can_train_together():
    v = observe(CASES["open"])
    ev = Evidence(v.history)
    initial, _ = next(alternate(v, Random(5901)))
    action = (9, 8)
    query = mask(conditions(v, ev, action))
    x = torch.tensor([encode(ev, v)])
    r = torch.tensor([[-initial[t] - 1 for t in ORIGINS]])
    model = network()
    rank, plan, *_ = losses(
        model,
        x,
        r,
        torch.tensor([query]),
        torch.tensor([float(succeeds(initial, v, action))]),
    )
    (rank + plan).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_agreement_gate_and_mine_veto():
    p = {"probability": 0.65}
    assert accept(p, None)
    assert accept(p, [[0.05, 0.5], [0.3, 0.03]])
    assert not accept(p, [[0.05, 0.5], [0.3, -0.01]])
    assert not accept(p, [[0.05, 0.5], None])
    v = observe(CASES["mine"])
    assert 11 in supported(Evidence(v.history))[6]
    assert not clear_support(None, v, {"moves": [(33, 5), (11, 6)], "probability": 1.0})
    assert not clear_support(None, v, {"moves": [(33, 5), (11, 6)], "probability": 0.7})


def test_mixed_splits_and_valid_initial_armies():
    rng = Random(5903)
    for valid in (False, True):
        covers = set()
        for _ in range(64):
            a, b = [mixed_half(rng, valid) for _ in range(2)]
            assert bucket(a) in ([8] if valid else range(8))
            assert bucket(b) in ([8] if valid else range(8))
            assert not Game([-x for x in b[::-1]] + a, 0).is_terminal()
            f = a.index(12)
            covers.add(sum(a[i] == 11 for i in (f - 1, f + 1, f - 5)))
        assert covers == {0, 1, 2, 3}


@pytest.mark.parametrize(
    "extra", [{"clear059": True}, {"extend059": 0}, {"pursuit059": {}}]
)
def test_invalid_payload(extra):
    d = load(ROOT / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="pursuit"):
        Search({**d, **extra})


def test_experimental_models_against_public_only_cases_when_available():
    from junqi.models.policy import load_actor

    paths = [
        ROOT / "experiments" / (name + ".pt")
        for name in ("058S", "059", "059P", "059C", "059H")
    ]
    if not all(p.is_file() for p in paths):
        pytest.skip("local experimental weights not installed")
    actors = [load_actor(path) for path in paths]
    rng = Random(59021)
    for name, original, attack, use in [
        ("open", (9, 7), (9, 8), {2, 3, 4}),
        ("recapture", (11, 10), (11, 6), {2}),
        ("mine", (33, 5), (11, 6), {1}),
        ("race", (11, 7), (9, 8), {1, 4}),
        ("exposed", (11, 6), (11, 15), set()),
    ]:
        v = observe(CASES[name])
        for k, a in enumerate(actors):
            assert best(v, invariant(a, v, rng)) == (attack if k in use else original)


def test_protect_an_engineer_clearance_and_distinguish_two_blind_raids():
    from junqi.search.pursuit import adds_mine_risk

    assert adds_mine_risk(observe(CASES["mine"]), [(33, 5), (11, 6)])
    assert not adds_mine_risk(observe(CASES["race"]), [(11, 7), (9, 8)])
    assert not adds_mine_risk(observe(CASES["open"]), [(9, 7), (9, 8)])


def test_swaps_only_share_a_policy_at_the_same_masked_observation(monkeypatch):
    from scripts import pursuit_pairs as arena
    from scripts.pursuit_confirmation import PAIRS
    from scripts.pursuit_hybrid import DUEL

    observed = []

    def evaluate(v):
        observed.append(v)
        return {k: (k, v) for k in ("base", "rush", "roll", "clear", "hybrid")}

    def trace(number, board, first, roles, choose):
        v = observe(CASES["open" if not first else "mine"])
        return number, first, [choose(role, v)[0] for role in roles]

    monkeypatch.setattr(arena, "play", trace)
    for duels in [arena.DUELS, PAIRS, DUEL]:
        observed.clear()
        rows = arena.swaps((4, None), duels, evaluate)
        assert len(observed) == 2
        for name, (a, b) in duels.items():
            assert rows[name] == [
                (5, 0, [a, b]),
                (6, 1, [a, b]),
                (7, 0, [b, a]),
                (8, 1, [b, a]),
            ]
