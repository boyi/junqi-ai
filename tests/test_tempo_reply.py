"""Regression coverage for the simulated player, observing opponent and evaluator."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_attack_cost import army, fake
from test_rail_retreat import OLD, OWN, H, continuation
from test_rail_retreat import position as fifth
from test_reflection import NONE, OFFER, A, B, position

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import tempo_reply as net
from junqi.models.policy import Actor
from junqi.search import advance140, early, opening_vote
from junqi.search import observed_reply as obs
from junqi.search import tempo_draws as draws
from junqi.search.tree import Simulation
from scripts import (
    early_fit,
    rail_case,
    reflection_chase,
    tempo_fit,
    tempo_observer,
    tempo_paths,
    tempo_predict,
    tempo_results,
    tempo_risk,
    tempo_score,
)
from scripts.branch_audit import unchanged


@pytest.fixture
def actor():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        model = Actor(informed=True)
        model.search = SimpleNamespace(replies=Actor(informed=True))
    return model


def test_distillation_views_do_not_include_other_ranks_and_are_seat_stable(actor):
    v = fifth()
    x = net.inputs(actor, [v])
    assert v.history[-1][:4] == (1, 24, 39, 0)
    for seed in range(4):
        for args in unchanged(v, army(v, seed), 0, H):
            y = net.inputs(actor, [reconstruct(*args)])
            for actual, expected in zip(y, x, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="unmasked"):
        net.inputs(actor, [replace(v, board=v.board[:19] + (-7,) + v.board[20:])])


def test_training_observes_only_previous_plies_for_the_side_to_move():
    b = army(fifth(), 9)
    h = continuation(b, [OLD])
    g = {"first": 0, "board": b, "events": h}
    rows = list(tempo_fit.positions(g))
    assert len(rows) == 4
    assert rows[:-1] == list(tempo_fit.positions(dict(g, events=h[:-1])))
    for k, (v, i) in enumerate(rows, 1):
        side = h[k][0]
        assert v == reconstruct(private_setup(b, side), side, 0, h[:k])
        assert v.actions[i] == rotate(h[k][1:3], side)
    assert list(tempo_score.events(g, 1)) == rows[::2]
    assert list(tempo_score.events(g, 0)) == rows[1::2]
    other, first, line = tempo_predict.games.orient(b, 0, h, 1)
    assert (
        list(tempo_fit.positions({"first": first, "board": other, "events": line}))
        == rows
    )


def test_train_cannot_use_the_evaluation_group(monkeypatch):
    monkeypatch.setattr(
        tempo_fit.games, "stream", lambda path: iter([{"group": "175"}])
    )
    with pytest.raises(ValueError, match="unexpected"):
        list(tempo_fit.source("164", None))
    monkeypatch.setattr(
        tempo_fit.games, "stream", lambda path: iter([{"group": "164"}])
    )
    for fn in (
        tempo_score.records,
        tempo_paths.batches,
        tempo_results.source,
        tempo_observer.controls,
    ):
        with pytest.raises(ValueError):
            list(fn(None))


def test_masks_and_padding_do_not_change_the_result(actor):
    v = fifth()
    w = position()
    small = replace(v, actions=v.actions[:2])
    data = net.inputs(actor, [small, w])
    single = net.inputs(actor, [small])
    model = net.Policy()
    torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    scores = model(data)
    assert scores[0, 2:].isneginf().all()
    torch.testing.assert_close(scores[:1, :2], model(single), rtol=1e-5, atol=1e-5)
    idx = torch.tensor([0, 0])
    assert not tempo_fit.allowed(data, idx + torch.tensor([2, 0]))[0]


def test_train_reload_and_reject_wrong_groups_or_corrupt_weights(tmp_path, actor):
    data = list(
        tempo_fit.batches(
            actor,
            [
                (fifth(), fifth().actions.index(OLD)),
                (position(), position().actions.index(A)),
            ],
        )
    )
    _, model = next(tempo_fit.fit(data, [1]))
    info = tempo_fit.evaluate(model, data)
    assert info["n"] == 2 and info["blocked"] == 0
    path = tmp_path / "model"
    d = {"groups": early_fit.COHORTS, "epochs": 1, "state": model.state_dict()}
    torch.save(d, path)
    assert torch.equal(model(data[0][0]), tempo_fit.load(path)(data[0][0]))
    torch.save(dict(d, groups=("173",)), path)
    with pytest.raises(ValueError, match="groups"):
        tempo_fit.load(path)
    d["state"]["head.2.bias"].fill_(float("inf"))
    torch.save(d, path)
    with pytest.raises(ValueError, match="nonfinite"):
        tempo_fit.load(path)


def test_conditional_accuracy_includes_disallowed_human_labels(actor, monkeypatch):
    v = fifth()
    m = v.actions.index(OLD)
    x = net.inputs(actor, [v])

    class One:
        def __call__(self, data):
            return x.reply

    row = tempo_score.evaluate(actor, One(), [(v, m)])
    assert row["bomb"] == 1 and row["n"] == 1
    assert row["new"] == row["always"] == row["new_exact"]
    assert tempo_score.evaluate(actor, One(), [])["new_nll"] is None
    x.fast[0, m] = x.reply[0, m] = -torch.inf
    monkeypatch.setattr(net, "inputs", lambda *_: x)
    blocked = tempo_score.evaluate(actor, One(), [(v, m)])
    assert blocked["blocked"] == blocked["n"] == 1
    assert blocked["new_nll"] is None and blocked["new"] == 0


@pytest.mark.parametrize("use_draws", [False, True])
def test_simulated_both_players_only_see_a_private_view(actor, use_draws):
    v = fifth()
    sims = [Simulation(army(v, k), v.history) for k in range(2)]

    class Probe(net.Policy):
        def forward(self, x):
            assert not ((x.features[:, :, 0]).isnan()).any()
            return super().forward(x)

    policy = Probe()
    if use_draws:
        policy = draws.Draws(policy)
    for side in (0, 1, 0, 1):
        for s in sims:
            assert s.game.current_player() == side
            assert not any(-11 <= r < 0 for r in s.decision().board)
        if not sims[0].prefix:
            for s in sims:
                s.move(OLD)
        else:
            policy.advance(actor, sims)
    assert len(sims[1].prefix) == 4


def test_strata_share_ranks_but_never_another_board_choice():
    q = draws.levels(16, 7)
    assert sorted(int(16 * x) for x in q) == list(range(16))
    assert q == draws.levels(16, 7) and q != draws.levels(16, 8)
    x = torch.tensor([[2.0, 1.0, -torch.inf], [1.0, 2.0, -torch.inf]])
    assert draws.select(x, [0.1, 0.1]) == [0, 1]
    assert draws.select(x, [0.8, 0.8]) == [1, 0]
    assert draws.select(x, [0.999999999, 0.999999999]) == [1, 0]
    with pytest.raises(ValueError):
        draws.select(x, [1.0, 1.0])
    with pytest.raises(ValueError):
        draws.Draws(None).advance(None, [None])


def test_terminal_member_does_not_renumber_the_remaining_pairs(actor, monkeypatch):
    v = fifth()
    sims = [Simulation(army(v, k), v.history) for k in range(4)]
    for s in sims:
        s.move(OLD)
    sims[0].game = SimpleNamespace(is_terminal=lambda: True)
    observed = []

    def choose(x, q):
        observed.extend(q)
        return x.argmax(1).tolist()

    monkeypatch.setattr(draws, "select", choose)
    draws.Draws(net.Policy()).advance(actor, sims)
    a, b = draws.levels(2, 1)
    assert observed == [a, b, b] and len(sims[0].prefix) == 1


def test_online_weights_use_only_past_observations():
    choices = {name: {A: 0.2, B: 0.8} for name in obs.NAMES}
    choices["distill"] = {A: 0.9, B: 0.1}
    start = obs.initial()
    before = obs.mixture(start, choices)
    after = obs.update(start, choices, A)
    assert start == obs.initial()
    assert sum(after.values()) == pytest.approx(1)
    assert obs.mixture(after, choices)[A] > before[A]
    assert obs.update(start, choices, (0, 1)) == start
    assert tempo_observer.score({A: 1.0}, A)["brier"] == 0
    assert tempo_observer.score({A: 1.0}, B)["brier"] == 2
    with pytest.raises(ValueError):
        tempo_observer.score({A: 0.3}, A)


def test_observer_never_uses_opponents_move_before_predicting(monkeypatch):
    calls = []

    def predict(base, model, v, event):
        calls.append((v, tuple(event)))
        return {name: {(29, 34): 0.8, (24, 39): 0.2} for name in obs.NAMES}

    monkeypatch.setattr(obs, "predict", predict)
    a = tempo_observer.tally(None, None, OWN, 0, H)
    assert a["adaptive_hit"] == 1 and a["turns"] == 2
    assert calls[0][0] == reconstruct(OWN, 0, 0, [])
    assert calls[1][0] == reconstruct(OWN, 0, 0, H[:2])
    first = calls[0]
    calls.clear()
    tempo_observer.tally(None, None, OWN, 0, H[:1] + [[1, 28, 23, 0, -1, -1]])
    assert calls == [first]


def test_opponent_distribution_is_averaged_in_observer_coordinates():
    v = replace(fifth(), actions=(A, B))
    w = replace(v, actions=(B,))
    p = obs.pool([v, w], torch.tensor([[0.75, 0.25], [1.0, 0.0]]))
    assert p == {rotate(A, 1): 0.375, rotate(B, 1): 0.625}
    with pytest.raises(ValueError):
        list(obs.worlds(None, v, H[1], 2))


def test_observer_samples_agree_with_observed_results_and_hide_both_armies(
    actor, monkeypatch
):
    # No record or board is given to predict. Supply the same conditional samples
    # for different calls, then substitute a board with an impossible event.
    v = fifth()
    b = army(v, 0)
    last = reconstruct(OWN, 0, 0, H[:2])
    base = SimpleNamespace(actor=actor, base=SimpleNamespace(nets=None))

    def prior(ev, hist):
        assert hist == v.history[:3]
        return torch.full((25, 12), 1 / 12)

    actor.search.distribution = prior
    monkeypatch.setattr(obs, "distribution", lambda *args: torch.tensor([1.0]))
    monkeypatch.setattr(obs.matched, "complete", lambda *args, **kw: [b])
    views = list(obs.worlds(base, last, H[2], 1))
    assert views == [reconstruct(private_setup(b, 1), 1, 0, H[:3])]
    forecasts = obs.predict(base, net.Policy(), last, H[2], count=1)
    for p in forecasts.values():
        assert sum(p.values()) == pytest.approx(1.0)
        assert set(p) == {rotate(m, 1) for m in views[0].actions}
    actor.search.distribution = lambda *_: torch.full((25, 12), 1 / 12)
    with pytest.raises(ValueError):
        list(obs.worlds(base, last, [0, 39, 34, 3, -1, 1], 1))


def test_observer_mixture_cannot_access_next_event(monkeypatch):
    logs = []

    def predict(_base, _actor, v, e):
        logs.append((v, tuple(e)))
        return {k: {(29, 34): 0.6, (24, 39): 0.4} for k in obs.NAMES}

    monkeypatch.setattr(obs, "predict", predict)
    for seed in (2, 3):
        for own, seat, first, h in unchanged(fifth(), army(fifth(), seed), 0, H):
            # Canonicalize side one before entering the observer, like human().
            _, f, line = tempo_predict.games.orient(own, first, h, seat)
            tempo_observer.tally(None, None, own[::-1] if seat else own, f, line)
    assert len(logs) == 8 and logs == logs[:2] * 4


@pytest.mark.parametrize("sampled", [True, False])
def test_live_choice_and_later_plan_are_unchanged_across_substitutions(
    monkeypatch, sampled
):
    v = position()
    base = fake(A)
    policy = object()

    def forecast(_base, _models, bank, u, pair, *, policy):
        assert u == v and pair == (A, B)
        assert isinstance(policy, draws.Draws) == sampled
        return SimpleNamespace(public=((0, 0), (0.25, -0.1)))

    monkeypatch.setattr(opening_vote, "inspect", lambda *args: (OFFER, "offer"))
    monkeypatch.setattr(early, "forecast", forecast)
    bot = early.Player(
        base, [], None, policy=draws.Draws(policy) if sampled else policy
    )
    for seed in range(3):
        for args in unchanged(v, army(v, seed), 1, [reflection_chase.EVENT]):
            assert bot.step(*args) == (rotate(B, args[1]), NONE)
            assert bot.step(*args, advance140.State(warned=True))[0] == rotate(
                A, args[1]
            )
    base.step = lambda *_: (A, advance140.State(early=True))
    assert bot.step([], 0, 0, []) == (A, advance140.State(early=True))


def test_paired_policy_has_no_access_to_real_opposing_ranks_or_the_full_critic(
    actor, monkeypatch
):
    v = position()

    class Side:
        def advance(self, engine, sims):
            assert engine is actor
            for s in sims:
                if not s.game.is_terminal():
                    x = s.decision()
                    assert all(i >= 0 or i in (-12, -13) for i in x.board)
                    s.move(x.actions[0])

    def value(_model, views):
        assert all(all(i >= 0 or i in (-12, -13) for i in v.board) for v in views)
        return [0.5] * len(views)

    monkeypatch.setattr(early, "predict", value)
    monkeypatch.setattr(
        early.horizon, "estimate", lambda *_: pytest.fail("full critic")
    )
    vals, old, replies = early.rollout(
        actor,
        [SimpleNamespace(steps=(4, 8))],
        v,
        (A, B),
        [army(v, 1)],
        False,
        policy=Side(),
    )
    assert len(vals) == 2 and not old and not replies
    with pytest.raises(ValueError, match="masked"):
        early.rollout(actor, None, v, (A, B), [], False, policy=Side())


def test_report_requires_the_same_offer_and_a_valid_margin():
    a = {
        "reason": "offer",
        "key": ["172", 1, 0, 0],
        "offer": {"leader": A, "revision": B},
    }
    p = {"gains": [[0.1, 0], [0, 0]], "move": B, "seconds": 0.1, "archived": 16}
    merged = tempo_results.combine(a, dict(a, sampled=p))
    assert tempo_results.decision(a["offer"], merged["sampled"]) == "revision"
    for bad in (dict(a, key=["173", 1, 0, 0]), dict(a, offer={}), dict(a, distill=p)):
        with pytest.raises(ValueError):
            tempo_results.combine(a, dict(bad, sampled=p))
    for bad in (
        dict(p, gains=[]),
        dict(p, archived=17),
        dict(p, seconds=-1),
        dict(p, move=A),
        dict(p, gains=[[0, 0], [float("nan"), 0]]),
    ):
        with pytest.raises(ValueError):
            tempo_results.decision(a["offer"], bad)


def test_alternative_cannot_supply_the_control_score(monkeypatch):
    def row(*args):
        return {
            "moves": {"base": A, "leader": A, "revision": B},
            "scores": {"base": 0.0, "leader": 0.0, "revision": 1.0},
            "metrics": {"leader": {"bomb": 1}, "revision": {}},
        }

    monkeypatch.setattr(tempo_results.original, "audit", row)
    p = {"move": B, "gains": [[0, 1], [0, 1]], "seconds": 1, "archived": 16}
    choices = dict.fromkeys(tempo_results.METHODS, p)
    choices["long"] = dict(p, move=A, gains=[[0, 0], [0, 0]])
    result = tempo_results.audit({}, {}, choices)
    assert result["scores"]["long"] == 0.0 and result["scores"]["distill"] == 1.0
    assert (
        result["metrics"]["long"] == {"bomb": 1} and result["metrics"]["distill"] == {}
    )
    choices["distill"] = dict(p, archived=15)
    with pytest.raises(ValueError, match="draw count"):
        tempo_results.audit({}, {}, choices)


def test_paths_count_each_seat_once_and_stop_matching_at_first_error():
    b = army(fifth(), 5)
    h = continuation(b, [OLD])
    assert list(tempo_paths.active(b, h, 8)) == [2, 0]
    alt = continuation(b, [rail_case.MOVES[1]])
    counts = tempo_paths.tally(b, h, alt)
    assert counts["path3"] == 1 and counts["path5"] == 0
    assert counts["actual8"] == 1 and counts["forecast8"] == 0
    assert counts["overlap16"] == 0
    with pytest.raises(ValueError):
        tempo_paths.tally(b, h, h[1:])


def test_stratified_risk_uses_equal_numbers_for_both_starts(actor):
    v = fifth()
    starts = [(army(v, i), tuple(H[0][1:3])) for i in range(2)]
    results = list(tempo_risk.risks(actor, net.Policy(), starts))
    assert len(results) == 2
    assert all(
        len(p) == 2 and all(0 <= q <= 1 and q * 16 == int(q * 16) for q in p)
        for p in results
    )
    with pytest.raises(ValueError):
        list(tempo_risk.risks(actor, net.Policy(), starts[:1]))
