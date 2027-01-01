"""Deterministic unit and game tests. No trained models or volunteer records."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models import aftermath as model
from junqi.search import advance140, aftermath, margin
from junqi.search import aftermath_watch as watch
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import Sampler, opening
from scripts import aftermath_eval as audit
from scripts import aftermath_fit as fit
from scripts import aftermath_probe as probe
from scripts import aftermath_rows as data
from scripts import aftermath_watch as games
from scripts.branch_audit import unchanged
from scripts.margin_rows import unpack


def case(n=41):
    r = next(
        row
        for row in json.loads(Path(__file__).with_name("raid_gaps.json").read_text())
        if row["game"] == n
    )
    s = r["offer"]
    s["own"] = [0] * 30 + s["own"]
    v, q = unpack(r)
    return s, v, q


def actor():
    return SimpleNamespace(
        search=SimpleNamespace(distribution=lambda *_: torch.ones(25, 12) / 12)
    )


@pytest.mark.parametrize("n", [41, 51, 56, 85])
def test_reply_union_and_features_stay_fixed_in_both_seats_under_hidden_substitutions(
    n,
):
    s, v, q = case(n)
    nets = [model.Net().eval()]
    bot = actor()
    arms, pred = aftermath.compare(bot, nets, v, q)
    rng = Random(161)
    sampler = Sampler(Evidence(v.history), [[1.0] * 12 for _ in ORIGINS])
    for _ in range(2):
        b = opening(v)
        for i, rank in sampler.draw(rng).items():
            b[i] = -rank
        for args in unchanged(v, b, s["first"], s["prefix"]):
            alt, forecast = aftermath.compare(bot, nets, reconstruct(*args), q)
            assert forecast == pred
            for m, x, z in zip((q.old, q.new), arms, alt, strict=True):
                assert (
                    x.state == z.state
                    and x.actions == z.actions
                    and torch.equal(x.rows, z.rows)
                )
                assert audit.available(b, s["first"], s["prefix"], m) <= set(x.actions)


def test_railroad_through_the_vacated_brigade_is_a_new_branch():
    _, v, q = case()
    before, after = [aftermath.encode(actor(), v, m) for m in (q.old, q.new)]
    assert q.new == (45, 46)
    assert (40, 45) in before.actions and (40, 50) not in before.actions
    x = after.rows[after.actions.index((40, 50)), -12:]
    assert x[0] == 1 and x[2] == 0 and x[3] == 1
    assert x[6] == 1 and x[9] == 1
    # The previous position has an immediate unanswered capture on J1.
    assert before.rows[before.actions.index((40, 45)), -7] == 1


def test_public_only_and_empty_union_is_a_blockade_win(monkeypatch):
    _, v, q = case()
    b = list(v.board)
    b[40] = -8
    with pytest.raises(ValueError, match="unmasked"):
        aftermath.encode(None, replace(v, board=tuple(b)), q.old)
    with pytest.raises(ValueError, match="distinct"):
        aftermath.compare(None, None, v, margin.Offer(q.old, q.old))
    monkeypatch.setattr(
        aftermath.rival, "encode", lambda *a: ((), torch.empty((0, 76)))
    )
    x = aftermath.encode(actor(), v, q.new)
    out = model.estimate([model.Net().eval()], x)
    assert out["reply"] == [1, 0, 0, 0] and not out["prob"]
    with pytest.raises(ValueError, match="frozen"):
        model.estimate([model.Net()], x)


def test_probabilities_are_segmented_and_forecasts_are_order_invariant():
    net = model.Net().eval()
    state = torch.randn(2, model.STATIC)
    x = torch.randn(4, model.WIDTH)
    groups = torch.tensor([0, 1, 1, 1])
    mask = torch.tensor([[True, False, False], [True, True, True]])
    out = net(state, x, groups, mask)
    weight = out.logits.softmax(1)
    assert weight[0].tolist() == [1, 0, 0]
    assert torch.allclose(out.reply[1], weight[1] @ out.local[1:].sigmoid())
    assert torch.allclose(out.uniform[1], out.local[1:].sigmoid().mean(0))
    alt = net(state, x[[0, 3, 2, 1]], groups, mask)
    assert torch.allclose(alt.reply, out.reply)
    x[0] = 500
    assert torch.equal(net(state, x, groups, mask).reply[1], out.reply[1])


def test_training_loss_uses_the_observed_reply_only_after_forecasting():
    table = fit.Table.__new__(fit.Table)
    table.state = torch.randn(2, model.STATIC)
    table.rows = torch.randn(5, model.WIDTH)
    table.y = torch.tensor([[1.0, 0, 1, 0], [0.0, 1, 0, 1]])
    table.weight = torch.ones(2)
    table.size = torch.tensor([2, 3])
    table.chosen = torch.tensor([0, 1])
    table.offset = torch.tensor([0, 2])
    ids = torch.tensor([1, 0])
    net = model.Net().eval()
    orig = net(*table.batch(ids))
    table.chosen[:] = torch.tensor([1, 2])
    table.y = 1 - table.y
    assert torch.equal(net(*table.batch(ids)).reply, orig.reply)
    fit.loss(table, ids, net).backward()
    for layer in (net.choice, net.conditional, net.direct):
        assert layer[-1].weight.grad.abs().sum() > 0


def test_loss_and_rear_arrival_labels_use_the_correct_windows():
    s, v, q = case()
    old = [[0, *q.old, 0, -1, -1], [1, 40, 45, 1, -1, -1]]
    alt = [[0, *q.new, 0, -1, -1], [1, 40, 50, 1, -1, -1]]
    assert data.labels(v, s, old, 0.5) == (0.5, True, False, False)
    assert data.labels(v, s, alt, 0) == (0, False, True, False)
    assert not data.pressure(alt + [[0, 51, 50, 3, -1, -1]], 1)
    repeated = [[0, 9, 10, 0], [1, 20, 25, 0]] * 4
    assert data.pressure(repeated + [[0, 10, 9, 0]], 0)
    assert not data.pressure(repeated + [[0, 10, 9, 0], [1, 8, 9, 1]], 0)
    assert not data.pressure(repeated + alt, 1)


@pytest.mark.parametrize(
    "after,ok",
    [
        ((0.5, 0.1, 0.22, 0.2), True),
        ((0.5, 0.1, 0.3, 0.2), False),
        ((0.4, 0.1, 0.2, 0.2), False),
        ((0.5, 0.1, 0.2, 0.1), False),
        ((0.5, 0.41, 0.2, 0.2), False),
    ],
)
def test_guarded_choices_require_all_four_targets(after, ok):
    assert (
        model.select([{"reply": [0.5, 0.5, 0.2, 0.2]}, {"reply": after}], "guarded")
        is ok
    )


@pytest.mark.parametrize("pending,post", [(False, False), (True, False), (False, True)])
def test_keep_watching_after_a_rejection_and_never_change_pending_plans(
    monkeypatch, pending, post
):
    s, _, q = case()
    prior = margin.State(advance140.State(warned=pending))
    after = advance140.State(early=post)
    base = SimpleNamespace(
        actor=None, step=lambda _, seat, *a: (rotate(q.old, seat), after)
    )
    player = watch.Watch(base, None)
    for seat in (0, 1):
        args = (
            s["own"][::-1] if seat else s["own"],
            seat,
            s["first"] ^ seat,
            list(map(reverse, s["prefix"])) if seat else s["prefix"],
        )
        votes = iter([None, watch.Alert(q.new, (), ())])
        monkeypatch.setattr(watch, "choose", lambda *a, votes=votes: next(votes))
        assert player.step(*args, prior) == (
            rotate(q.old, seat),
            margin.State(after, False),
        )
        m, z = player.step(*args, prior)
        assert rotate(m, seat) == (q.old if pending or post else q.new)
        assert z == margin.State(after, True)
        assert player.step(*args, z) == (rotate(q.old, seat), z)


def test_online_calibration_waits_for_recapture_and_resets_each_game():
    miss = probe.Tempo()
    hit = probe.Tempo()
    first = miss.forecast([], 0.5)
    assert first == pytest.approx(0.5) and hit.forecast([], 0.5) == first
    h = [[0, 20, 25, 0], [1, 30, 35, 0]] * 3 + [[0, 20, 25, 0], [1, 40, 50, 1]]
    assert miss.forecast(h, 0.5) == first == hit.forecast(h, 0.5)
    assert miss.forecast(h + [[0, 51, 50, 3]], 0.5) < first
    assert hit.forecast(h + [[0, 51, 52, 0]], 0.5) > first
    assert probe.Tempo().forecast([], 0.5) == first


def test_online_mixture_learns_only_from_the_past_reply():
    mix = probe.Trust()
    probs = [0.9, 0.1]
    first, p = mix.mix(probs)
    assert first == pytest.approx(0.5) and sum(p) == pytest.approx(1)
    mix.update(probs, 1)
    assert mix.mix(probs)[0] < first
    assert probe.Trust().mix(probs)[0] == first


def test_known_commander_still_wins_the_brigade_after_the_spurious_diversion(
    monkeypatch,
):
    s, v, q = case()
    diversion = (49, 19)
    assert diversion in v.actions
    assert margin.certain(v, diversion)
    assert not watch.backed(actor(), v, q.old, diversion)
    # The direct retreat clears the certain capture but a higher rear
    # incursion forecast can still disqualify it in the neural filter.
    assert watch.backed(actor(), v, q.old, q.new)
    bot = SimpleNamespace(
        actor=actor(),
        step=lambda _, seat, *a: (rotate(q.old, seat), advance140.State()),
    )
    monkeypatch.setattr(watch, "choose", lambda *a: watch.Alert(diversion, (), ()))
    for seat in (0, 1):
        args = (
            s["own"][::-1] if seat else s["own"],
            seat,
            s["first"] ^ seat,
            list(map(reverse, s["prefix"])) if seat else s["prefix"],
        )
        assert watch.Watch(bot, []).step(*args)[0] == rotate(diversion, seat)
        m, state = watch.Watch(bot, [], strict=True).step(*args)
        assert m == rotate(q.old, seat) and state.used


@pytest.mark.parametrize("game,after", [("33", (0, 1, 0, 0)), ("91", (1, 0, 1, 1))])
def test_lower_unanswered_capture_rate_can_hide_the_same_loss_or_worse(game, after):
    s = json.loads(Path(__file__).with_name("aftermath_gaps.json").read_text())[game]
    s["own"] = [0] * 30 + s["own"]
    v = reconstruct(s["own"], 0, s["first"], s["prefix"])
    for line in (s["old"], s["new"]):
        assert tuple(line[0][1:3]) in v.actions
    assert data.labels(v, s, s["old"], 1)[1] and not data.labels(v, s, s["new"], 0)[1]
    assert games.casualties(s, s["old"]) == (1, 0, 0, 0)
    assert games.casualties(s, s["new"]) == after
