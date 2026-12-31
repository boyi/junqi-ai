"""Audit the clocks, matched outcomes, private views and offline agent."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import View, private_setup, reconstruct
from junqi.models import reserve as model
from junqi.models.choice_belief import distribution
from junqi.models.policy import encode
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import fit_reserve, reserve_search
from scripts import reserve_arena as arena
from scripts import reserve_games as games
from scripts.assault_games import BASE, BELIEF, blocks

MODEL = Path("configs/reserve124.json")
LOCAL = pytest.mark.skipif(
    not BASE.exists() or not BELIEF.exists(), reason="local models"
)


def fixture():
    b = [0] * 60
    b[58], b[30], b[25], b[26], b[32] = 12, 10, -13, -13, 7
    return View(tuple(b), (False,) * 60, 0, ((30, 25), (30, 26), (32, 27)))


def test_keep_defence_flag_and_mask():
    v = fixture()
    p = [0.6, 0.3, 0.1]
    assert model.pair(v, p) == (0, 2)
    assert model.pair(v, [0.6, 0.4, 0]) is None
    b = list(v.board)
    b[53] = -13
    assert model.pair(replace(v, board=tuple(b)), p) is None
    b[53], b[1] = 0, -12
    assert (
        model.pair(replace(v, board=tuple(b), actions=(*v.actions, (2, 1))), [*p, 0])
        is None
    )
    b[25] = -9
    with pytest.raises(ValueError, match="unmasked"):
        model.pair(replace(v, board=tuple(b)), p)
    with pytest.raises(ValueError):
        model.pair(v, p[:1])


def test_same_piece_moves_after_a_kill():
    v = fixture()
    b = list(v.board)
    b[25], b[30], b[35] = 0, -13, 10
    moved = [False] * 60
    moved[30] = True
    u = replace(
        v,
        board=tuple(b),
        moved=tuple(moved),
        actions=((35, 30), (32, 27)),
        history=((1, 25, 30, 1, 3, -1, -1),),
    )
    assert model.pair(u, [0.9, 0.1]) is None
    moved[30], moved[25] = False, True
    b[25], b[30] = -13, 0
    after = replace(
        u,
        board=tuple(b),
        moved=tuple(moved),
        actions=((35, 25), (32, 27)),
        history=u.history + ((0, 32, 27, 0, 7, -1, -1), (1, 30, 25, 0, 0, -1, -1)),
    )
    assert not model.speculative(after, (35, 25))


def test_deadline_counts_own_turns_even_across_opening_boundary():
    p = [0.6, 0.3, 0.1]

    def ask(t, until, mode=4):
        v = replace(fixture(), history=((0, 32, 27, 0, 7, -1, -1),) * t)
        return model.defer(v, p, None, mode, until)

    assert ask(39, None) == (2, 47)
    assert ask(40, None) == (None, None)
    assert ask(45, 47) == (2, 47)
    assert ask(47, 47) == (None, 47)
    assert ask(3, None, 0) == (None, 3)
    assert ask(5, 3) == (None, 3)
    assert ask(7, None, 1) == (2, 9)
    assert ask(9, 9) == (None, 9)


def test_restore_and_tie():
    state = json.loads(MODEL.read_text())
    rng = torch.random.get_rng_state()
    net = model.restore(state)
    assert torch.equal(rng, torch.random.get_rng_state())
    x = torch.zeros((4, model.WIDTH))
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        for bias, index in [([0, 0], 0), ([1, 1], 1), ([-1, 1], 2)]:
            net.body[-2].bias.copy_(torch.tensor(bias))
            assert net.options(x).tolist() == [index] * 4
    state["body.4.bias"][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        model.restore(state)


def test_labels_and_mirror_partition(tmp_path):
    b = next(blocks("train", 32, 12409))[0][2]
    c = {
        "first": 0,
        "side": 0,
        "t": 4,
        "x": [0] * model.WIDTH,
        "scores": [0, 0.5, 0.5],
        "diverged": False,
    }
    f = tmp_path / "sample"

    def write():
        f.write_text(json.dumps({"board": b, "cases": [c]}))

    write()
    seen = set()
    x, y = fit_reserve.read(f, "train", seen)
    with pytest.raises(ValueError, match="overlap"):
        fit_reserve.read(f, "train", seen)
    with pytest.raises(ValueError, match="split"):
        fit_reserve.read(f, "test", set())
    c.update(scores=[1, 1, 0], diverged=True)
    write()
    other, z = fit_reserve.read(f, "train", set())
    assert x.equal(other) and not y.equal(z)
    c.update(diverged=False)
    write()
    with pytest.raises(ValueError, match="bad rollout"):
        fit_reserve.read(f, "train", set())


@LOCAL
def test_option_labels_match_independent_full_games_in_both_seats():
    arena.setup()
    games.setup()
    group = next(arena.blocks("dev", 32, 12402))[:8]
    rows = games.batch(group)
    modes = model.HORIZONS
    direct = arena.play(group, 0, modes, gates=False)
    swapped = arena.play(group, 1, modes, gates=False)
    for (a, d), (b, e) in zip(direct, swapped, strict=True):
        arena.verify(a, b)
        assert d == e
    changes = []
    for k, r in enumerate(rows):
        for case in r["cases"]:
            if case["side"]:
                continue
            i = (2 * k + case["first"]) * 3
            paths = direct[i : i + 3]
            assert [arena.points(a) for a, _ in paths] == case["scores"]
            assert [d for _, d in paths] == [[case["t"], h] for h in modes]
            changes.append(paths[1][0]["events"] != paths[2][0]["events"])
            assert changes[-1] == case["diverged"]
    assert any(changes) and not all(changes)


@LOCAL
def test_private_choice_same_after_substitution_and_rotation():
    arena.setup()
    games.setup()
    item = next(blocks("dev", 32, 12402))[0]
    record = games.arena.play_batch([item[2]], "plain")[0]
    actor = arena.player.actor
    v, case = games.first(record, 0, actor)
    own = private_setup(item[2], 0)
    events = record["events"][: case["t"]]
    swapped = reconstruct(own[::-1], 1, 1, [reverse(e) for e in events])
    assert swapped == v

    def choice(u):
        p = actor(encode([u], informed=True))[0].softmax(0).tolist()
        x = model.inputs(u, p, model.pair(u, p))
        return p, x, model.defer(u, p, arena.player.duration, "learned", None)

    reference = choice(v)
    assert reference[1] == case["x"]
    assert choice(swapped) == reference
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, [[1.0] * 12 for _ in range(25)])
    worlds = complete(
        v,
        sampler,
        distribution(arena.player.belief, v.history).tolist(),
        seed=12461,
        count=12,
    )
    assert len({tuple(b) for b in worlds}) > 1
    for b in worlds:
        other = Simulation(b, v.history).decision()
        assert other == v and choice(other) == reference


@LOCAL
@pytest.mark.parametrize("broad", [False, True])
def test_playable_agent_matches_batch_in_both_seats(broad):
    arena.setup()
    group = next(blocks("dev", 32, 12402))[:3]
    from junqi.agents.reserve import Player

    agent = Player(broad=broad)
    for seat in (0, 1):
        for r, offer in arena.play(group, seat, (agent.mode,)):
            own = private_setup(r["initial"], seat)
            state = None
            for t, e in enumerate(r["events"]):
                if e[0] == seat:
                    m, state = agent.step(own, seat, r["first"], r["events"][:t], state)
                    assert m == tuple(e[1:3])
            assert state.until == (offer[0] + 2 * offer[1] if offer else None)


def test_search_veto_cannot_arm_a_later_deferral(monkeypatch):
    class Base:
        actor = None

    trial = reserve_search.Trial(Base(), None)
    monkeypatch.setattr(reserve_search, "neural_prior", lambda *args: [0.6, 0.3, 0.1])
    monkeypatch.setattr(reserve_search, "defer", lambda *args: (2, 8))
    monkeypatch.setattr(reserve_search, "Defence", lambda v: None)
    monkeypatch.setattr(reserve_search, "safe_replacement", lambda *args: None)
    assert trial.propose(fixture(), (30, 25), None) == (None, 0)
    assert trial.propose(fixture(), (30, 25), 8) == (None, 8)


def defended():
    # 119 control 40. No opponent ranks, even in this retrospective fixture.
    own = [0] * 30 + [
        2,
        1,
        2,
        1,
        5,
        3,
        0,
        10,
        0,
        10,
        4,
        3,
        0,
        7,
        2,
        7,
        0,
        6,
        0,
        8,
        9,
        11,
        4,
        3,
        1,
        11,
        12,
        11,
        5,
        6,
    ]
    events = [
        [0, 37, 38, 0, -1, -1],
        [1, 25, 30, 1, -1, -1],
        [0, 34, 29, 2, -1, -1],
        [1, 30, 31, 1, -1, -1],
    ]
    return reconstruct(own, 0, 0, events)


def test_stationary_defender_is_not_an_unseen_piece():
    v = defended()
    assert not v.moved[29] and v.board[29] == -13
    e = Evidence(v.history)
    assert e.kills[e.at[29]] == 1
    p = [0.8 if m == (39, 29) else 0.2 / (len(v.actions) - 1) for m in v.actions]
    assert model.pair(v, p)
    assert model.defer(v, p, None, "unseen", None) == (None, 4)
    assert model.defer(v, p, None, "unseen", 8) == (None, 8)


@LOCAL
def test_first_loss_preserves_searched_counterattack():
    arena.setup()
    v = defended()
    p = arena.player.actor(encode([v], informed=True))[0].softmax(0).tolist()
    assert v.actions[p.index(max(p))] == (39, 29)
    k, until = model.defer(v, p, arena.player.duration, "learned", None)
    assert k is not None and until == 6
    assert model.defer(v, p, arena.player.duration, "unseen", None) == (None, 4)
