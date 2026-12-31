"""No hidden opponent data in the regression positions or in the comparison."""

import json
from dataclasses import replace

import pytest
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.models import regroup as model
from junqi.models.choice_belief import distribution
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import fit_regroup
from scripts import regroup_eval as evaluation
from scripts import regroup_games as games
from scripts import regroup_search as search
from scripts.assault_games import BASE, BELIEF, blocks

LOCAL = pytest.mark.skipif(
    not BASE.exists() or not BELIEF.exists(), reason="local assets"
)

CASES = [
    {
        "own": [
            5,
            6,
            4,
            1,
            5,
            3,
            0,
            2,
            0,
            10,
            8,
            9,
            0,
            3,
            10,
            1,
            0,
            7,
            0,
            4,
            7,
            11,
            6,
            2,
            1,
            11,
            12,
            11,
            3,
            2,
        ],
        "first": 0,
        "prefix": [
            [0, 41, 36, 0, -1, -1],
            [1, 14, 13, 0, -1, -1],
            [0, 30, 25, 1, -1, -1],
            [1, 20, 25, 1, -1, -1],
            [0, 34, 29, 1, -1, -1],
            [1, 24, 29, 3, -1, -1],
            [0, 39, 24, 0, -1, -1],
            [1, 19, 23, 0, -1, -1],
        ],
        "old": [24, 14],
        "other": [36, 30],
        "staged": True,
    },
    {
        "own": [
            3,
            1,
            4,
            1,
            3,
            8,
            0,
            10,
            0,
            10,
            7,
            9,
            0,
            6,
            2,
            3,
            0,
            6,
            0,
            7,
            5,
            11,
            5,
            2,
            1,
            11,
            12,
            11,
            2,
            4,
        ],
        "first": 1,
        "prefix": [
            [1, 27, 32, 1, -1, -1],
            [0, 37, 32, 3, -1, -1],
            [1, 22, 27, 0, -1, -1],
            [0, 40, 36, 0, -1, -1],
            [1, 18, 23, 0, -1, -1],
            [0, 36, 32, 0, -1, -1],
            [1, 27, 32, 3, -1, -1],
            [0, 39, 38, 0, -1, -1],
            [1, 20, 21, 0, -1, -1],
        ],
        "old": [38, 32],
        "other": [41, 36],
        "staged": False,
    },
    {
        "own": [
            2,
            1,
            9,
            4,
            7,
            10,
            0,
            3,
            0,
            10,
            2,
            4,
            0,
            1,
            3,
            6,
            0,
            6,
            0,
            7,
            5,
            11,
            3,
            8,
            2,
            11,
            12,
            11,
            5,
            1,
        ],
        "first": 1,
        "prefix": [
            [1, 27, 32, 2, -1, -1],
            [0, 32, 36, 0, -1, -1],
            [1, 22, 27, 0, -1, -1],
            [0, 34, 29, 1, -1, -1],
            [1, 24, 29, 3, -1, -1],
            [0, 39, 24, 0, -1, -1],
            [1, 27, 21, 0, -1, -1],
        ],
        "old": [24, 23],
        "other": [36, 32],
        "staged": True,
    },
]


def test_reversal_and_load():
    state = json.loads(evaluation.MODEL.read_text())
    seed = torch.random.get_rng_state()
    net = model.restore(state)
    assert torch.equal(seed, torch.random.get_rng_state())
    x = torch.randn(10, 2, model.WIDTH, generator=torch.Generator().manual_seed(31))
    assert torch.allclose(net(x), -net(x.flip(1)), atol=1e-6)
    assert not net.prefer([x[2, 0].tolist()] * 2)
    state["value.0.bias"][0] = float("inf")
    with pytest.raises(ValueError, match="nonfinite"):
        model.restore(state)


def test_labels_excluded_and_splits_checked(tmp_path):
    c = {"first": 0, "t": 8, "x": [[0] * model.WIDTH] * 2, "scores": [0, 1]}
    b = next(blocks("train", 32, 12501))[0][2]
    f = tmp_path / "data"

    def write():
        f.write_text(json.dumps({"board": b, "cases": [c]}))

    write()
    seen = set()
    x, y = fit_regroup.read(f, "train", seen)
    with pytest.raises(ValueError, match="split"):
        fit_regroup.read(f, "train", seen)
    with pytest.raises(ValueError, match="split"):
        fit_regroup.read(f, "test", set())
    c["scores"] = [1, 0.5]
    write()
    z, w = fit_regroup.read(f, "train", set())
    assert x.equal(z) and not y.equal(w)
    c["t"] = 7
    write()
    with pytest.raises(ValueError, match="invalid"):
        fit_regroup.read(f, "train", set())


def test_missing_initiative_and_duplicate_pairs():
    a = {"n": 0, "first": 0, "setup": "a"}
    b = dict(a, first=1)
    evaluation.validate([a, b])
    for group in ([], [a], [a, a], [a, b, dict(a, n=1), dict(b, n=1)]):
        with pytest.raises(ValueError):
            evaluation.validate(group)


def test_repeat_and_guard():
    r = CASES[0]
    v = reconstruct([0] * 30 + r["own"], 0, r["first"], r["prefix"])
    old = tuple(r["old"])
    assert model.repeat(v, old)
    assert not model.repeat(v, (old[0], v.board.index(-13)))
    assert not model.repeat(replace(v, history=()), old)
    assert not model.repeat(replace(v, history=v.history * 6), old)
    one = [float(a == old) for a in v.actions]
    assert model.offer(v, old, one) is None
    with pytest.raises(ValueError, match="prior"):
        model.offer(v, old, one[:-1])
    b = list(v.board)
    b[0] = -5
    with pytest.raises(ValueError, match="unmasked"):
        model.offer(replace(v, board=tuple(b)), old, one)
    assert model.switch("staged", None, [], True)
    assert not model.switch("staged", None, [], False)
    with pytest.raises(ValueError, match="policy"):
        model.switch("other", None, [], False)


@LOCAL
@pytest.mark.parametrize("n", [0, 1, 2])
def test_replies_survive_rotation_and_hidden_reassignment(n):
    games.arena.setup()
    actor = games.arena.player.actor
    r = CASES[n]
    old = tuple(r["old"])
    own = [0] * 30 + r["own"]
    v = reconstruct(own, 0, r["first"], r["prefix"])
    swapped = reconstruct(
        own[::-1], 1, r["first"] ^ 1, [reverse(e) for e in r["prefix"]]
    )
    d = search.proposal(actor, v, old)
    assert swapped == v and d == search.proposal(actor, swapped, old)
    assert d["moves"] == [old, tuple(r["other"])]
    assert all(len(x) == model.WIDTH for x in d["x"])
    ev = Evidence(v.history, stable_sampling=True)
    boards = complete(
        v,
        Sampler(ev, [[1.0] * 12 for _ in range(25)]),
        distribution(games.arena.player.belief, v.history).tolist(),
        seed=12508,
        count=12,
    )
    assert len(set(map(tuple, boards))) == 12
    for b in boards:
        u = Simulation(b, v.history).decision()
        assert u == v and search.proposal(actor, u, old) == d


@LOCAL
def test_three_real_search_prefixes_in_both_seats():
    from junqi.envs.game import rotate

    search.setup()
    for r in CASES:
        for seat in (0, 1):
            bot = search.Trial(search.reserve.player, mode="staged")
            own = ([0] * 30 + r["own"])[:: -1 if seat else 1]
            events = [list(reverse(e)) if seat else e for e in r["prefix"]]
            state = None
            for t in range(r["first"], len(events) + 1, 2):
                move, state = bot.step(own, seat, r["first"] ^ seat, events[:t], state)
                if t < len(events):
                    assert move == tuple(events[t][1:3])
                else:
                    assert rotate(move, seat) == tuple(
                        r["other" if r["staged"] else "old"]
                    )
            assert len(bot.trace) == 1 and bot.trace[0]["staged"] == r["staged"]


@LOCAL
def test_both_outcomes_agree_with_live_full_game_policy():
    from junqi.agents.regroup import Player

    games.arena.setup()
    group = next(blocks("dev", 32, 12502))[:5]
    for seat in (0, 1):
        rows = games.play(group, seat)
        assert any(d for _, _, d in rows)
        for mode in evaluation.MODES:
            agent = Player(mode=mode)
            for a, b, d in rows:
                use = d is not None and model.switch(
                    mode, agent.net, d["x"], d["staged"]
                )
                line = b if use else a
                state = None
                own = private_setup(line["initial"], seat)
                for t, e in enumerate(line["events"]):
                    if e[0] != seat:
                        continue
                    m, state = agent.step(
                        own, seat, line["first"], line["events"][:t], state
                    )
                    assert m == tuple(e[1:3])
                assert state.used == bool(d)


def test_near_tie_uses_one_view_and_leaves_padding_untouched(monkeypatch):
    from scripts import reserve_arena

    class Small:
        actions = ((1, 2), (2, 3))

    a, b = Small(), Small()
    decisions = []

    def encode(views, *, informed):
        assert informed and views == [a]
        decisions.append(views[0])
        return views

    monkeypatch.setattr(reserve_arena, "encode", encode)
    logits = torch.tensor(
        [[11.5737705, 11.5737715, -torch.inf], [1.0, 0.99, -torch.inf]]
    )

    def actor(_):
        return torch.tensor([[11.5737715, 11.5737705]])

    assert logits[0].argmax().item() == 1
    reserve_arena.resolve_ties(actor, [a, b], logits)
    assert decisions == [a]
    assert logits[0].argmax().item() == 0 and logits[1, 0] == 1
    assert logits[:, 2].isneginf().all()


def test_resume_rebuilds_pending_on_own_turns_only():
    from scripts.regroup_transfer import Resume

    class Plan:
        actor = None

        def step(self, own, side, first, events, pending):
            assert first == 0 and side == 1
            assert pending == {1: None, 3: 1, 5: 3}[len(events)]
            return (1, 2), len(events)

    events = [[n % 2, 1, 2, 0, -1, -1] for n in range(5)]
    wrapper = Resume(Plan(), 5)
    assert wrapper.step([], 1, 0, events) == ((1, 2), 5)
    events[3][1] = 4
    with pytest.raises(ValueError, match="replay"):
        wrapper.step([], 1, 0, events)


def test_old_guard_and_current_offer_are_distinct():
    class Plan:
        actor = None

        def step(self, own, side, first, events, pending):
            return (39, 24), search.reserve.Pending(None, 8)

    # A rejected earlier offer must not count as a new staging action.
    v = CASES[0]
    own = [0] * 30 + v["own"]
    trial = search.Trial(Plan())
    assert trial.step(own, 0, 0, v["prefix"][:6])[1].staged
    _, s = trial.step(
        own, 0, 0, v["prefix"][:6], search.State(search.reserve.Pending(None, 4))
    )
    assert not s.staged
