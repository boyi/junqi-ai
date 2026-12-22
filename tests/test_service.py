import random
from pathlib import Path

import pytest
import torch

from junqi._engine import Game
from junqi.duel import duel
from junqi.envs.game import Memory, bucket, deal, private_setup, replay
from junqi.models.belief import possibilities
from junqi.web.service import Service


def test_rank_constraints_follow_mover():
    event = (1, 25, 30, 1, 4, -1, -1)
    later = (1, 30, 31, 0, 0, -1, -1)
    assert possibilities([event, later])[31] == [5, 6, 7, 8, 9]
    assert possibilities([(1, 25, 30, 1, 2, -1, -1), later])[31] == list(range(3, 10))


def test_no_identity_ruled_out_in_error():
    rng = random.Random(7)
    for _ in range(8):
        b = deal(rng, "dev")
        assert (
            bucket(b[30:]) == bucket(sum([b[i : i + 5][::-1] for i in range(30, 60, 5)], [])) == 8
        )
        g = Game(b, 0)
        mem = [Memory(private_setup(b, s), s, 0) for s in (0, 1)]
        while not g.is_terminal():
            e = g.step(rng.choice(g.get_legal_actions()))
            for side, m in enumerate(mem):
                m.push(e)
                if g.is_terminal():
                    continue
                truth = g.get_global_state()[0]
                truth = [-x for x in truth[::-1]] if side else truth
                known = possibilities(m.history)
                assert all(-t in known[i] for i, t in enumerate(truth) if t < 0)


@pytest.mark.parametrize("side", [0, 1])
def test_local_match_privacy(tmp_path, side):
    torch.set_num_threads(1)
    api = Service(tmp_path)
    assert "TACTIC-001" in api.catalog()["models"]
    s = api.handle(dict(op="new", model="TACTIC-001", side=side, first=1 - side))
    token = s["token"]
    assert s["cells"].count(-13) == 25
    assert "opening" not in s
    assert all(s["cells"][k] == -13 for k in s["beliefs"])
    with pytest.raises(ValueError):
        api.handle(dict(op="swap", token=token, action=[0, 59]))
    swap = [25, 26] if side else [30, 31]
    arranged = api.handle(dict(op="swap", token=token, action=swap, reveal=True))
    assert "opening" not in arranged
    s = api.handle(dict(op="begin", token=token, reveal=True))
    assert len(s["events"]) == 1 and not s["result"]
    rng = random.Random(111)
    while not s["result"]:
        assert "opening" not in s
        assert not any(-11 <= t < 0 for t in s["cells"])
        assert s["turn"] == side
        s = api.handle(dict(op="move", token=token, action=rng.choice(s["legal"])))
    assert s["opening"] == arranged["cells"]
    full = api.handle(dict(op="show", token=token, reveal=True))
    assert -13 not in full["cells"] and -13 not in full["opening"]
    game = Game([x * (1 - 2 * side) for x in full["opening"]], 1 - side)
    for event in full["events"]:
        assert game.step(tuple(event[1:3])) == event
    assert game.result() == s["result"]
    assert game.get_observation(side)[0] == s["cells"]
    assert api.handle(dict(op="show", token=token))["opening"] == arranged["cells"]


def test_review_hides_opponent(tmp_path):
    duel("rule", "random", 2, 22, tmp_path / "games")
    api = Service(tmp_path)
    api.catalog()
    req = dict(op="review", log="games", game=1, ply=0, side=0, model="TACTIC-001")
    red = api.handle(req)
    assert red["cells"].count(-13) == 25
    assert sum(x[-1] for x in red["choices"]) == 1
    assert sum(x[2] for x in red["choices"]) == pytest.approx(1)
    assert not api.handle(req | {"side": 1})["choices"]
    assert api.handle(req | {"reveal": True})["choices"] == red["choices"]
    assert api.handle(req | {"ply": red["total"]})["result"]


@pytest.mark.parametrize(
    "game,step,side,target,rank,alternative",
    [
        (1, 38, 0, 1, 12, (6, 1)),
        (2, 32, 0, 51, 9, (50, 51)),
        (3, 35, 0, 51, 1, (15, 51)),
        (4, 35, 0, 6, 11, None),
        (5, 34, 1, 58, 12, (53, 58)),
    ],
)
def test_tactic_003_cases(game, step, side, target, rank, alternative):
    api = Service(Path(__file__).resolve().parents[1] / "examples")
    api.catalog()
    log = "TACTIC-003-cases"
    frame = api.review(dict(log=log, game=game, ply=step - 1, side=side, model="rule"))
    assert frame["cells"][target] == -13
    assert frame["beliefs"][target] == [rank]
    record, _ = api.read(log, game)
    before = replay(record, step - 1)
    if alternative is None:
        # The marshal already died on this unmoved mine. The platoon also loses.
        assert record["events"][step - 1][1:4] == [5, target, 2]
        return
    assert record["events"][step][3] == 4
    event = before.step(alternative)
    if rank == 12:
        assert before.result() == (side, "flag")
    else:
        assert event[3] == 3
        own_flag = record["initial"].index(12 if side == 0 else -12)
        assert all(dst != own_flag for _, dst in before.get_legal_actions())
