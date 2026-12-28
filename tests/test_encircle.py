"""Use the referee for counterexamples independent of the Rust proof search."""

import json
from itertools import product
from pathlib import Path
from random import Random

import pytest
import torch
from junqi._engine import closing_lines

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search import encircle
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.search.short_plan import plan
from scripts.build_verified import build
from scripts.closing_replay import validate
from scripts.safe_replay import invariant

CASES = json.loads(Path(__file__).with_name("closing_cases.json").read_text())


def view(key, side=0):
    case = CASES[key]
    events = case["events"]
    own = [0] * 30 + case["own"]
    if side:

        def flip(cell):
            return 59 - cell if cell >= 0 else cell

        own.reverse()
        events = [
            [1 - p, flip(i), flip(j), result, flip(b), flip(r)]
            for p, i, j, result, r, b in events
        ]
    return reconstruct(own, side, events[0][0], events)


def board(pieces):
    return [pieces.get(i, 0) for i in range(60)]


def domains(worlds):
    masked = [-13 if r < 0 else r for r in worlds[0]]
    masks = [0] * 60
    for world in worlds:
        assert masked == [-13 if r < 0 else r for r in world]
        for i, rank in enumerate(world):
            if rank < 0:
                masks[i] |= 1 << -rank
    return masked, masks


def assignments(v, proof):
    known = proof.guard.known
    for ranks in product(*known.values()):
        w = list(v.board)
        for i, r in zip(known, ranks, strict=True):
            w[i] = -r
        yield w


@pytest.mark.parametrize(
    "key,depth,move,count", [("rail", 3, (41, 40), 16), ("camp", 2, (43, 48), 9)]
)
def test_remote_trap_wins_under_every_referee_reply(key, depth, move, count):
    v = view(key)
    assert v == view(key, 1)
    proof = Defence(v)
    worlds = list(assignments(v, proof))
    assert len(worlds) == count
    assert closing_lines(v.board, proof.masks, v.quiet, 3) == (depth, [move])
    assert closing_lines(v.board, proof.masks, v.quiet, depth - 1) == (0, [])
    assert plan(worlds, v.quiet, depth, move) == move
    old = tuple(CASES[key]["old"])
    assert encircle.change(v, old, proof.guard, None, None, mode="proof") == (
        move,
        depth,
        None,
    )
    assert encircle.change(v, move, proof.guard, None, None, mode="proof") is None


def test_exclusive_flag_followups_and_invalid_inputs():
    worlds = [board({58: 12, 7: 6, 17: -4, f: -12, 4 - f: -11}) for f in (1, 3)]
    masked, masks = domains(worlds)
    for w in worlds:
        assert (7, 2) in closing_lines(*domains([w]), 0, 2)[1]
    assert (7, 2) not in closing_lines(masked, masks, 0, 2)[1]
    for bad, clock, limit in [
        (worlds[0], 0, 3),
        (masked, 70, 1),
        (masked, 0, 0),
        (masked, 0, 4),
    ]:
        with pytest.raises(ValueError):
            closing_lines(bad, masks, clock, limit)


def test_last_quiet_ply_can_close_the_only_camp_exit():
    worlds = [board({58: 12, 1: -12, 5: -11, 15: -11, 10: -4, 6: 2})]
    assert (6, 11) in closing_lines(*domains(worlds), 69, 1)[1]
    assert plan(worlds, 69, 1, (6, 11)) == (6, 11)
    race = [board({58: 12, 1: -12, 7: 6, 17: -4})]
    assert (7, 2) in closing_lines(*domains(race), 67, 2)[1]
    assert closing_lines(*domains(race), 68, 3) == (0, [])


def test_unknown_engineer_and_combat_replies():
    rng = Random(4583)
    checked = 0
    for _ in range(75):
        x, y, z = rng.sample(range(5, 21), 3)
        u = rng.randrange(26, 51)
        own = {
            58: 12,
            rng.choice((1, 3)): -12,
            x: rng.randint(1, 10),
            y: rng.randint(1, 10),
        }
        worlds = [board({**own, z: -rng.randint(1, 10), u: -s}) for s in (1, 4)]
        depth, moves = closing_lines(*domains(worlds), 0, 3)
        for move in moves:
            assert plan(worlds, 0, depth, move) == move
            checked += depth > 1
    assert checked >= 5


@pytest.mark.parametrize(
    "key,attack,keep",
    [
        ("trade", (29, 44), False),
        ("retreat", (46, 47), True),
        ("follow", (48, 54), True),
    ],
)
def test_compare_on_the_same_favourable_worlds(key, attack, keep, monkeypatch):
    v = view(key)
    assert v == view(key, 1)
    proof = Defence(v)
    old = tuple(CASES[key]["old"])
    assert not closing_lines(v.board, proof.masks, v.quiet, 3)[1]
    worlds = list(assignments(v, proof))
    yes = [b for b in worlds if encircle.blockades([b], attack)]
    no = [b for b in worlds if not encircle.blockades([b], attack)]
    assert yes and no
    if key == "follow":
        # The network's two batches omitted a possible engineer escape.
        # The full set does NOT certify the quiet move in those worlds.
        assert plan(yes, v.quiet, 2, old) is None
        yes = [b for b in yes if b[54] != -1]
    assert (plan(yes, v.quiet, 2, old) is not None) == keep
    batch = {"close": 16, "close-check": 15}

    def sample(v, evidence, rows, tag, count):
        n = batch[tag]
        return [yes[i % len(yes)] for i in range(n)] + [no[0]] * (count - n)

    monkeypatch.setattr(encircle, "sample", sample)

    def proposed(mode):
        return encircle.change(v, old, proof.guard, Evidence(v.history), [], mode=mode)

    assert proposed("attempt") is None
    batch["close-check"] = 16
    assert proposed("proof") is None
    assert proposed("attempt") == (attack, 0, (16, 16))
    assert proposed("compare") == (None if keep else (attack, 0, (16, 16)))
    proof.guard.danger = True
    assert proposed("attempt") is None


def test_policy_uses_only_public_history(tmp_path):
    web = Path(__file__).parents[1] / "junqi/web"
    source = web / "tactic016.pt"
    if not source.is_file():
        pytest.skip("optional 016 weights")
    path = tmp_path / "candidate.pt"
    with pytest.raises(ValueError, match="closing"):
        build(source, path, closing="compare")
    build(
        source,
        path,
        committed=True,
        material=web / "exchange037.json",
        closing="compare",
    )
    actor = load_actor(path)
    rng = Random(4381)
    expected = {"rail": (41, 40), "camp": (43, 48), "trade": (29, 44)}
    for key, case in CASES.items():
        v = view(key, 1)
        dist = invariant(actor, v, rng)
        assert v.actions[dist.index(max(dist))] == expected.get(key, tuple(case["old"]))


def test_archive_fast_path_rejects_changed_baseline(tmp_path):
    old = tmp_path / "base.pt"
    new = tmp_path / "new.pt"
    payload = {
        "kind": "endgame",
        "actor": {"weight": torch.ones(3)},
        "strength037": 3.0,
    }
    torch.save(payload, old)
    payload["closing038"] = "compare"
    torch.save(payload, new)
    validate(new, old)
    payload["actor"]["weight"][0] = 0
    torch.save(payload, new)
    with pytest.raises(ValueError, match="different underlying"):
        validate(new, old)
