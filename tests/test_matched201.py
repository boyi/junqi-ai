"""Audit the real referee result and the intervention, independently of the model."""

from random import Random

import pytest
from junqi._engine import Game

from junqi.envs.game import deal
from scripts import fresh201, matched201, observed201, report201


def board(n):
    rng = Random(fresh201.SEED)
    return [deal(rng, "test", x, y) for x in fresh201.STYLES for y in fresh201.STYLES][
        n - 1
    ]


def continuation(b, f, h, move):
    game = Game(b, f)
    for e in h:
        assert game.step(tuple(e[1:3])) == e
    out = h + [game.step(move)]
    rng = Random(42)
    while not game.is_terminal():
        out.append(game.step(rng.choice(game.get_legal_actions())))
    return {"events": out, "score": (1 + game.get_rewards()[0]) / 2}


def test_real_branch_is_required_for_a_score():
    n, f, h, _, _, (search, prior) = next(matched201.cases())
    b = board(n)
    job = (n - 1, None, b, f)
    orig = continuation(b, f, h, search)
    changed = continuation(b, f, h, prior)
    r = {
        "prior": list(prior),
        "search": list(search),
        "ply": len(h) + 1,
        "reinforced": False,
        "probability": 0.78,
        "alternative": 0.02,
        "prior_q": 0.54,
        "search_q": 0.72,
    }
    changed["changes"] = [r]
    row = {"block": n - 1, "first": f, "once": changed, "repeated": changed}
    report201.verify_pair(job, orig, row)
    with pytest.raises(ValueError, match="opening"):
        report201.verify_pair(job, orig, {**row, "block": n})
    r["ply"] -= 2
    with pytest.raises(ValueError, match="branch"):
        report201.verify_pair(job, orig, row)
    r["ply"] += 2
    changed["score"] = 1 if changed["score"] == 0 else 0
    with pytest.raises(ValueError, match="outcome"):
        report201.verify_pair(job, orig, row)


def test_risk_of_self_loss_is_not_a_successful_rescue():
    n, f, h, v, _, (search, prior) = next(matched201.cases())
    b = board(n)
    assert v.board[prior[0]] == 5 and v.board[prior[1]] == -13
    old = observed201.risks(b, f, h, search)
    new = observed201.risks(b, f, h, prior)
    assert (old["free"], old["lost"]) == (1, 0)
    assert (new["free"], new["lost"]) == (0, 1)


def test_paired_armies_have_one_history_and_two_moves():
    rows = list(matched201.jobs())
    assert len(rows) == 3 * 8 * 2
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a[:-1] == b[:-1] and a[-1] != b[-1]
    for i in range(0, 48, 16):
        assert len({tuple(r[2]) for r in rows[i : i + 16]}) == 8
