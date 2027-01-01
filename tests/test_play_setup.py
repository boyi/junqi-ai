"""Public game rules and seat-normalized, opt-in-independent formation reuse."""

import json

import pytest
from junqi._engine import Game, formation

from deploy import static_site
from junqi.web.service import Service


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("plies,close", [(2, True), (70, True), (70, False)])
def test_last_legal_exit_is_a_camp(side, plies, close):
    # K4 has one exit: J4. A quiet move into the camp disables capture.
    board = [0] * 60
    board[48], board[58], board[52], board[54] = 4, 12, 11, 11
    board[43], board[1] = -5, -12
    if side:
        board = [-x for x in board[::-1]]
    game = Game.position(board, side)
    for i in range(plies):
        move = [(48, 53), (43, 44), (53, 48), (44, 43)][i % 4]
        if close and i == plies - 1:
            move = (43, 48)
        if side:
            move = tuple(59 - x for x in move)
        assert not game.is_terminal()
        game.step(move)
    assert game.result() == ((1 - side, "blocked") if close else (2, "quiet"))
    assert game.current_player() == side
    assert game.get_rewards()[side] == (-1 if close else 0)


def template(n):
    return formation(n, n + 1)[30:]


@pytest.mark.parametrize("side", [0, 1])
def test_legal_restoration_on_both_sides(side):
    for i in range(150):
        own = template(2 * i)
        desired = template(2 * i + 1)
        initial = formation(789, 990)
        initial[30:] = own
        if side:
            initial = [-x for x in reversed(initial)]
        g = Game(initial, side)
        cells = g.get_observation(side)[0]
        ops = static_site.setup_swaps(cells, side, desired)
        assert len(ops) < 25
        for a, b in ops:
            assert cells[a] > 0 and cells[b] > 0
            initial[a], initial[b] = initial[b], initial[a]
            g.reset(initial, side)
        assert static_site.setup_swaps(g.get_observation(side)[0], side, desired) == []


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("legacy", [False, True])
def test_new_template_only_uses_the_returned_token(tmp_path, monkeypatch, legacy, side):
    api = Service(tmp_path)
    api.catalog()
    desired = template(9003)
    calls = []

    def backend(port, body):
        assert port == 18824
        req = json.loads(body)
        if legacy:
            req.pop("formation", None)
        calls.append(req)
        return 200, json.dumps(api.handle(req)).encode()

    monkeypatch.setattr(static_site, "backend_request", backend)
    body = json.dumps(
        {
            "op": "new",
            "model": "rule",
            "side": side,
            "first": 1 - side,
            "formation": desired,
            "token": "untrusted",
        }
    ).encode()
    status, content = static_site.forward(18824, body)
    res = json.loads(content)
    assert status == 200 and res["setup"] and not res["events"]
    assert res["cells"].count(-13) == 25
    assert (res["cells"][:30][::-1] if side else res["cells"][30:]) == desired
    assert api.matches[res["token"]].entry is None
    assert (len(calls) > 1) == legacy
    assert all(x["op"] == "swap" and x["token"] == res["token"] for x in calls[1:])


def test_illegal_formation_is_rejected_before_play(tmp_path):
    api = Service(tmp_path)
    target = template(912)
    flag = target.index(12)
    wrong = target.copy()
    wrong[0], wrong[flag] = wrong[flag], wrong[0]
    for bad in (wrong, target[:-1], [-1] * 30, [True] + target[1:], [0] * 30, None):
        with pytest.raises(ValueError):
            api.handle(
                {"op": "new", "first": 0, "side": 0, "model": "rule", "formation": bad}
            )
        with pytest.raises(ValueError):
            static_site.setup_swaps([0] * 30 + target, 0, bad)
    assert not api.matches
