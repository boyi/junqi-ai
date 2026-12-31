"""Check the third-piece loss against a legal equal-rank reply."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi.agents import priority as player
from junqi.envs.game import reconstruct, rotate
from junqi.models.priority import Priority
from junqi.search import priority_flank as flank
from junqi.search.priority import Proposal
from junqi.search.recall import survey
from scripts.recall_trial import verify


def case():
    g = json.loads(Path(__file__).with_name("priority_flank.json").read_text())
    v = reconstruct([0] * 30 + g["own"], 0, g["events"][0][0], g["events"])
    return v, tuple(g["old"]), tuple(g["alt"])


def test_third_piece_after_probe():
    v, old, alt = case()

    def policy(u, _):
        return flank.raids(u, old, alt)

    threats = policy(v, None)
    assert flank.Warning("flank", 7, (32, 33)) in threats
    verify(v, None, threats, policy=policy)
    assert flank.screen(v, old, alt)[0] == old
    samples = survey(v, 32, [7])
    assert samples
    for _, s in samples:
        s.move(alt)
        assert s.prefix[-1][3] == 2
        s.move(rotate((32, 33), 1))
        assert s.prefix[-1][3] == 1
    with pytest.raises(ValueError):
        flank.raids(v, alt, old)


def test_risk_counts_one_capture_per_rank():
    v, old, alt = case()
    threats = flank.raids(v, old, alt)
    costs = list(range(12))
    belief = [0.0] * 10
    belief[6] = 0.25
    belief[9] = 0.75
    expected = 0.25 * max(v.board[z.reply[1]] for z in threats if z.rank == 7)
    assert expected >= 1
    assert flank.price(v, threats + threats, belief, costs) == expected


def test_use_posterior_before_veto(monkeypatch):
    v, old, alt = case()
    actor = SimpleNamespace(search=SimpleNamespace(material=list(range(12))))
    proposal = Proposal(alt, 0.2, 0.7, None)

    def try_rank(rank):
        belief = [float(rank == r) for r in range(1, 11)]
        monkeypatch.setattr(flank, "inputs", lambda actor, v: {old: belief})
        return flank.adjusted(actor, v, old, proposal, alt)

    assert try_rank(10) == (alt, 0)
    assert try_rank(7)[0] == old
    assert flank.adjusted(actor, v, old, proposal, old) == (old, 0)
    board = list(v.board)
    board[old[1]] = -7
    with pytest.raises(ValueError, match="unmasked"):
        flank.raids(replace(v, board=tuple(board)), old, alt)


def test_player_consumes_veto_in_both_colours(tmp_path, monkeypatch):
    base = Path("experiments/061.pt")
    if not base.exists():
        base = Path("junqi/web/tactic061.pt")
    if not base.exists():
        pytest.skip("requires 061")
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        weights = tmp_path / "priority.pt"
        torch.save([Priority().state_dict()], weights)
        agent = player.PriorityPlayer(base, weights, flank=True)
    v, old, alt = case()
    monkeypatch.setattr(
        player, "compare", lambda actor, nets, u, m: Proposal(alt, 0.01, 0.9, None)
    )
    monkeypatch.setattr(player, "retry", lambda *args: (alt, []))
    d = json.loads(Path(__file__).with_name("priority_flank.json").read_text())
    for side in (0, 1):
        own = [0] * 30 + d["own"]
        events = d["events"]
        if side:
            own.reverse()
            events = [
                [
                    1 - p,
                    *rotate((i, j), 1),
                    k,
                    59 - y if y >= 0 else -1,
                    59 - x if x >= 0 else -1,
                ]
                for p, i, j, k, x, y in events
            ]
        args = own, side, events[0][0], events
        agent.flank = True
        assert agent.step(*args) == (rotate(old, side), True)
        agent.flank = False
        assert agent.step(*args) == (rotate(alt, side), True)
        assert agent.step(*args, used=True) == (rotate(old, side), True)
    assert v.board[old[0]] == 7
