"""Regression for officer attacks, conditional predictions, and the railway cut."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from junqi import challenge119
from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import branch_value as models
from junqi.search import branch_cut as cut
from junqi.search import branch_play as play
from junqi.search import branch_value as public
from scripts import branch_audit, branch_fit, branch_pairs, branch_rail

ROOT = Path(__file__).with_name("branch_rail.json")
PAIR = public.Pair((8, 6), (8, 7))


def example():
    # Only the visible half is from the 138 game. The other half is synthetic.
    r = json.loads(ROOT.read_text())
    b = [-a for a in reversed(r["synthetic"])] + r["own"]
    first, h = r["first"], r["events"]
    v = reconstruct(private_setup(b, 0), 0, first, h)
    return b, first, h, v


def test_hidden_two_slot_flip_preserves_view_but_reverses_attack():
    b, first, h, v = example()
    alt = branch_pairs.flip(b, v, PAIR.attack)
    assert sorted(alt) == sorted(b)
    assert sum(a != x for a, x in zip(b, alt, strict=True)) == 2
    assert public.counters(v, PAIR.attack) == ({5}, set())
    assert branch_audit.recaptures(v, PAIR) == {5}
    for board, expected in [(b, 2), (alt, 1)]:
        assert len(list(branch_audit.unchanged(v, board, first, h))) == 2
        for seat in (0, 1):
            branch = branch_pairs.paired.Branch(board, first, h, PAIR.attack, seat)
            assert branch.line[0][3] == expected
    assert PAIR.other(PAIR.wait) == PAIR.attack
    with pytest.raises(ValueError):
        PAIR.other((8, 3))
    board = list(v.board)
    board[6] = -11
    with pytest.raises(ValueError, match="unmasked"):
        public.features(None, replace(v, board=tuple(board)), PAIR)


def test_rail_was_opened_by_the_failed_attack_and_can_be_blocked():
    b, first, h, _ = example()
    live = branch_rail.after(b, first, h, PAIR.attack)
    d = reconstruct(private_setup(b, 1), 1, first, live)
    known = cut.p.Defence(d).guard.known
    assert cut.targets(d)
    assert cut.opened(d, known) == {27}
    assert cut.after(d, known, (34, 29)) == {27}
    assert not cut.after(d, known, (33, 30))
    for m, access in [((25, 30), True), ((26, 29), False)]:
        tail = branch_rail.after(b, first, live, m)
        u = reconstruct(private_setup(b, 0), 0, first, tail)
        assert (branch_rail.ENGINEER in u.actions) == access
    concealed = tuple((*e[:5], -1, e[6]) for e in d.history)
    assert not cut.targets(replace(d, history=concealed))
    with pytest.raises(ValueError):
        cut.propose(None, d, (33, 33))


def test_scoring_is_a_mixture_with_one_shared_public_prior(tmp_path):
    torch.manual_seed(145)
    x = torch.rand(6, models.WIDTH)
    x[:, 58] = torch.arange(6) % 2
    gate = models.Outcomes()
    p = gate(x).softmax(1)
    assert torch.equal(p[1::2, 2], torch.zeros(3))
    assert torch.allclose(p.sum(1), torch.ones(6))
    torch.save(gate.state_dict(), tmp_path / "outcomes.pt")
    for name in models.MODES:
        net = models.Values(name != "direct")
        torch.save(net.state_dict(), tmp_path / f"{name}.pt")
    loaded = models.load(tmp_path)
    for name, net in loaded.items():
        score = net(x)
        raw = net.values(x)
        expected = raw[:, 0] if name == "direct" else torch.einsum("bi,bij->bj", p, raw)
        assert torch.allclose(score, expected)
        assert torch.all((score >= 0) & (score <= 1))
    forward = play.margins(loaded, x[0].tolist(), False)
    back = play.margins(loaded, x[0].tolist(), True)
    assert all(forward[k] == -back[k] for k in models.MODES)
    assert forward["robust"] <= forward["paired"]
    assert back["robust"] <= back["paired"]


def test_augmented_board_has_no_vote_on_outcome_frequencies():
    r = {"x": [0] * 64, "y": [0, 0.0, 1.0], "extra": [3, 1.0, 0.0]}
    x, y = branch_fit.batch([r])
    assert y.tolist() == [r["y"]]
    xx, yy = branch_fit.batch([r], True)
    assert torch.equal(xx, x.expand(2, -1)) and yy.tolist() == [r["y"], r["extra"]]
    r["x"][58] = 1
    r["extra"][0] = 2
    with pytest.raises(ValueError, match="impossible"):
        branch_fit.batch([r], True)


@pytest.mark.skipif(
    not all((ROOT.parents[1] / path).is_file() for path in challenge119.FILES),
    reason="frozen 140 checkpoints",
)
def test_same_decision_on_hidden_replacements_and_both_seats():
    branch_pairs.ev.web.setup()
    base = branch_pairs.ev.web.player
    b, first, h, v = example()
    x = public.features(base, v, PAIR)
    assert len(x) == models.WIDTH and x[58] == 0
    for board in (b, branch_pairs.flip(b, v, PAIR.attack)):
        for args in branch_audit.unchanged(v, board, first, h):
            u = reconstruct(*args)
            raw, _ = base.step(*args)
            m = rotate(raw, args[1])
            assert m == PAIR.wait and public.propose(base.actor, u, m) == PAIR
            assert public.features(base, u, PAIR) == x
            assert play.horizon(u, m, PAIR.attack) == 3
    prefix = branch_rail.after(b, first, h, PAIR.attack)
    for seat in (0, 1):
        args = (
            private_setup(b, 1)[::-1] if not seat else private_setup(b, 1),
            seat,
            first ^ 1 ^ seat,
            list(map(reverse, prefix)) if not seat else prefix,
        )
        move, s = cut.Player(base).step(*args)
        assert s.considered and rotate(move, 1 ^ seat) == (26, 29)
        move, _ = cut.Player(base).step(*args, s)
        assert rotate(move, 1 ^ seat) == (25, 30)
