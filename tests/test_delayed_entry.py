"""Conditional recapture and a public-only gate decision on real late openings."""

import json
from dataclasses import replace

import pytest
import torch

from junqi import challenge119
from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.models.entry_value import Model, load
from junqi.search import delayed_entry as policy
from junqi.search import entry_play as play
from junqi.search.advance140 import State
from scripts import entry_pairs as pairs
from scripts import entry_swap as swap
from scripts.entry_verify import coverage


def root():
    case = json.loads(swap.ROOTS.read_text())[1]
    assert case["group"] == "138" and case["game"] == 63
    own = [0] * 30 + case["own"]
    h = case["events"]
    return own, h, reconstruct(own, 0, case["first"], h)


def test_conditioned_defenders_and_invalid_private_inputs():
    _, _, v = root()
    c = policy.Offer((31, 6), (47, 46), (7, 11, 27), (11,), ())
    assert policy.eligible(v.board, v.quiet, c.attack)
    assert not policy.eligible(v.board, 65, c.attack)
    assert play.safe(v, c)
    assert coverage(v, c) == 3
    with pytest.raises(ValueError, match="recapture"):
        coverage(v, replace(c, certain=(7,)))
    b = list(v.board)
    b[6] = -11
    leak = replace(v, board=tuple(b))
    with pytest.raises(ValueError, match="unmasked"):
        policy.accelerate(None, leak, c.wait)
    with pytest.raises(ValueError, match="unmasked"):
        policy.propose(None, leak, c.attack)
    with pytest.raises(ValueError, match="legal quiet"):
        policy.accelerate(None, v, c.attack)


def test_swapping_only_b2_and_b3_changes_clearance_without_changing_choice():
    _, h, v = root()
    for r in (1, 4, 7, 10):
        a, b = swap.armies(v, r)
        assert (a[6:8], b[6:8]) == ([-11, -r], [-r, -11])
        for initial in (a, b):
            for seat in (0, 1):
                branch = pairs.Branch(initial, h[0][0], h, (31, 6), seat)
                assert (branch.line[0][3] == 1) == (initial == a)
                if initial == a:
                    # C2 is able to answer against either occupied-rail geometry.
                    assert (48, 53) in branch.decision().actions


def test_recap_requires_surviving_and_same_destination():
    take = [[0, 31, 6, 1, -1, -1]]
    assert pairs.labels(take + [[1, 11, 6, 3, -1, -1]], 0) == [0, 1, 1, 0]
    assert pairs.labels(take + [[1, 11, 7, 1, -1, -1]], 0) == [0, 1, 0, 0]
    assert pairs.labels(take + [[1, 11, 6, 2, -1, -1]], 0) == [0, 1, 0, 0]
    assert pairs.labels([[0, 31, 6, 2, -1, -1], [1, 11, 6, 1, -1, -1]], 0) == [
        0,
        0,
        0,
        0,
    ]
    assert pairs.labels(take + [[1, 11, 7, 0, -1, -1], [0, 6, 1, 4, -1, -1]], 1) == [
        1,
        1,
        0,
        1,
    ]


def test_joint_recap_is_bounded_and_reproducible(tmp_path):
    net = Model().eval()
    x = torch.rand(20, 54)
    y = net(x)
    assert (y[:, 3] <= y[:, 2]).all()
    path = tmp_path / "net.pt"
    torch.save(net.state_dict(), path)
    assert load(path).forecast(x[0].tolist()) == net.forecast(x[0].tolist())


@pytest.mark.skipif(
    not all((swap.ROOTS.parents[1] / name).is_file() for name in challenge119.FILES),
    reason="frozen 140 checkpoints",
)
def test_early_and_waiting_decisions_across_seats_and_state():
    swap.ev.web.setup()
    base = swap.ev.web.player
    own, h, v = root()
    c = policy.accelerate(base.actor, v, (47, 46))
    assert c.attack == (31, 6)
    x = policy.features(base.actor, v, c)
    assert len(x) == 54
    for seat in (0, 1):
        args = (
            own[::-1] if seat else own,
            seat,
            h[0][0] ^ seat,
            list(map(reverse, h)) if seat else h,
        )
        for accept in (True, False):
            agent = play.Player(base, lambda row, keep=accept: keep and row == x)
            m, state = agent.step(*args)
            assert state == play.Pending(State(), True)
            assert rotate(m, seat) == (c.attack if accept else c.wait)
        for pending in (
            play.Pending(considered=True),
            play.Pending(State(warned=True)),
        ):
            m, post = play.Player(base).step(*args, state=pending)
            assert post.considered and rotate(m, seat) == c.wait


def test_quiz_uses_public_replay_template_and_starts_at_the_choice():
    from scripts import entry_study as quiz

    # A template change should fail here rather than when exporting real games.
    page = quiz.exercise(quiz.render([], studies=[]))
    assert page.count('id="quiz"') == page.count('id="review" hidden') == 1
    assert 'm = !$("quiz").hidden ? null' in page
    assert 'if (!$("quiz").hidden ||' in page
    assert "study = e.target.selectedIndex;\n      ask();" in page
    assert "选择仅用于本页展示" in page
    assert "duel-140.html" in page
