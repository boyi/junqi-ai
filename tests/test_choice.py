"""Paired public decisions and the conditional likelihood of unused sources."""

from dataclasses import replace

import pytest
import torch

from junqi.challenge114 import FILES, ROOT, load
from junqi.models import choice_belief as belief
from junqi.models import inaction as ia
from junqi.models.formation import MIRROR
from junqi.models.shield import encode
from junqi.search import choice_attack as ca
from junqi.search.engineer_race import GatePlayer
from junqi.search.evidence import Evidence
from junqi.search.joint import FLAGS, LAYOUTS, MINES
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from scripts import choice_report
from scripts.breakthrough_audit import cases
from scripts.choice_audit import CONTROL, FIXTURES, WEIGHTS, frozen
from scripts.last_contact_audit import decide

CHECKPOINTS = pytest.mark.skipif(
    not (WEIGHTS.is_file() and CONTROL.is_file()), reason="optional local 119 weights"
)
LOCAL = pytest.mark.skipif(
    not (ROOT / FILES[0]).is_file(), reason="optional local 061 weights"
)


@pytest.fixture(scope="module")
def views():
    return list(cases(FIXTURES))


@pytest.fixture(scope="module")
def nets():
    if WEIGHTS.is_file():
        return belief.load(frozen(WEIGHTS))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(119)
        return ia.Choice().eval(), belief.Belief().eval(), False


@torch.no_grad()
def test_likelihood_ratio_matches_full_action_softmax(views, nets):
    model = nets[0]
    used = set()
    for v, _ in views:
        ll, summaries = ia.evidence(model, v.history)
        _, allowed = encode(v.history)
        rows = list(ia.decisions(v.history))
        x = torch.tensor([r for r, _ in rows])
        y = torch.tensor([a for _, a in rows])
        used.update(y.tolist())
        mobile = MINES[allowed][:, ia.SITES] == 0
        # Include even the observations with no mobile rear piece on a given layout.
        z = model(x).double()[None].masked_fill(~mobile[:, None, :], -torch.inf)
        full = torch.cat([z, z.new_zeros((*z.shape[:2], 1))], dim=2).log_softmax(2)
        reference = full[:, torch.arange(len(y)), y].sum(1)
        diff = reference - ll[allowed]
        assert torch.allclose(diff, diff[0].expand_as(diff), rtol=0, atol=1e-10)
        assert torch.isfinite(summaries).all() and (summaries >= 0).all()
        assert not summaries[[1, 3, *range(10, 25)]].any()
        assert list(ia.decisions([(*h[:4], 0, *h[5:]) for h in v.history])) == rows
    assert ia.SIDE in used and min(used) < ia.SIDE
    assert not ia.likelihood(model, ()).any()


def test_posterior_symmetry_and_inventory(views, nets):
    def flip(i):
        return i + 4 - 2 * (i % 5) if i >= 0 else i

    indices = [
        LAYOUTS.index((MIRROR[f], *sorted(MIRROR[i] for i in mines)))
        for f, *mines in LAYOUTS
    ]
    for v, _ in views:
        q = belief.distribution(nets, v.history)
        rev = tuple(
            (p, flip(i), flip(j), o, r, flip(a), flip(b))
            for p, i, j, o, r, a, b in v.history
        )
        _, allowed = encode(v.history)
        assert torch.equal(q > 0, allowed)
        assert float((q @ MINES.double()).sum()) == pytest.approx(3)
        assert float((q @ FLAGS.double()).sum()) == pytest.approx(1)
        assert torch.allclose(
            q, belief.distribution(nets, rev)[indices], atol=1e-8, rtol=3e-6
        )


@CHECKPOINTS
def test_different_armies_keep_same_observation(views, nets, monkeypatch):
    v, old = views[1]
    control = belief.load(frozen(CONTROL))

    def risk(n):
        return float(belief.distribution(n, v.history) @ MINES[:, old[1]].double())

    assert risk(nets) == pytest.approx(0.76366, abs=1e-5)
    ev = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(ev, (torch.ones(25, 12) / 12).tolist())
    q = belief.distribution(nets, v.history).tolist()
    boards = complete(v, sampler, q, seed=11977, count=8)
    assert {b[5] == -11 for b in boards} == {True, False}
    for board in boards:
        assert Simulation(board, v.history).decision() == v
    monkeypatch.setattr(
        belief, "evidence", lambda *_: pytest.fail("ablation used choice evidence")
    )
    assert risk(control) == pytest.approx(0.315, abs=0.001)


def test_conditioned_cover_is_conservative(views):
    for (v, old), move, ok in zip(
        views,
        [(6, 7), (33, 5), (33, 9), (31, 7), (31, 6), (31, 5)],
        [True, True, True, False, False, True],
        strict=True,
    ):
        ev = Evidence(v.history, stable_sampling=True)
        before = {t: set(r) for t, r in ev.options.items()}
        assert ca.covered(v, old, move, ev) is ok
        assert ev.options == before
    v, old = views[1]
    board = list(v.board)
    board[5] = -11
    with pytest.raises(ValueError, match="unmasked"):
        ca.consider(None, None, replace(v, board=tuple(board)), old)
    with pytest.raises(ValueError, match="illegal"):
        ca.consider(None, None, v, (5, 5))


@LOCAL
@CHECKPOINTS
def test_decisions_both_seats_and_priority(views, monkeypatch):
    torch.set_num_threads(1)
    load()
    args = tuple(ROOT / name for name in FILES)
    base = GatePlayer(*args)
    player = ca.ChoicePlayer(*args, choice=WEIGHTS)
    for (v, old), new in zip(
        views, [(6, 7), (33, 5), (33, 9), (13, 7), (11, 6), (31, 5)], strict=True
    ):
        assert decide(base, v, 0) == old
        assert decide(player, v, 0) == decide(player, v, 1) == new
    v, old = list(cases(ROOT / "tests/engineer_views.json"))[-1]
    monkeypatch.setattr(
        ca, "consider", lambda *_: pytest.fail("overrode a proven handoff")
    )
    assert player.proposal(v, old).move == (52, 6)


@LOCAL
@CHECKPOINTS
def test_both_panels_required(views, nets, monkeypatch):
    actor = load()[1].player.actor
    v, old = views[1]
    for pair in ((None, 1), (1, None), (0, 0), (3, -1), (-1, 3), (0, 1)):
        gains = iter(pair)
        monkeypatch.setattr(ca, "gain", lambda *_, gains=gains: next(gains))
        z = ca.consider(actor, nets, v, old)
        assert bool(z) == (pair == (0, 1))


@LOCAL
@CHECKPOINTS
@pytest.mark.skipif(
    not (ROOT / "experiments/full077.pt").is_file(), reason="optional 077 weights"
)
def test_report_matches_search(views, nets):
    choice_report.setup(
        ROOT / FILES[0], ROOT / "experiments/full077.pt", CONTROL, WEIGHTS
    )
    for v, m in views:
        probs, ids, qs = choice_report.forecast(v, m)
        q = belief.distribution(nets, v.history)
        assert torch.allclose(q[ids], qs[-1], atol=1e-12, rtol=0)
        assert float(q @ MINES[:, m[1]].double()) == pytest.approx(probs[-1])


def test_cluster_contacts_before_computing_uncertainty():
    # One layout generates two correct predictions and the other one mistake.
    hit = [0, [0, 1, [11, 5], True, 1, [0.0, 1.0], []]]
    miss = [1, [1, 2, [11, 5], False, 0, [0.0, 1.0], []]]
    groups = [[hit, hit], [miss]]
    stats = choice_report.paired(groups)
    assert stats["active_groups"] == 2
    assert stats["delta"] == pytest.approx(-1 / 3)
    assert stats["se"] == pytest.approx(8 / 9)
    assert choice_report.paired(groups, direct=True) is None
