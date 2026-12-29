"""Public minefield inference, systematic sampling and crossed controls."""

import json
from collections import Counter
from itertools import product
from math import ceil, floor
from pathlib import Path
from random import Random
from unittest.mock import patch

import pytest
import torch

from junqi.envs.game import bucket, reconstruct
from junqi.models.formation import MIRROR
from junqi.models.policy import load_actor
from junqi.models.shield import Shield, distribution, encode, restore
from junqi.search.balanced import weights
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.joint import FLAGS, LAYOUTS, MINES
from junqi.search.sampling import Sampler, opening
from junqi.search.shield import Stratified, prior, propose, query
from junqi.search.tree import Search, Simulation
from scripts.afterstate_pairs import load
from scripts.crossed_pairs import FAMILIES, boards, half, identity
from scripts.fit_shield import log_prior
from scripts.safe_replay import invariant
from scripts.shield_pairs import build, candidate
from scripts.teach_probe import best


def view():
    r = json.loads(Path(__file__).with_name("shield_case.json").read_text())
    assert set(r) == {"first", "own", "events"} and len(r["events"]) == 24
    return reconstruct([0] * 30 + r["own"], 0, r["first"], r["events"])


@pytest.fixture(scope="module")
def net():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(624)
        a = Shield()
        a.prior.copy_(log_prior(torch.arange(len(LAYOUTS), dtype=torch.float)))
        return restore(a.state_dict())


def test_public_evidence_mirror_and_support(net):
    v = view()

    def flip(t):
        return t + 4 - 2 * (t % 5) if t >= 0 else t

    rev = tuple(
        (p, flip(i), flip(j), o, r, flip(a), flip(b))
        for p, i, j, o, r, a, b in v.history
    )
    q = distribution(net, v.history)
    other = distribution(net, rev)
    perm = [
        LAYOUTS.index((MIRROR[f], *sorted(MIRROR[i] for i in mines)))
        for f, *mines in LAYOUTS
    ]
    assert torch.allclose(q, other[perm], rtol=2e-6, atol=1e-8)
    x, mask = encode(v.history)
    assert torch.all(x[:10, -6:] >= 0) and x[:10, -6:].sum() > 0
    assert q[~mask].sum() == 0 and float(q.sum()) == pytest.approx(1)
    assert float(q @ FLAGS[:, 3].double()) == pytest.approx(1)
    assert float((q @ MINES.double()).sum()) == pytest.approx(3)


def test_only_actual_contacts_carry_own_rank(net):
    v = view()
    own = opening(v)
    own[51], own[52] = own[52], own[51]
    r = json.loads(Path(__file__).with_name("shield_case.json").read_text())
    alt = reconstruct(own, 0, r["first"], r["events"])
    assert alt.board != v.board and alt.history == v.history
    assert torch.equal(distribution(net, alt.history), distribution(net, v.history))


@pytest.mark.parametrize("prior_only", [False, True])
def test_whole_armies_and_real_clock(net, prior_only):
    v = view()
    e = Evidence(v.history, stable_sampling=True)
    pivot = query(v, e)
    assert pivot is not None
    p = prior(net, e) if prior_only else distribution(net, v.history)
    ranks = torch.ones(25, 12) / 12
    expected = float(p @ MINES[:, pivot].double()) * 4
    for k in range(12):
        rng = Random(k)
        joint = propose(net, v, e, ranks, prior_only=prior_only)
        weights(e, joint.rows)
        for row in joint.rows[:10]:
            assert sum(row) == pytest.approx(1) and min(row) >= 0
        sample = Sampler(e, joint.rows)
        hits = 0
        for _ in range(4):
            mapping = sample.draw(rng, joint)
            army = opening(v)
            for t in ORIGINS:
                army[t] = -mapping[t]
            assert Simulation(army, v.history).decision() == v
            hits += mapping[pivot] == 11
        assert floor(expected) <= hits <= ceil(expected)
        with pytest.raises(ValueError, match="four root"):
            joint.draw(rng)


def test_flag_softmax_roundoff_closed_bounds(net):
    # The offending game summed 35 feasible layouts to 1.0000000000000004.
    v = view()
    ev = Evidence(v.history)
    q = distribution(net, v.history)
    q = q * (1 + 1e-15)
    assert float(q @ FLAGS[:, 3].double()) > 1
    joint = Stratified(query(v, ev), ev, torch.ones(25, 12) / 12, q)
    assert joint.rows[3][11] == 1
    weights(ev, joint.rows)


def test_no_contact_keeps_original_search(net):
    v = reconstruct(opening(view()), 0, 0, [])
    e = Evidence(v.history)
    assert propose(net, v, e, None, prior_only=False) is None


def test_crossed_families():
    rows = list(boards(blocks=2))
    assert rows == list(boards(blocks=2))
    assert Counter((a, b) for a, b, *_ in rows) == Counter(
        dict.fromkeys(product(FAMILIES, repeat=2), 2)
    )
    seen = set()
    for a, b, i, j, board in rows:
        assert i in range(2) and j in range(16)
        for family, h in zip(
            (a, b), (board[30:], [-r for r in board[:30][::-1]]), strict=True
        ):
            assert bucket(h) == 9 and identity(h) not in seen
            seen.add(identity(h))
            f = h.index(12)
            shielded = all(h[t] == 11 for t in (f - 1, f + 1, f - 5))
            if family != "free":
                assert shielded == (family != "scatter")
    with pytest.raises(ValueError):
        half("unknown", Random(1))
    with pytest.raises(ValueError):
        list(boards(blocks=0))


def test_bad_state(net):
    with pytest.raises(ValueError):
        restore(dict(net.state_dict(), prior=torch.zeros(1)))
    with pytest.raises(ValueError):
        restore(dict(net.state_dict(), prior=net.prior * float("nan")))


def test_model_guards_and_compatible_replays(tmp_path, net):
    parent = Path(__file__).parents[1] / "experiments" / "061.pt"
    if not parent.exists():
        pytest.skip("requires frozen 061")
    torch.set_num_threads(1)
    state = tmp_path / "weights.pt"
    trained = parent.parent / "full077.pt"
    torch.save(load(trained) if trained.is_file() else net.state_dict(), state)
    payload = load(parent)
    with pytest.raises(ValueError, match="prior control"):
        Search(dict(payload, shield_prior077=True))
    altered = dict(payload, shield077=load(state))
    del altered["engagement061"]
    with pytest.raises(ValueError, match="061 control"):
        Search(altered)
    for flag in (False, True):
        path = tmp_path / f"{flag}.pt"
        build(parent, state, path, prior_only=flag)
        with pytest.raises(FileExistsError):
            build(parent, state, path, prior_only=flag)
        with pytest.raises(ValueError, match="unmodified"):
            candidate(path, state)
        actor = load_actor(path)
        v = view()
        with patch("junqi.search.shield.propose", wraps=propose) as spy:
            m = best(v, invariant(actor, v, Random(77051)))
            assert spy.called and spy.call_args.kwargs["prior_only"] == flag
        assert m in v.actions
        if trained.is_file() and not flag:
            assert m == (33, 8)
        v0 = reconstruct(opening(v), 0, 0, [])
        assert invariant(actor, v0, Random(1)) == invariant(
            load_actor(parent), v0, Random(2)
        )
