import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import torch

from junqi.models.engagement import (
    CONTACT,
    SIZE,
    Engagement,
    encode,
    outcomes,
    posterior,
)
from junqi.models.opportunity import RankNet
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.sampling import token_support
from junqi.search.tree import Search, Simulation
from scripts.fit_engagement import metrics, objective, terms
from scripts.pursuit_pairs import load
from scripts.safe_replay import invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

HERE = Path(__file__).parent
ENTRANCES = json.loads((HERE / "arsenal_entrances.json").read_text())


def example():
    row = ENTRANCES
    v = observe(row["view"])
    a = row["referee"] + row["view"]["own"]
    b = a.copy()
    b[0], b[6] = b[6], b[0]
    return v, a, b


def fixture():
    return SimpleNamespace(engagement=Engagement().eval(), opportunity=RankNet().eval())


def test_combat_tensor_includes_mines_bombs_and_flag():
    table = outcomes()
    assert table.shape == (12, 10, 3) and torch.all(table.sum(-1) == 1)
    for defender in range(1, 13):
        for attacker in range(1, 11):
            expected = combat(attacker, defender)
            assert table[defender - 1, attacker - 1].argmax() + 1 == (
                1 if expected == 4 else expected
            )
    assert table[10, 0, 0] == 1 and table[10, 8, 1] == 1 and table[9, 8, 2] == 1


def test_training_row_has_no_true_setup_or_selected_action():
    v, a, b = example()
    model = fixture()
    rows = []
    for board in (a, b):
        view = Simulation(board, v.history).decision()
        assert view == v
        ev = Evidence(view.history)
        x = encode(model, view, ev, torch.full((25, 12), 1 / 12))
        assert x.shape == (25, SIZE)
        for i, j in v.actions:
            if j in ev.at:
                assert x[ORIGINS.index(ev.at[j]), CONTACT][v.board[i] - 1]
        rows.append(x)
    assert torch.equal(*rows)
    x = torch.stack(rows)
    p = model.engagement(x)
    assert torch.allclose(p.sum(-1), torch.ones((2, 25)))
    assert torch.allclose(p[0], p[1])
    support = token_support(Evidence(v.history))
    for t, row in zip(ORIGINS, p[0], strict=True):
        assert {i + 1 for i, z in enumerate(row) if z > 0} == support[t]
    ranks = torch.tensor([[-board[t] - 1 for t in ORIGINS] for board in (a, b)])
    chosen = torch.zeros((2, 25, 10))
    chosen[:, ORIGINS.index(ev.at[0]), 8] = 1.0
    parts = terms(p, x, ranks, chosen)
    assert parts[-1] == 2 and parts[-3] >= 4
    assert torch.isfinite(metrics(parts)).all()
    assert objective(parts, True) > objective(parts, False)
    objective(parts, True).backward()
    assert all(w.grad.isfinite().all() for w in model.engagement.parameters())


def test_scores_distinguish_unchosen_offers_and_recorded_loss():
    v, a, _ = example()
    model = fixture()
    ev = Evidence(v.history)
    x = encode(model, v, ev, torch.full((25, 12), 1 / 12))[None]
    y = torch.tensor([[-a[t] - 1 for t in ORIGINS]])
    p = torch.nn.functional.one_hot(y, 12).float()
    t = torch.zeros((1, 25, 10))
    t[0, ORIGINS.index(ev.at[6]), 8] = 1
    assert not metrics(terms(p, x, y, t)).any()
    p[0, ORIGINS.index(ev.at[0])] = p[0, ORIGINS.index(ev.at[6])].clone()
    m = metrics(terms(p, x, y, t))
    assert m[2] > 0 and m[3] == 0
    assert torch.isfinite(metrics(terms(p, x, y, t * 0))).all()


def test_no_contact_never_calls_a_second_network():
    empty = SimpleNamespace(board=[0] * 60, actions=[(1, 2)])
    p = torch.rand(25, 12)
    assert posterior(None, empty, None, p) is p


def test_invalid_old_checkpoint_does_not_enable_new_estimator():
    p = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="engagement"):
        Search({**p, "engagement061": Engagement().state_dict()})


def test_real_aggressive_and_defensive_positions_when_weights_installed():
    from junqi.search.safety import choices

    path = HERE.parent / "experiments/061.pt"
    if not path.exists():
        pytest.skip("requires experimental weights")
    actor = load_actor(path)
    samples = json.loads((HERE / "pursuit_cases.json").read_text())
    rng = Random(61008)
    for row in [*samples.values(), ENTRANCES["view"]]:
        v = observe(row)
        ev = Evidence(v.history)
        p = actor.search.distribution(ev, v.history)
        pred = posterior(actor.search, v, ev, p)
        assert torch.isfinite(pred).all()
        assert best(v, invariant(actor, v, rng)) in choices(v)


def test_recheck_is_local_and_requires_an_entry():
    from junqi.search.entry import needs_recheck, reference

    row = json.loads((HERE / "arsenal_case.json").read_text())
    v = observe(row["view"])
    hold, attack = (52, 46), (5, 6)
    assert not needs_recheck(v, [int(a == hold) for a in v.actions])
    assert needs_recheck(v, [int(a == attack) for a in v.actions])
    search = SimpleNamespace(engagement=object(), recheck_entry=True)
    control = reference(search)
    assert not control.recheck_entry and control.engagement is None
    assert search.recheck_entry and search.engagement is not None
    invalid = load(HERE.parent / "junqi/web/tactic010.pt")
    with pytest.raises(ValueError, match="entry recheck"):
        Search({**invalid, "recheck061": True})


def test_root_raid_does_not_bypass_the_waiting_alternative():
    folder = HERE.parent / "experiments"
    paths = [folder / (name + ".pt") for name in ("060", "061", "061R")]
    if not all(p.exists() for p in paths):
        pytest.skip("requires experimental weights")
    base, raw, checked = map(load_actor, paths)
    row = json.loads((HERE / "arsenal_case.json").read_text())
    v = observe(row["view"])
    rng = Random(617341)
    assert best(v, invariant(raw, v, rng)) == (5, 6)
    assert best(v, invariant(base, v, rng)) == (52, 46)
    assert best(v, invariant(checked, v, rng)) == (52, 46)
    assert checked.search.recheck_entry and checked.search.engagement is not None
    # Waiting on this board wins, but interchanging two compatible hidden
    # ranks can reverse the outcome. Neither label can condition the player.
    for i, j in [(0, 8), (8, 8)]:
        b = row["referee"] + row["view"]["own"]
        b[i], b[j] = b[j], b[i]
        other = Simulation(b, v.history).decision()
        assert other == v
        assert best(other, invariant(checked, other, rng)) == (52, 46)
    samples = json.loads((HERE / "pursuit_cases.json").read_text())
    for name, expected in [("race", (9, 8)), ("recapture", (11, 10))]:
        v = observe(samples[name])
        assert best(v, invariant(checked, v, rng)) == expected


def test_root_audit_matches_existing_search_calibration():
    from junqi.search.opportunity import incumbent
    from scripts.engagement_audit import root_belief

    path = HERE.parent / "experiments/060.pt"
    if not path.exists():
        pytest.skip("requires experimental weights")
    search = load_actor(path).search
    v, *_ = example()
    ev = Evidence(v.history, stable_sampling=True)
    raw = search.distribution(ev, v.history)
    assert torch.equal(
        root_belief(search, v, ev, raw), torch.tensor(incumbent(search, v, ev))
    )
