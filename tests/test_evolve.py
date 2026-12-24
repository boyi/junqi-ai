from collections import Counter
from copy import deepcopy
from random import Random

import pytest
import torch

from junqi._engine import Game
from junqi.envs.game import bucket
from junqi.training.games import play
from scripts.evolve import ARMS, SIZE, Layout, boards, breed, cell, next_parents, style
from scripts.evolve_audit import verify
from scripts.evolve_eval import jobs, match


def test_layout_bias_respects_rules_and_likelihood():
    torch.set_num_threads(1)
    torch.manual_seed(29)
    layout = Layout()
    style(layout, 2.0, -2.0)
    seq, halves = layout.sample(32, "train")
    logits = layout(seq)
    assert torch.isfinite(logits.gather(-1, seq[..., None])).all()
    for h in halves:
        assert bucket(h) < 8
        Game([-x for x in reversed(h)] + h, 0)
    assert all(0 <= v < 4 for v in cell(halves))
    off = deepcopy(layout)
    style(off, -2.0, 2.0)
    assert torch.allclose((logits - off(seq))[0, 6, 0], torch.tensor(2.0))
    assert logits[0, 4, 0] == -torch.inf


def test_breed_is_reproducible_and_parents_unchanged():
    layout = Layout()
    p = dict(layout=layout.state_dict(), actor=dict(prior=torch.ones(12)))
    donor = deepcopy(p)
    donor["layout"]["preference"].fill_(1)
    a = breed(p, donor, 31)
    b = breed(p, donor, 31)
    assert torch.equal(a["layout"]["preference"], b["layout"]["preference"])
    assert torch.equal(a["actor"]["prior"], b["actor"]["prior"])
    assert not torch.equal(a["actor"]["prior"], p["actor"]["prior"])
    assert not p["layout"]["preference"].any()
    assert torch.all(donor["layout"]["preference"] == 1)


def test_eight_survivors_and_remaining_offspring():
    archive = {i: dict(path=str(i), score=i / 10) for i in range(10)}
    picks = next_parents(archive, 3, 99)
    assert len(picks) == SIZE
    assert picks[:8] == [(str(i), None) for i in range(9, 1, -1)]
    assert all(p and q for p, q in picks[8:])


@pytest.mark.parametrize("n", [4, 16])
def test_rotations_balance_opponents(n):
    groups = {k: [f"{k}-{i}" for i in range(n)] for k in ARMS}
    pairs = [(x[3], x[4]) for x in jobs(None, None, None, groups, 9)]
    assert len(pairs) == 64
    for side in (0, 1):
        assert set(Counter(p[side] for p in pairs).values()) == {64 // n}
    assert len(set(pairs)) == min(64, n * n)


def test_audit_rejects_bad_roles_and_test_boards():
    layout = Layout()
    h = layout.sample(64, "train")[1]
    games = []
    scores = Counter()
    decisions = 0
    for role in ("base", "peer", "past", "memory"):
        batch = boards(h, h, ("current", role))
        assert {(t.players.index("current"), t.first) for t in batch} == {
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        }
        for t in batch:
            t.players = ("rule", "rule")
        play(batch, {}, Random(1))
        for i, t in enumerate(batch):
            t.players = ("current", role) if i % 2 == 0 else (role, "current")
            t.game = len(games) + 1
            games.append(t.record())
            decisions += sum(event[0] == i % 2 for event in t.events)
            scores[role] += 0.5 if t.result[0] == 2 else int(t.result[0] == i % 2)
    row = dict(games=len(games), decisions=decisions, train=scores)
    assert verify(games, row)["games"] == 256
    games[0]["first"] = 1
    with pytest.raises(ValueError, match="schedule"):
        verify(games, row)
    with pytest.raises(ValueError, match="partition"):
        match(h, h, ("rule", "rule"), {})


def test_resume_requires_complete_log_and_matching_lineage(tmp_path):
    from scripts.evolve import worker

    (tmp_path / "rl").mkdir()
    path = tmp_path / "rl/g01-00.pt"
    stats = dict(
        arm="rl", generation=1, index=0, parent="p", donor=None, peer="q", history="r", games=256
    )
    torch.save(dict(stats=stats), path)
    job = (tmp_path, None, "rl", 1, 0, 42, 4, "p", None, "q", "r")
    with pytest.raises(ValueError, match="incomplete"):
        worker(job)
    path.with_suffix(".jsonl").write_text("{}\n" * 256)
    assert worker(job) == stats
    with pytest.raises(ValueError, match="lineage"):
        worker((*job[:-1], "changed"))


def test_diversity_counts_pairs_and_main_parents():
    from scripts.evolve_diversity import ancestry, disagreement

    # At the first decision 2 of 3 pairs differ. At the second all agree.
    assert disagreement(torch.tensor([[0, 0], [1, 0], [1, 0]])) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        disagreement(torch.tensor([[1]]))
    parents = {"g1": ("init0", 1)}
    group = [dict(parent="g1", donor="other", path="a"), dict(parent="g1", path="b")]
    assert ancestry(group, parents) == dict(origins=1, largest=2, mean_updates=2)
