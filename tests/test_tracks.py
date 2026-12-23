"""Public-prefix tests for identity inference and three-move incursions."""

from dataclasses import replace
from random import Random

import pytest
import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.envs.game import deal, reconstruct
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.sampling import match, opening, Sampler
from junqi.search.tracks import trace
from junqi.search.tree import Simulation
from junqi.training.displaced import generate
from junqi.training.games import Table, play
from junqi.training.storage import append
from junqi.training.tracks import samples, fit
from junqi.web.service import BUNDLED


def test_camp_attack_under_every_supported_intruder_rank():
    # Seed 331004 vs rule, game 48, before ply 15. Only the canonical
    # opening of the defending side and public events are retained.
    own = [0] * 30 + [
        8, 9, 6, 2, 3, 2, 0, 1, 0, 10, 6, 10, 0, 3, 7,
        2, 0, 3, 0, 1, 1, 11, 4, 5, 11, 4, 11, 7, 12, 5,
    ]
    steps = [
        (30, 25, 3), (20, 35, 3), (31, 30, 0), (15, 30, 2),
        (30, 10, 1), (19, 23, 0), (10, 5, 2), (29, 34, 1),
        (40, 10, 0), (34, 38, 0), (45, 15, 0), (24, 39, 3),
        (44, 14, 1), (38, 43, 1),
    ]
    events = [[k % 2, i, j, result, 58 if k == 6 else -1, -1]
              for k, (i, j, result) in enumerate(steps)]
    v = reconstruct(own, 0, 0, events)
    e = Evidence(v.history)
    intruder = e.at[43]
    assert e.options[intruder] == {4, 5, 6, 7, 9}
    # One fully matched, replayable army per feasible rank. Classify the
    # line, without treating it as proof for every possible hidden army.
    for rank in e.options[intruder]:
        opts = e.options | {intruder: {rank}}
        board = own.copy()
        for t, r in match(opts, sorted(ORIGINS, key=lambda t: len(opts[t]))).items():
            board[t] = -r
        sim = Simulation(board, v.history)
        assert sim.decision() == v
        current, _, quiet = sim.game.get_global_state()
        assert raids(current, quiet, [(14, 13), (52, 48)]) == [rank >= 6, False]

# Only own ranks and public results, from 261004, game 28, before ply 31.
OWN = [0] * 30 + [
    5, 3, 9, 4, 3, 6, 0, 8, 0, 10, 2, 7, 0, 3, 7,
    5, 0, 10, 0, 6, 1, 4, 1, 2, 2, 11, 12, 1, 11, 11,
]
PREFIX = (
    (32, 27, 1), (10, 11, 0), (27, 26, 1), (25, 30, 1), (26, 28, 1), (30, 31, 1),
    (28, 29, 1), (31, 33, 1), (29, 24, 1), (19, 24, 2), (24, 14, 3), (11, 17, 0),
    (35, 20, 1), (15, 20, 3), (37, 32, 0), (17, 11, 0), (32, 33, 1), (5, 40, 1),
    (47, 46, 0), (11, 15, 0), (41, 40, 1), (15, 40, 1), (46, 40, 3), (18, 23, 0),
    (45, 10, 0), (23, 27, 0), (10, 5, 0), (6, 5, 1), (50, 27, 2), (5, 45, 0),
)


def position(mirror=False, side=0):
    def cell(i):
        if mirror:
            i += 4 - 2 * (i % 5)
        return 59 - i if side else i

    events = []
    for k, (i, j, outcome) in enumerate(PREFIX):
        flags = [cell(56) if k == 10 else -1, cell(3) if k == 22 else -1]
        if side:
            flags.reverse()
        events.append([side ^ (k % 2), cell(i), cell(j), outcome, *flags])
    return reconstruct([OWN[cell(i)] for i in range(60)], side, side, events)


@pytest.mark.parametrize("mirror", [False, True])
def test_cut_off_rail_before_the_attack(mirror):
    torch.set_num_threads(1)
    actor = load_actor(BUNDLED["TACTIC-012"])
    v = position(mirror)
    assert position(mirror, 1) == v
    if not mirror:
        old = probabilities(actor, v)
        assert v.actions[old.index(max(old))] == (51, 46)
    actor.search.raid = True
    q = probabilities(actor, v)
    safe = (31, 34) if mirror else (33, 30)
    assert v.actions[q.index(max(q))] == safe
    assert probabilities(actor, replace(v, actions=v.actions[::-1]))[::-1] == pytest.approx(q)


def test_tracks_sampling_and_old_decisions_never_receive_secret_ranks(tmp_path):
    torch.set_num_threads(1)
    path = tmp_path / "train.jsonl"
    generate(path, 8)
    data = samples([path])
    out = tmp_path / "fit"
    fit(data, out, epochs=1)
    actor = load_actor(out / "defended.pt")
    assert actor.search.raid and actor.search.use_trace
    control = load_actor(out / "control.pt")
    assert not control.search.use_trace
    torch.set_num_threads(1)
    v = position()
    e = Evidence(v.history)
    events = trace(v.history)
    assert events[-1][0] == events[-3][0] == ORIGINS.index(e.at[45]) + 1
    assert events[-2][0] == ORIGINS.index(e.at[27]) + 1
    pred = actor.search.distribution(e, v.history)
    assert torch.allclose(pred.sum(-1), torch.ones(len(pred)))
    assert not pred[torch.tensor(e.features())[:, 4:] == 0].any()
    c = control.search.distribution
    assert torch.equal(c(e, v.history), c(e, ()))
    assert not torch.equal(pred, actor.search.distribution(e, ()))
    sampler = Sampler(e, pred.tolist())
    rng = Random(261004)
    worlds = set()
    scores = probabilities(actor, v)
    for _ in range(5):
        b = opening(v)
        for i, r in sampler.draw(rng).items():
            b[i] = -r
        worlds.add(tuple(b))
        masked = Simulation(b, v.history).decision()
        assert masked == v and probabilities(actor, masked) == scores
    assert len(worlds) > 1


def test_no_test_layout_labels(tmp_path):
    torch.set_num_threads(1)
    rng = Random(1014)
    table = Table(1, deal(rng, "test"), 0, ("a", "b"))
    model = load_actor(BUNDLED["TACTIC-004"])
    play([table], {"a": model, "b": model}, rng)
    path = tmp_path / "test.jsonl"
    append(path, [table.record()])
    with pytest.raises(ValueError, match="non-training"):
        samples([path])
