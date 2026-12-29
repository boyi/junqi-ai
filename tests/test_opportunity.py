import json
from pathlib import Path
from random import Random

import pytest
import torch
from junqi._engine import opportunities

from junqi.models.opportunity import OBSERVED, WIDTH, RankNet, features
from junqi.search.evidence import Evidence
from junqi.search.opportunity import forecasts, predict, recommend
from junqi.search.tree import Search, Simulation
from scripts.opportunity_pairs import initialize, load
from scripts.opportunity_replay import load as players
from scripts.safe_replay import alternate, invariant
from scripts.sampling_replay import observe
from scripts.teach_probe import best

ROOT = Path(__file__).parents[1]
CASES = {
    k: row["view"]
    for k, row in json.loads(
        Path(__file__).with_name("last_exit_cases.json").read_text()
    ).items()
}
CASES["attack"] = json.loads(
    Path(__file__).with_name("opportunity_case.json").read_text()
)


def reference(initial, v, m):
    """Use complete public histories and the full referee, including the clock."""
    sim = Simulation(initial, v.history)
    assert sim.decision() == v
    sim.game.step(m)
    row = [0] * 5
    if sim.game.is_terminal():
        row[0 if sim.game.result()[0] == 0 else 1] = 1
        return row
    f = sim.game.get_global_state()[0].index(-12)
    access = True
    for reply in sim.game.get_legal_actions():
        g = Simulation(initial, v.history).game
        g.step(m)
        g.step(reply)
        if g.is_terminal():
            if g.result()[0] == 1:
                row[2] = 1
                return row
            access = False
        elif not any(j == f for _, j in g.get_legal_actions()):
            access = False
    if access:
        row[3 if f == 1 else 4] = 1
    return row


@pytest.mark.parametrize("case", list(CASES))
def test_complete_referee_labels_are_separate_from_inference(case):
    v = observe(CASES[case])
    e = Evidence(v.history, stable_sampling=True)
    net = RankNet().eval()
    x = features(v, e)
    probs = predict(v, e, net)
    assert len(x) == 25 and all(len(row) == WIDTH for row in x)
    assert any(any(row[OBSERVED:]) for row in x)
    for row, feat in zip(probs, x, strict=True):
        assert sum(row) == pytest.approx(1, abs=1e-6)
        assert all(ok or p == 0 for ok, p in zip(feat[:12], row, strict=True))
    sample = forecasts(v, e, probs, v.actions)
    assert all(sum(row) <= 32 for row in sample)
    seen = set()
    for b, other in alternate(v, Random(5812)):
        assert other == v and features(other, Evidence(other.history)) == x
        assert forecasts(other, e, predict(other, e, net), v.actions) == sample
        real = Simulation(b, v.history).game.get_global_state()[0]
        assert opportunities([real], v.quiet, v.actions) == [
            reference(b, v, a) for a in v.actions
        ]
        seen.add(tuple(b))
        if len(seen) == 2:
            break
    assert len(seen) == 2


def test_fixed_headquarters_draw_and_occupancy_checks():
    board = [0] * 60
    board[56], board[11], board[1], board[3], board[25] = 12, 5, -12, -3, -1
    other = board.copy()
    other[1], other[3] = other[3], other[1]
    moves = [(11, 6)]
    assert opportunities([board, other], 69, moves) == [[0, 2, 0, 0, 0]]
    assert opportunities([board, other], 0, moves) == [[0, 0, 0, 1, 0]]
    other[11] = 4
    for worlds, clock, actions in [
        ([], 0, moves),
        ([board, other], 0, moves),
        ([board], 70, moves),
        ([board], 0, [(1, 6)]),
    ]:
        with pytest.raises(ValueError):
            opportunities(worlds, clock, actions)


def test_do_not_fuse_two_targets_or_give_up_a_likely_flag_attack():
    actions = [(6, 8), (6, 5)]

    def choose(a, b):
        return recommend(a, b, actions, [1.0, 0.0], [0.9, 0.1])

    none = [0] * 5
    assert choose([[0, 0, 9, 0, 23], none], [[0, 0, 21, 0, 11], none]) == 0
    assert choose([none, [0, 0, 0, 6, 6]], [none, [0, 0, 0, 6, 6]]) == 0
    assert choose([none, [0, 0, 0, 20, 0]], [none, [0, 0, 0, 0, 20]]) == 0
    assert choose([[0, 0, 19, 0, 0], none], [[0, 0, 7, 0, 0], none]) == 0
    assert choose([[0, 0, 19, 0, 0], none], [[0, 0, 8, 0, 0], none]) == 1
    assert choose([none, [0, 0, 1, 30, 0]], [none, [0, 0, 0, 30, 0]]) == 0


def test_requires_matching_base_and_both_parameters():
    data = load(ROOT / "junqi/web/tactic010.pt")
    for extra in (
        {"replace058": True},
        {"opportunity058": {}},
        {"opportunity058": {}, "replace058": 1},
    ):
        with pytest.raises(ValueError, match="opportunity"):
            Search(dict(data, **extra))


def test_frozen_models_reproduce_visible_archive_examples():
    files = [ROOT / "experiments" / p for p in ("054H.pt", "058.pt", "058B.pt")]
    if not all(p.is_file() for p in files):
        pytest.skip("optional frozen checkpoints")
    initialize(*files)
    with pytest.raises(ValueError, match="different controls"):
        initialize(files[0], files[2], files[1])
    models = players(*files)
    for case, expected in [
        ("attack", [(6, 8)] * 3),
        ("crossfire", [(6, 7), (6, 11), (6, 11)]),
        ("bend", [(52, 50)] * 3),
        ("trapped", [(46, 45), (46, 47), (46, 45)]),
    ]:
        v = observe(CASES[case])
        assert [
            best(v, invariant(a, v, Random(581))) for a in models.values()
        ] == expected


def test_separate_capture_ablation_keeps_quiet_choices_and_eligibility():
    from junqi.models.opportunity import CONTACTS, mask_inputs

    v = observe(CASES["attack"])
    x = torch.tensor([features(v, Evidence(v.history))])
    quiet = mask_inputs(x.clone(), omit_captures=True)
    neither = mask_inputs(x.clone(), ablate=True)
    assert (quiet[:, :, :OBSERVED] == x[:, :, :OBSERVED]).all()
    assert torch.count_nonzero(quiet[:, :, OBSERVED : OBSERVED + CONTACTS]) == 0
    assert torch.count_nonzero(quiet[:, :, OBSERVED + CONTACTS :]) > 0
    assert torch.equal(
        quiet[:, :, OBSERVED + CONTACTS :], x[:, :, OBSERVED + CONTACTS :]
    )
    assert torch.count_nonzero(neither[:, :, OBSERVED:]) == 0
    assert torch.count_nonzero(x[:, :, OBSERVED : OBSERVED + CONTACTS]) > 0


@pytest.mark.parametrize("number", ["31", "32"])
def test_avoid_last_platoon_blockade(number):
    from junqi.search.blockade import analyze
    from junqi.search.opportunity import gate

    row = json.loads(Path(__file__).with_name("opportunity_save.json").read_text())[
        number
    ]
    v = observe(row["view"])
    move, chosen = map(tuple, row["moves"])
    assert move == (13, 8) and v.board[13] == 2
    assert v.quiet == {"31": 60, "32": 64}[number]
    assert {i for i, _ in v.actions} == {13}
    assert analyze(v, move).can_lose
    from scripts.last_exit_audit import examine

    assert chosen in gate(v, move)
    assert analyze(v, chosen).can_lose == (number == "31")
    if number == "31":
        assert tuple(examine(v, chosen)["witness"]["reply"]) == (7, 12)
    assert not analyze(v, (13, 17)).can_lose
    extra = ROOT / "experiments/058S.pt"
    if extra.is_file():
        from junqi.models.policy import load_actor

        assert best(v, invariant(load_actor(extra), v, Random(584))) == (13, 17)
    files = [ROOT / "experiments" / p for p in ("054H.pt", "058.pt", "058B.pt")]
    if all(p.is_file() for p in files):
        models = players(*files)
        for key, expected in [("control", move), ("select", chosen), ("replace", move)]:
            assert best(v, invariant(models[key], v, Random(5891))) == expected


def test_protect_tie_requires_exact_proof_and_preserves_a_positive_sample():
    from junqi.search.opportunity import protect_tie

    row = json.loads(Path(__file__).with_name("opportunity_save.json").read_text())[
        "31"
    ]
    v = observe(row["view"])
    actions = [(13, 8), (13, 12), (13, 17), (13, 18)]
    counts = [[0] * 5 for _ in actions]
    scores = [1.0, 0.3, 0.1, 0.2]
    assert protect_tie(v, 1, actions, counts, counts, scores, scores) == 2
    counts[1][3] = 1
    assert protect_tie(v, 1, actions, counts, counts, scores, scores) == 1
    assert protect_tie(v, 0, actions, counts, counts, scores, scores) == 0
