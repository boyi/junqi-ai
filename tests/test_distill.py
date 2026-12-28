"""Training traces and simulated replies must respect the current player's view."""

import json
from pathlib import Path
from random import Random

import pytest
import torch
from test_probe import CASES, paired, view
from test_reply import reply_case

from junqi.agents.inference import probabilities
from junqi.models.continuation import Replies, restore
from junqi.models.policy import Actor, encode, load_actor
from junqi.search import advantage
from junqi.search.evidence import Evidence
from junqi.search.tree import Simulation
from junqi.training.storage import append
from scripts import distill_teacher
from scripts.build_verified import build
from scripts.check_draws import choose
from scripts.distill_rollouts import with_scores
from scripts.distill_targets import guided
from scripts.fit_replies import batches, dataset, measure
from scripts.probe_replay import holdout
from scripts.safe_replay import invariant

WEB = Path(__file__).parents[1] / "junqi/web"


def example():
    entry = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())
    return entry["game"], entry["sample"]


def other_side(r):
    return dict(
        r,
        initial=[-x for x in r["initial"][::-1]],
        first=1 - r["first"],
        events=[
            [1 - p, 59 - i, 59 - j, k, 59 - b if b >= 0 else b, 59 - a if a >= 0 else a]
            for p, i, j, k, a, b in r["events"]
        ],
        result=[1 - r["result"][0], r["result"][1]],
    )


def test_training_views_and_matches_are_rotation_invariant():
    game, row = example()
    v, b = distill_teacher.prefix(game, row)
    assert distill_teacher.prefix(other_side(game), row) == (v, b)
    _, pairs = guided(game, row)
    assert [p[3] for p in pairs] == [0, 1, 0, 1]
    assert pairs == guided(other_side(game), row)[1]
    assert sum(fast != target for _, fast, target, _ in pairs) == 2
    assert [len(s.history) for s, *_ in pairs] == [34, 35, 34, 35]
    with pytest.raises(ValueError, match="layout"):
        guided(game, dict(row, board="wrong"))
    with pytest.raises(ValueError, match="missing teacher"):
        guided(game, dict(row, trace=[row["trace"][0], []]))
    with pytest.raises(ValueError, match="scores"):
        with_scores(row, dict(row, game=998))


def test_duplicate_split_is_rejected(tmp_path):
    r, t = example()
    for key in "ab":
        (tmp_path / key).mkdir()
        append(tmp_path / key / "games.jsonl", [r])
        append(tmp_path / f"teacher-{key}.jsonl", [t])
    with pytest.raises(ValueError, match="overlapping"):
        list(dataset(tmp_path, tmp_path))


def test_reply_network_freezes_policy_and_rejects_modified_backbone():
    torch.manual_seed(45)
    torch.set_num_threads(1)
    actor = Actor(informed=True)
    state = actor.state_dict()
    s = Replies(state)
    assert not any(p.requires_grad for p in s.fast.parameters())
    assert s.road[5, 6] > 0 and s.rail[5, 9] > 0 and s.rail[5, 6] == 0
    assert s.road[4, 5] == 0 and s.rail[5, 14] == 0
    ((data, _, _, _, _),) = batches([example()])
    assert torch.equal(s(data), actor(data))
    assert not any(k.startswith("fast.") for k in s.learned())
    with pytest.raises(ValueError, match="invalid reply"):
        restore(state, {**s.learned(), "fast.prior": state["prior"]})
    with pytest.raises(ValueError, match="invalid reply"):
        restore(state, {**s.learned(), "project.weight": torch.tensor([float("nan")])})
    with torch.no_grad():
        s.score[-1].weight.fill_(0.1)
    copy = restore(state, s.learned())
    assert torch.equal(s(data), copy(data))
    assert measure(copy, batches([example()]))["unavailable"] == 0
    assert torch.isneginf(copy(data)[~data.mask]).all()


def test_nonzero_student_is_blind_to_hidden_mine_and_padding():
    v = reply_case("exit")
    s = Replies(Actor(informed=True).state_dict())
    with torch.no_grad():
        s.score[-1].weight.fill_(0.1)
    values = s(encode([v], informed=True))[0]
    padded = s(encode([v], pad=4, informed=True))[0]
    torch.testing.assert_close(values, padded[:-4])
    assert torch.isneginf(padded[-4:]).all()
    for b in paired(v, 5, holdout):
        w = Simulation(b, v.history).decision()
        assert w == v
        assert torch.equal(values, s(encode([w], informed=True))[0])


@pytest.fixture
def built(tmp_path):
    path = WEB / "tactic016.pt"
    if not path.exists():
        pytest.skip("optional 016 weights")

    def make(name, **kwargs):
        out = tmp_path / f"{name}.pt"
        build(
            path,
            out,
            material=WEB / "exchange037.json",
            committed=True,
            counter=1,
            **kwargs,
        )
        return out

    base = make("base", extend=True)
    old = make("original")
    student = Replies(load_actor(base).state_dict())
    with torch.no_grad():
        student.score[-1].weight.fill_(0.4)
    saved = tmp_path / "weights.pt"
    torch.save({"weights": student.learned()}, saved)
    with pytest.raises(ValueError, match="require paired"):
        make("bad", extend=True, replies=saved)
    candidate = make(
        "candidate", extend=True, advantage=WEB / "advantage044.json", replies=saved
    )
    return base, old, candidate


def test_teacher_uses_own_view_on_either_seat(built):
    base, old, _ = built
    distill_teacher.init(base, old)
    game, row = example()
    from junqi.search.guard import Guard

    # The two BLAS builds produce different sampled armies for this prefix.
    # Pin both complete traces. A single process must agree exactly on both
    # seats and reject labels collected for the other pair.
    alternate = dict(
        row,
        actions=[[44, 38], [54, 48]],
        trace=[
            [[[44, 9], [44, 9]], [[54, 48], [54, 48]]],
            [[[44, 9], [44, 9]], [[48, 42], [43, 38]]],
        ],
    )
    v, _ = distill_teacher.prefix(game, row)
    dist = probabilities(distill_teacher.base, v)
    actual = advantage.shortlist(v, Guard(v, Evidence(v.history)), dist)
    expected, other = (
        (row, alternate) if actual == ((34, 31), (54, 48)) else (alternate, row)
    )
    for rec in (game, other_side(game)):
        result = distill_teacher.annotate((rec, expected))
        assert json.loads(json.dumps(result)) == expected
        with pytest.raises(ValueError, match="candidate"):
            distill_teacher.annotate((rec, other))
    with pytest.raises(ValueError, match="candidate"):
        distill_teacher.annotate(
            (game, dict(expected, actions=expected["actions"][::-1]))
        )


def test_student_is_used_only_for_two_near_term_replies(built, monkeypatch):
    base, _, candidate = built
    a = load_actor(candidate)
    frozen = load_actor(base)
    calls = []
    run = advantage.advance

    def spy(actor, sims):
        calls.append(actor)
        run(actor, sims)

    monkeypatch.setattr(advantage, "advance", spy)
    v = reply_case("exit")
    ev = Evidence(v.history)
    pred = a.search.distribution(ev, v.history).tolist()
    dist = probabilities(frozen, v)
    actions = ((15, 5), (15, 11))
    x = advantage.features(a, v, ev, pred, dist, actions)
    assert calls == [a.search.replies] * 2 + [a] * 5
    assert x[:16] == advantage.features(frozen, v, ev, pred, dist, actions)[:16]
    for q, m in [(reply_case("guard"), (33, 30)), (view(CASES["escape"], 0), (51, 53))]:
        assert choose(a, q) == m
        assert invariant(a, q, Random(454)) == probabilities(a, q)


def test_diagnostic_requires_matching_game_order_and_both_gates():
    import numpy as np

    from scripts.distill_report import compare, delta, verify

    _, row = example()
    transcript = dict(row, full=[0.5, 1])
    assert verify([row], [transcript]).tolist() == [0.5]
    with pytest.raises(ValueError, match="incomplete"):
        verify([row], [])
    with pytest.raises(ValueError, match="prefix"):
        verify([row], [dict(transcript, trace=[])])
    with pytest.raises(ValueError, match="scores"):
        delta([1, 2])
    coef = [1] + [0] * (advantage.WIDTH - 1)
    bad = coef.copy()
    bad[advantage.RAID] = 0.125
    config = {"weights": coef, "margin": 0.025, "test": {"accepted": 1}}
    sample = dict(row, x=coef, check=coef)
    assert np.all(compare([row], [sample], config))
    for k in ("x", "check"):
        with pytest.raises(ValueError, match="gate count"):
            compare([row], [dict(sample, **{k: bad})], config)
    with pytest.raises(ValueError, match="misaligned"):
        compare([row], [dict(sample, ply=2)], config)


def test_postgame_selection_only_uses_public_identity_and_legal_reach():
    from scripts.distill_replay import opportunities

    case = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())[
        "engineer"
    ]
    v = view(case, 0)
    assert v == view(case, 1)
    cases = dict(opportunities(v, tuple(case["move"])))
    assert cases["engineer"] == list(map(tuple, case["options"]))
    assert "engineer" not in dict(opportunities(v, cases["engineer"][0]))
    # An engineer behind an occupied railway cell cannot attack yet.
    assert "engineer" not in dict(opportunities(reply_case("exit"), (15, 5)))
    data = json.loads(Path(__file__).with_name("advantage_cases.json").read_text())
    for side in (0, 1):
        v = view(data["commander"], side)
        assert (40, 35) in dict(opportunities(v, (50, 46)))["commander"]


def test_recover_only_certified_repetition_keeps_batch_inputs_unchanged():
    from junqi.search.repetition import recover
    from junqi.search.rescue import Defence
    from scripts.safe_replay import alternate

    case = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())[
        "repeat"
    ]
    v = view(case, 0)
    assert v == view(case, 1)
    rows = [v, reply_case("exit")]
    data = encode(rows, informed=True, pad=2)
    original = data.mask.clone()
    changed, events = recover(rows, data)
    assert events == [(0, 1)]
    assert torch.equal(original, data.mask)
    assert torch.equal(changed.mask[1], original[1])
    assert not changed.mask[:, -2:].any()
    live = [m for m, active in zip(v.actions, original[0]) if active]
    held = [m for m, active in zip(v.actions, changed.mask[0]) if active]
    assert (17, 23) not in live and (17, 23) in held
    proof = Defence(v)
    assert proof.check(live, 1, False) == set(live)
    assert proof.check(held, 1, True) == set(held)
    for _, w in alternate(v, Random(822)):
        new, _ = recover([w], encode([w], informed=True))
        assert torch.equal(new.mask[0], changed.mask[0, : len(w.actions)])
        break
    else:
        pytest.fail("no compatible observation")
    # The public history alone does not justify reopening if one safe move is live.
    replacement = original.clone()
    replacement[0, v.actions.index((17, 23))] = True
    assert recover(rows, data._replace(mask=replacement))[1] == []


def experimental_pair(tmp_path):
    if not (WEB / "tactic016.pt").exists():
        pytest.skip("optional 016 weights")
    if not (WEB / "replies045.json").exists():
        pytest.skip("optional 045 reply weights")
    out = tmp_path / "045.pt"
    options = {
        "committed": True,
        "material": WEB / "exchange037.json",
        "counter": 1,
        "extend": True,
    }
    build(WEB / "tactic016.pt", out, **options)
    root = load_actor(out)
    build(
        WEB / "tactic016.pt",
        out,
        **options,
        advantage=WEB / "advantage045.json",
        replies=WEB / "replies045.json",
    )
    return root, load_actor(out)


def test_frozen_045_preserves_the_039_root_and_recomputes_all_public_cases(tmp_path):
    from scripts.distill_replay import access, opportunities

    root, candidate = experimental_pair(tmp_path)
    case = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())[
        "engineer"
    ]
    v = view(case, 0)
    moves = dict(opportunities(v, tuple(case["move"])))["engineer"]
    info = access(root, v, moves)
    assert info == access(root, view(case, 1), moves)
    assert info["safe"] and not info["compare"] and info["order"] == 4
    assert info["shortlist"] == ((40, 5), (40, 10))
    assert info["prior"] == pytest.approx(0.031, abs=0.001)
    assert 0 <= info["freq"] < 0.1
    with pytest.raises(ValueError, match="reference"):
        access(candidate, v, moves)
    assert all(
        torch.equal(x, root.state_dict()[key])
        for key, x in candidate.state_dict().items()
    )
    assert candidate.search.advantage[1] == 0
    assert candidate.search.replies is not None
    cases = json.loads(Path(__file__).with_name("advantage_cases.json").read_text())
    for name, case in cases.items():
        v = view(case, 0)
        assert view(case, 1) == v
        dist = invariant(candidate, v, Random(457))
        assert sorted(dist) == sorted(probabilities(root, v))
        expected = tuple(case["trial"] if name == "veto" else case["move"])
        assert v.actions[dist.index(max(dist))] == expected


def test_probe_compares_public_alternative_without_overriding_confirmation(tmp_path):
    from scripts.distill_probe import probe

    base, actor = experimental_pair(tmp_path)
    case = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())[
        "engineer"
    ]
    move = tuple(case["move"])
    v = view(case, 0)
    result = probe(actor, base, v, move)
    assert probe(actor, base, view(case, 1), move) == result
    assert result["protected"] == 1 and result["direct"] == (31, 5)
    a, b = result["uniform"]["estimates"]
    assert a["gain"] < 0 < b["gain"] and not result["uniform"]["choose"]
    a, b = result["network"]["estimates"]
    assert a["gain"] == pytest.approx(-0.0589435, abs=1e-5)
    assert not result["network"]["choose"]
    # Samples can differ across builds. The second check may not override
    # the first draw's negative estimate, even if the second is positive.
    assert min(abs(b["gain"] - x) for x in (0.0158797, -0.0708690)) < 1e-5
    with pytest.raises(ValueError, match="alternative"):
        probe(actor, base, v, result["direct"])
    with pytest.raises(ValueError, match="reference"):
        probe(actor, actor, v, move)


def test_supplement_keeps_public_pair_fixed_and_excludes_overlapping_boards(tmp_path):
    from scripts.distill_coverage import augment, fingerprint, jobs

    case = json.loads(Path(__file__).with_name("reply_teacher.json").read_text())[
        "engineer"
    ]
    v = view(case, 0)
    attack, direct, other = (40, 5), (31, 5), (40, 10)
    assert augment(v, (attack, direct)) == (attack, direct, True)
    assert augment(v, (direct, attack)) == (attack, direct, True)
    assert augment(v, (direct, other)) is None
    worlds = paired(v, attack[1], holdout)
    assert fingerprint(worlds[0]) != fingerprint(worlds[1])
    for b in worlds:
        copy = Simulation(b, v.history).decision()
        assert copy == v
        assert augment(copy, (other, attack)) == (attack, direct, False)
        assert fingerprint(b) == fingerprint([-x for x in b[::-1]])
    game, row = example()
    assert row["board"] == fingerprint(game["initial"])
    for k in "abc":
        append(tmp_path / f"{k}.jsonl", [row])
    with pytest.raises(ValueError, match="overlapping"):
        list(jobs(tmp_path, tmp_path))


def test_export_preserves_every_reply_parameter(tmp_path):
    from scripts.export_replies import export

    torch.manual_seed(456)
    original = Replies(Actor(informed=True).state_dict()).learned()
    src, out = tmp_path / "train.pt", tmp_path / "weights.json"
    torch.save({"weights": original}, src)
    export(src, out)
    values = json.loads(out.read_text())["weights"]
    assert values.keys() == original.keys()
    for name, x in original.items():
        y = torch.tensor(values[name], dtype=torch.float32)
        assert torch.equal(x.view(torch.int32), y.view(torch.int32))
    with pytest.raises(FileExistsError):
        export(src, out)
    torch.save({"weights": {"bad": torch.tensor([float("nan")])}}, src)
    with pytest.raises(ValueError):
        export(src, tmp_path / "bad.json")
