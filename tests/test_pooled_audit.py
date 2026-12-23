"""Independent checks for the pooled retrospective experiments."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from junqi._engine import relays
from junqi.search.balanced import assignments
from junqi.search.defences import DefenceNet
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.paired import PairedValue
from junqi.search.sampling import opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts import compare_challengers
from scripts.check_draws import choose
from scripts.confirm_candidate import prefix
from scripts.flag_race import attack, predict
from scripts.probe_pooled import probe
from scripts.score_pooled import estimate, held_games
from scripts.trace_pooled import before_defence, trace
from scripts.verify_containment import load_pair


FIXTURES = Path(__file__).with_name("pooled_cases.json")
CASES = json.loads(FIXTURES.read_text())


def models(tmp_path, real=False):
    torch.set_num_threads(1)
    torch.manual_seed(2303)
    path = BUNDLED["TACTIC-020" if real else "TACTIC-010"]
    data = torch.load(path, weights_only=True)
    if not real:
        data.update(raid=True, coverage=True, contain=True, intercept=True, confirm=True,
                    paired=PairedValue().state_dict(), paired_margin=1,
                    defences=DefenceNet().state_dict())
    data.update(relay=True, balanced=True)
    base, candidate = tmp_path / "old.pt", tmp_path / "new.pt"
    torch.save(data, base)
    torch.save(dict(data, pooled=True), candidate)
    return load_pair(candidate, base, "pooled")


def test_attack_requires_winning_the_race_and_beating_every_reply():
    b = [0] * 60
    b[56], b[1], b[11], b[49] = 12, -12, 9, -2
    assert attack(b, 67, (11, 6))
    assert not attack(b, 68, (11, 6))
    assert not attack(b, 69, (11, 6))
    b[51] = -2
    assert not attack(b, 0, (11, 6))
    b[6] = 9
    assert attack(b, 69, (6, 1))


def test_different_actual_attacks_same_estimates_and_choice(tmp_path):
    new, old = models(tmp_path)
    assert new.search.pooled and not old.search.pooled
    case = json.loads(FIXTURES.with_name("balanced_cases.json").read_text())["regression"]
    v = prefix(case)
    actions = list(map(tuple, case["moves"]))
    e = Evidence(v.history)
    rows = old.search.distribution(e, v.history).tolist()
    expected = estimate(new, v, actions)
    expected_race = predict(new, v, actions)
    expected_choice = choose(new, v)
    seen = set()
    for world in assignments(v, e, rows, count=128, tag="different-truth"):
        b = opening(v)
        for t, r in zip(ORIGINS, world, strict=True):
            b[t] = -r
        sim = Simulation(b, v.history)
        actual = relays(sim.game.get_global_state()[0], v.quiet, [(5, 6)])[0]
        if actual in seen:
            continue
        seen.add(actual)
        masked = sim.decision()
        assert masked == v
        torch.testing.assert_close(estimate(new, masked, actions), expected)
        assert predict(new, masked, actions) == expected_race
        assert choose(new, masked) == expected_choice
    assert seen == {True, False}
    with pytest.raises(ValueError, match="distinct"):
        estimate(new, v, [actions[0]] * 2)
    reverse = replace(v, actions=v.actions[::-1])
    assert predict(new, reverse, actions) == expected_race


@pytest.mark.skipif("TACTIC-020" not in BUNDLED, reason="optional 020 weights")
def test_real_policy_order_and_veto_regressions(tmp_path):
    new, old = models(tmp_path, real=True)
    root = before_defence(old)
    for name, case in CASES.items():
        v = prefix(case)
        assert v == prefix(case, 1)
        report = trace(root, old, new, v)
        assert report["moves"] == list(map(tuple, case["moves"]))
        assert report["rotated"] == list(map(tuple, case["rotated"]))
        if name in ("handoff", "veto"):
            for stage in ("old", "new"):
                expected = stage == ("new" if name == "handoff" else "old")
                assert report[stage]["relay"]["accept"] is expected
    rows = list(probe(new, old, CASES["race"], 32, teacher=True))
    assert all(z["score"] == 0 for r in rows for z in r["lines"])
    assert sum(r["lines"][1]["intervention"]["short"] for r in rows) == 26


def test_held_panel_requires_a_unique_source_game(tmp_path):
    source, labels = tmp_path / "games", tmp_path / "held"
    source.write_text('{"game":1}\n')
    labels.write_text('{"source":0,"game":1}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        list(held_games([source], labels))
    labels.write_text('{"source":-1,"game":1}\n')
    with pytest.raises(ValueError, match="unknown"):
        list(held_games([source], labels))


def test_common_opponent_blocks_mismatched_seats_and_checkpoints(tmp_path, monkeypatch):
    # Test only the checks across runs. read_run checks each individual duel.
    new, old, opponent = [tmp_path / n for n in ("new", "old", "opponent")]
    for folder in (new, old):
        folder.mkdir()
        (folder / "evaluation.json").write_text(json.dumps(dict(a=str(folder), b=str(opponent))))
    monkeypatch.setattr(compare_challengers, "load_pair", lambda *_: (None, None))
    games = [dict(initial=[1], first=0, game=i, players=seats, result=[0, "flag"], events=[])
             for i, seats in enumerate((["a", "b"], ["b", "a"]), 1)]
    other = [dict(g) for g in games]
    monkeypatch.setattr(compare_challengers, "read_run",
                        lambda folder, _: (games if folder == new else other, "fixed"))
    args = (new, old, opponent, [(new, old)], 12)
    out = compare_challengers.compare(*args)
    assert out["pairs"] == 1 and out["delta"] == 0
    other[0]["first"] = 1
    with pytest.raises(ValueError, match="unmatched"):
        compare_challengers.compare(*args)
    with pytest.raises(ValueError, match="opponent"):
        compare_challengers.compare(new, old, old, [(new, old)], 12)
