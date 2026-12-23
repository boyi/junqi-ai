"""No secret ranks in the relay choice, including suggested but rejected moves."""

from dataclasses import replace
import json
from pathlib import Path
from random import Random

import pytest
import torch

from junqi._engine import relays
from junqi.agents.inference import probabilities
from junqi.envs.game import BOARD, RULES
from junqi.models.policy import load_actor
from junqi.search.defences import DefenceNet, sample
from junqi.search.evidence import Evidence
from junqi.search.paired import PairedValue
from junqi.search.relay import exposure
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts.confirm_candidate import prefix
from scripts.defence_trials import check
from scripts.verify_containment import defence_decision, divergence, load_pair


CASES = json.loads(Path(__file__).with_name("relay_cases.json").read_text())


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("relay")
    torch.set_num_threads(1)
    torch.manual_seed(2100)
    p = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    p.update(raid=True, coverage=True, contain=True, intercept=True, confirm=True,
             paired=PairedValue().state_dict(), paired_margin=1, defences=DefenceNet().state_dict())
    torch.save(p, d / "base.pt")
    torch.save(dict(p, relay=True), d / "relay.pt")
    return d, *load_pair(d / "relay.pt", d / "base.pt", "relay")


def test_checkpoint_switch_and_no_control_drift(models):
    d, candidate, base = models
    assert candidate.search.relay and not base.search.relay
    p = torch.load(d / "base.pt", weights_only=True)
    torch.save(dict(p, relay=True, paired_margin=0.5), d / "wrong.pt")
    with pytest.raises(ValueError, match="different setting"):
        load_pair(d / "wrong.pt", d / "base.pt", "relay")
    for setting in [1, "yes"]:
        torch.save(dict(p, relay=setting), d / "bad.pt")
        with pytest.raises(ValueError, match="relay"):
            load_actor(d / "bad.pt")
    del p["defences"]
    torch.save(dict(p, relay=True), d / "bad.pt")
    with pytest.raises(ValueError, match="relay"):
        load_actor(d / "bad.pt")


@pytest.mark.parametrize("name", CASES)
def test_common_draws_unchanged_by_side_and_action_order(models, name):
    _, candidate, _ = models
    q = CASES[name]
    v = prefix(q)
    assert v == prefix(q, 1)
    assert all(r >= 0 or r in (-12, -13) for r in v.board)
    e = Evidence(v.history)
    rows = candidate.search.distribution(e, v.history).tolist()
    moves = list(map(tuple, q["moves"]))
    rev = replace(v, actions=v.actions[::-1])
    a = list(sample(v, e, rows))
    b = list(sample(rev, e, rows, tag="relay-check", count=32))
    assert b[:16] != a == list(sample(rev, e, rows))
    for boards in [a, b]:
        solo, extra = exposure(v, boards, moves)
        assert all(k >= 0 for k in extra)
        assert exposure(rev, boards, moves[::-1]) == (solo[::-1], extra[::-1])
        assert [s + t for s, t in zip(solo, extra)] == [
            sum(relays(board, v.quiet, [m])[0] for board in boards) for m in moves
        ]
    assert probabilities(candidate, v) == pytest.approx(probabilities(candidate, rev)[::-1])


def test_same_decision_when_true_exposure_changes(models):
    _, candidate, base = models
    q = CASES["only_escape"]
    v = prefix(q)
    info = defence_decision(candidate, base, v)
    assert info["accept"] and info["weight"] == 0
    assert info["moves"] == list(map(tuple, q["moves"]))
    # The synthetic model uses the bundled encoder and its own rank weights.
    expected = {k: info[k] for k in ("solo", "extra", "check_solo", "check_extra")}
    assert check(candidate, base, dict(q, **expected)) == info
    with pytest.raises(ValueError, match="unexpected defence"):
        check(candidate, base, dict(q, **expected, accept=False))
    e = Evidence(v.history)
    sampler = Sampler(e, base.search.distribution(e, v.history).tolist())
    seen = set()
    rng = Random(2105)
    for _ in range(128):
        initial = opening(v)
        for t, r in sampler.draw(rng).items():
            initial[t] = -r
        sim = Simulation(initial, v.history)
        assert sim.decision() == v
        b = sim.game.get_global_state()[0]
        actual = relays(b, v.quiet, info["moves"])
        if actual[0] in seen:
            continue
        seen.add(actual[0])
        games = []
        for seat, m in enumerate(reversed(info["moves"])):
            s = Simulation(initial, v.history)
            s.move(m)
            events = [[p, i, j, result, a, b] for p, i, j, result, _, a, b in s.history]
            games.append(dict(
                first=v.history[0][0], initial=initial, players=["a", "b"][::1-2*seat],
                game=seat + 1, board=BOARD, rules=RULES, events=events,
            ))
        row = divergence(*games, candidate, base, "relay")
        assert row["actual_relay"] == actual
        assert all(row[k] == v for k, v in info.items())
        if len(seen) == 2:
            break
    assert seen == {True, False}


@pytest.mark.skipif("TACTIC-020" not in BUNDLED, reason="optional 020 weights")
def test_real_policy_replays_all_cases(tmp_path):
    base = BUNDLED["TACTIC-020"]
    p = torch.load(base, map_location="cpu", weights_only=True)
    torch.save(dict(p, relay=True), tmp_path / "new.pt")
    new, old = load_pair(tmp_path / "new.pt", base, "relay")
    for case in CASES.values():
        check(new, old, case)
