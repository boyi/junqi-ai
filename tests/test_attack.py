"""Regression prefixes contain our formation and public events only."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from junqi._engine import attack_support
from junqi.models.policy import load_actor
from junqi.search import attack
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts.check_draws import choose
from scripts.confirm_candidate import prefix
from scripts.shuttle_pooled import setups
from scripts.verify_containment import attack_decision, load_pair


CASES = json.loads(Path(__file__).with_name("attack_cases.json").read_text())


def test_proof_and_sample_have_different_contracts():
    for case in CASES.values():
        v = prefix(case)
        assert prefix(case, 1) == v
        guard = Guard(v, Evidence(v.history))
        depth, actions = attack.prove(v, guard.known)
        assert depth == case["depth"]
        if depth:
            assert tuple(case["moves"][1]) in actions
        else:
            assert actions == []


def test_model_switches_are_explicit(tmp_path):
    path = tmp_path / "bad"
    raw = torch.load(BUNDLED["TACTIC-010"], map_location="cpu", weights_only=True)
    for field, value in (("forcing", 1), ("forcing", True), ("conditional", True)):
        torch.save(dict(raw, **{field: value}), path)
        with pytest.raises(ValueError, match=field):
            load_actor(path)


@pytest.mark.parametrize("failure", ["first", "check", "fusion", "counterattack", "none"])
def test_reject_disagreement_or_any_new_counterattack(monkeypatch, failure):
    v = prefix(CASES["race"])
    original, alternative = map(tuple, CASES["race"]["moves"])
    monkeypatch.setattr(attack, "options", lambda *args: [alternative])
    monkeypatch.setattr(attack, "sample", lambda *args, count, **kw: range(count))

    def counts(board, quiet, worlds, moves):
        if len(worlds) == 16:
            return [(0, False), (11 if failure == "first" else 12, True)]
        if len(worlds) == 32:
            return [(17 if failure == "check" else 16, True), (24, True)]
        return [(36, failure != "fusion")]

    monkeypatch.setattr(attack, "attack_support", counts)
    # Same total number of losses, but a newly vulnerable world must veto.
    monkeypatch.setattr(attack, "relays",
                        lambda b, *_: [b == 1, b == (2 if failure == "counterattack" else 1)])
    result = attack.proposed(v, original, None, None, None, None)
    assert bool(result and result["accept"]) == (failure == "none")


@pytest.mark.skipif("TACTIC-020" not in BUNDLED, reason="optional 020 weights")
def test_replay_choices_with_swapped_hands_and_different_truths(tmp_path):
    torch.set_num_threads(1)
    p = torch.load(BUNDLED["TACTIC-020"], map_location="cpu", weights_only=True)
    p.update(relay=True, balanced=True, pooled=True)
    old, proof, both = [tmp_path / n for n in ("old", "proof", "both")]
    torch.save(p, old)
    torch.save(dict(p, forcing=True), proof)
    torch.save(dict(p, forcing=True, conditional=True), both)
    strict, _ = load_pair(proof, old, "forcing")
    new, base = load_pair(both, old, "attack")
    with pytest.raises(ValueError):
        load_pair(proof, old, "attack")
    for case in CASES.values():
        v = prefix(case)
        original, changed = map(tuple, case["moves"])
        assert choose(base, v) == original and choose(new, v) == changed
        assert choose(strict, v) == (changed if case["depth"] else original)
        expected = {k: x for k, x in case.items()
                    if k not in ("first", "origin", "own", "steps", "flags", "moves")}
        for alt in (prefix(case, 1), replace(v, actions=v.actions[::-1])):
            result = attack_decision(new, alt, original)
            assert result == dict(expected, moves=[original, changed])

    v = prefix(CASES["race"])
    move = tuple(CASES["race"]["moves"][1])
    seen = set()
    for board in setups(new, v, 32):
        sim = Simulation(board, v.history)
        actual = sim.game.get_global_state()[0]
        wins = attack_support(v.board, v.quiet, [actual], [move])[0][0]
        if wins not in seen:
            assert v == sim.decision()
            assert choose(new, sim.decision()) == move
            seen.add(wins)
    assert seen == {0, 1}
