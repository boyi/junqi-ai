"""The second sample is chosen from the same information but a separate stream."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from zlib import crc32

import pytest
import torch

from junqi._engine import Game, raids
from junqi.agents.baselines import rule
from junqi.agents.inference import probabilities
from junqi.envs.game import BOARD, RULES
from junqi.models.policy import load_actor
from junqi.search.confirm import WORLDS, confirmation, samples
from junqi.search.evidence import Evidence
from junqi.search.paired import PairedValue
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from junqi.web.service import BUNDLED
from scripts.audit_raids import audit
from scripts.confirm_candidate import build, prefix
from scripts.defence_recall import candidates, first_approach
from scripts.verify_containment import load_pair


CASES = json.loads(Path(__file__).with_name("confirm_cases.json").read_text())


@pytest.fixture(scope="module")
def actor():
    torch.set_num_threads(1)
    return load_actor(BUNDLED["TACTIC-012"])


def inputs(actor, name):
    case = CASES[name]
    v = prefix(case)
    assert v == prefix(case, 1)
    e = Evidence(v.history)
    actions = [tuple(m) for m in case["moves"]]
    assert set(actions) <= set(v.actions)
    return v, e, actor.search.distribution(e, v.history).tolist(), actions


@pytest.mark.parametrize("name", CASES)
def test_masked_resampling_is_independent_and_replayable(actor, name):
    v, e, rows, actions = inputs(actor, name)
    worlds = list(samples(v, e, rows, actions))
    assert len(worlds) == WORLDS
    assert worlds == list(samples(replace(v, actions=v.actions[::-1]), e, rows, actions))
    first = Random(crc32(str((v.board, v.history, "paired")).encode()))
    sampler = Sampler(e, rows)
    proposals = []
    for board, risk in worlds:
        guess = sampler.draw(first)
        proposals.append([guess[t] for t in sorted(guess)])
        sim = Simulation(board, v.history)
        assert sim.decision() == v
        assert board[30:] == opening(v)[30:]
        current, p, quiet = sim.game.get_global_state()
        assert p == 0 and risk == raids(current, quiet, actions)
    assert proposals != [[-k for k in b[:30] if k] for b, _ in worlds]
    other = Simulation(worlds[-1][0], v.history).decision()
    assert list(samples(other, e, rows, actions)) == worlds
    assert list(samples(other, e, rows, actions[::-1])) == [(b, r[::-1]) for b, r in worlds]


@torch.no_grad()
def test_both_policies_use_their_own_view_and_count_terminals(actor):
    v, e, rows, actions = inputs(actor, "race")
    report = confirmation(actor, v, e, rows, actions, [0, 0])
    assert report["reason"] == "value"
    rev = confirmation(actor, v, e, rows, actions[::-1], [0, 0])
    assert report["gain"] == pytest.approx(-rev["gain"], abs=1e-6)
    assert report["accept"] == (report["gain"] > 0.025)
    expected = torch.zeros(2, 2, 2)
    fast = load_actor(BUNDLED["TACTIC-004"])
    for b, _ in samples(v, e, rows, actions):
        for policy in (0, 1):
            for k, action in enumerate(actions):
                sim = Simulation(b, v.history)
                sim.move(action)
                for ply in range(2, 9):
                    game = sim.game
                    if not game.is_terminal():
                        obs = sim.decision()
                        if policy and game.current_player():
                            index = rule(obs)
                        else:
                            p = probabilities(fast, obs)
                            index = p.index(max(p))
                        sim.move(obs.actions[index])
                    if ply in (4, 8):
                        if game.is_terminal():
                            value = (1 + game.get_rewards()[0]) / 2
                        else:
                            board, side, _ = game.get_global_state()
                            tensor = torch.tensor([board + [1 - 2 * side]])
                            value = actor.search.value(tensor).sigmoid().item()
                        expected[ply // 4 - 1, policy, k] += value / WORLDS
    torch.testing.assert_close(torch.tensor(report["estimates"]), expected)
    assert confirmation(actor, v, e, rows, actions, [0.5, 0])["reason"] == "defence"


def test_exposure_veto_even_if_original_draws_favoured_switch(actor):
    v, e, rows, actions = inputs(actor, "exposure")
    info = confirmation(actor, v, e, rows, actions, [0.75, 0])
    assert info["risk"][1] > info["risk"][0]
    assert not info["accept"] and info["reason"] == "exposure"


def test_audit_compares_at_the_exposed_prefix_without_showing_the_layout(actor):
    v, e, rows, moves = inputs(actor, "exposure")
    board = next(b for b, r in samples(v, e, rows, moves) if r == [False, True])
    game = Game(board, 0)
    events = [game.step((x, y)) for _, x, y, *_ in v.history]
    events.append(game.step(moves[1]))
    while not game.is_terminal():
        events.append(game.step(game.get_legal_actions()[0]))
    record = dict(
        game=29, board=BOARD, rules=RULES, initial=board, first=0,
        players=["a", "b"], events=events, result=game.result(),
    )
    seen, reports = [], []

    def other(view):
        seen.append(view)
        return moves[0] if view == v else view.actions[0]

    totals = {"a": Counter(), "b": Counter()}
    audit(record, totals, opponent={"a": other, "b": other}, report=reports.append)
    assert v in seen and totals["a"]["other_avoids"] >= 1
    assert dict(game=29, ply=83, player="a", move=moves[1], alternative=moves[0]) in reports


def test_recall_includes_zero_weight_moves_and_replays_only_possible_worlds(actor):
    v, e, rows, moves = inputs(actor, "exposure")
    result = candidates(actor, v, 361711, 4)
    ranked, positive, counts = result
    assert 0 < positive < len(ranked)
    assert len(set(ranked)) == len(ranked)
    assert set(ranked) <= set(v.actions)
    assert result == candidates(actor, replace(v, actions=v.actions[::-1]), 361711, 4)
    rng, sampler = Random(361711), Sampler(e, rows)
    expected = []
    for _ in range(4):
        board = opening(v)
        for token, rank in sampler.draw(rng).items():
            board[token] = -rank
        sim = Simulation(board, v.history)
        assert sim.decision() == v
        current = sim.game.get_global_state()[0]
        expected.append(raids(current, v.quiet, ranked))
    assert counts == list(map(sum, zip(*expected, strict=True)))
    with pytest.raises(ValueError):
        candidates(actor, v, 361711, 0)


def test_first_approach_keeps_original_on_tie_and_ignores_result(actor, monkeypatch):
    v, e, rows, moves = inputs(actor, "exposure")
    board, _ = next(samples(v, e, rows, moves))
    game = Game(board, 0)
    events = [game.step((i, j)) for _, i, j, *_ in v.history]
    events.append(game.step(moves[0]))
    record = dict(
        game=1, board=BOARD, rules=RULES, initial=board, first=0,
        players=["a", "b"], events=events,
    )
    seen = []

    def tied(base, view, seed, draws):
        k = len(view.history)
        seen.append(k)
        original = tuple(events[k][1:3])
        other = next(m for m in view.actions if m != original)
        return [other, original], 2, [0, 0]

    def recorded(actor, view):
        return tuple(events[len(view.history)][1:3])

    monkeypatch.setattr("scripts.defence_recall.candidates", tied)
    monkeypatch.setattr("scripts.defence_recall.choose", recorded)
    for winner, score in [(0, 1), (1, 0), (2, 0.5)]:
        record["result"] = [winner, "quiet" if winner == 2 else "flag"]
        row, = first_approach(record, actor, actor, 361711, 4)
        assert row["original"] == row["outcome"] == score
        assert row["move"] == row["risk_only"]
        assert row["ply"] == seen[0] + 1
    assert seen == [seen[0]] * 3


def test_confirmation_checkpoint_is_opt_in_and_backbone_frozen(tmp_path):
    torch.set_num_threads(1)
    x = torch.load(BUNDLED["TACTIC-010"], weights_only=True)
    x.update(raid=True, coverage=True, contain=True, intercept=True)
    base, paired, new = (tmp_path / (name + ".pt") for name in ("base", "paired", "new"))
    torch.save(x, base)
    torch.save(dict(x, confirm=True), paired)
    with pytest.raises(ValueError, match="confirmation"):
        load_actor(paired)
    x.update(paired=PairedValue().state_dict(), paired_margin=0.1)
    torch.save(x, paired)
    build(base, paired, new)
    model, control = load_pair(new, base, "confirm")
    assert model.search.confirm and model.search.margin == 0.025
    assert not control.search.confirm and not load_actor(paired).search.confirm
    with pytest.raises(ValueError):
        load_pair(new, base, "paired")
    with pytest.raises(ValueError):
        load_pair(paired, base, "confirm")
    with pytest.raises(FileExistsError):
        build(base, paired, paired)
    torch.save(dict(x, contain=False), paired)
    with pytest.raises(ValueError):
        build(base, paired, tmp_path / "bad.pt")
