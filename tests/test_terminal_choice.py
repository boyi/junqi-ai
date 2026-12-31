"""Pair by hidden draw, score only the terminal, decide from a private prefix."""

import json
from dataclasses import asdict, replace
from random import Random
from types import SimpleNamespace

import pytest
import torch
from test_return_plan import ALT, LOCAL, OLD, OWN, H

from junqi.envs.game import reconstruct, rotate
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import terminal_choice as policy
from scripts import terminal_eval as ev
from scripts import terminal_report as report
from scripts import terminal_study as study

GOOD = (0, 1, 0, 1)
EVEN = (1, 1, 0, 0)
BAD = (1, 0, 1, 0)
OFFER = policy.plan.Offer(19, OLD, ALT, False, True, None)


def test_both_policies_and_both_batches_must_prefer_switching():
    x = policy.Ballot((GOOD,) * 16)
    assert x.margins() == (16, 16, 16, 16)
    assert all(x.accept(m) for m in policy.MODES)
    tie = policy.Ballot((GOOD,) * 8 + (EVEN,) * 8)
    assert tie.accept("fast") and tie.accept("reply") and not tie.accept()
    split = policy.Ballot((GOOD,) * 8 + (BAD,) * 7 + (EVEN,))
    assert split.accept("mean") and not split.accept()
    fast_only = policy.Ballot(((0, 1, 1, 1),) * 16)
    assert fast_only.accept("fast") and fast_only.accept("mean")
    assert not fast_only.accept() and not fast_only.accept("reply")
    assert not policy.Ballot(()).accept()
    with pytest.raises(ValueError, match="unknown"):
        x.accept("future")
    for rows in ((GOOD,) * 15, ((1, 1, 1),) * 16, ((0, 0, 0.3, 1),) * 16):
        with pytest.raises(ValueError, match="matched"):
            policy.Ballot(rows)


def world(v, seed):
    evidence = policy.plan.Evidence(v.history, stable_sampling=True)
    board = opening(v)
    for t, r in Sampler(evidence, [[1] * 12] * 25).draw(Random(seed)).items():
        board[t] = -r
    assert Simulation(board, v.history).decision() == v
    return board


def test_same_private_history_shares_the_confirmation_and_resumes_the_plan(monkeypatch):
    v = reconstruct(OWN, 0, 0, H)
    boards = [world(v, s) for s in (11, 25)]
    assert boards[0] != boards[1]
    calls = []

    def reply(actor, u):
        policy.check(u)
        if len(u.history) == 19:
            return rotate((29, 44), 1)
        return rotate((44, 29), 1)

    class Player:
        actor = None

        def step(self, own, side, first, events, post):
            assert own == OWN and (side, first) == (0, 0)
            calls.append((len(events), post))
            return (ALT, "defend") if post is None else ((19, 18), None)

    monkeypatch.setattr(policy, "choose", reply)
    tree = policy.Replies(Player(), OWN, 0, 0, H, None)
    sims = list(policy.plan.starts(v, OLD, ALT, boards))[::2]
    for sim in sims:
        tree.search(sim)
        assert len(sim.prefix) == 5
    assert calls == [(20, None), (22, "defend")]
    assert sims[0].prefix == sims[1].prefix


def test_fallback_and_exactly_one_decision(monkeypatch):
    class Fixed:
        actor = None

        def step(self, own, side, first, h, state):
            return (OLD if h == H else ALT), None

    def fail(*args, **kw):
        raise ValueError("cannot reproduce public history")

    monkeypatch.setattr(policy.plan, "armies", fail)
    trial = policy.Trial(Fixed())
    assert trial.step(OWN, 0, 0, H) == (OLD, None)
    assert trial.rule.offer == OFFER and trial.ballot == policy.Ballot(())
    monkeypatch.setattr(policy, "evaluate", lambda *_: pytest.fail("second comparison"))
    assert trial.step(
        OWN, 0, 0, H + [[0, *OLD, 0, -1, -1], [1, 29, 44, 0, -1, -1]]
    ) == (ALT, None)


def test_rejects_hidden_enemy_ranks_stale_proposals_and_invalid_pairs(monkeypatch):
    v = reconstruct(OWN, 0, 0, H)
    rule = SimpleNamespace(offer=replace(OFFER, ply=17))
    with pytest.raises(ValueError, match="current"):
        policy.evaluate(rule, OWN, 0, 0, H, None)
    rule.offer = OFFER
    with pytest.raises(ValueError, match="different"):
        policy.evaluate(rule, OWN, 0, 0, H, None, seeds=(1, 1))
    monkeypatch.setattr(
        policy, "reconstruct", lambda *_: replace(v, board=(-9, *v.board[1:]))
    )
    with pytest.raises(ValueError, match="unmasked"):
        policy.evaluate(rule, OWN, 0, 0, H, None)
    case = ev.Case("127", 115, "128", OWN, 0, H)
    with pytest.raises(ValueError, match="wrong fork"):
        ev.verify_line(case, OFFER, world(v, 3), [[[0, *ALT, 0, -1, -1]]] * 4, GOOD)
    with pytest.raises(ValueError, match="nonterminal"):
        ev.verify_line(case, OFFER, world(v, 3), [[[0, *OLD, 0, -1, -1]]] * 4, GOOD)


def test_malformed_archive_and_decision_exclude_tournament_labels(
    tmp_path, monkeypatch
):
    f = tmp_path / "sample"
    row = {"board": OWN, "first": 0, "score": 1, "events": H}
    header = {
        "ply": 19,
        "old": OLD,
        "new": ALT,
        "late": False,
        "clears": True,
        "counts": [5, 0, 0],
    }
    d = {"early": {"score": 0, "offer": header}}
    groups = {"129": ("119", [row] * 8, {1: d})}
    f.write_text("")
    with pytest.raises(ValueError, match="incomplete"):
        ev.load(groups, f)
    case, o = next(ev.cases(groups))
    with pytest.raises(ValueError, match="wrong position"):
        ev.checked(case, o, {"group": "129", "game": 1, "ply": 17})
    ballot = policy.Ballot((GOOD,) * 16)
    entry = json.dumps({"group": "129", "game": 1}) + "\n"
    monkeypatch.setattr(ev, "checked", lambda *args: ballot)
    f.write_text(entry * 2)
    with pytest.raises(ValueError, match="repeated"):
        ev.load(groups, f)
    f.write_text(json.dumps({"group": "129", "game": 2}))
    with pytest.raises(ValueError, match="unexpected"):
        ev.load(groups, f)
    assert report.switch(d, ballot, "agree")
    d["early"].update(score=1, events=[], board=[0] * 60)
    assert report.switch(d, ballot, "agree")
    assert report.population("129", "119") != report.population("130", "119")
    assert not report.switch({}, None, "agree")


def test_diagnostics_are_paired_and_do_not_change_the_decision():
    ballot = policy.Ballot((GOOD,) + (EVEN,) * 7 + (GOOD,) * 8)
    assert ballot.accept() and report.flips(ballot) == 1
    assert report.flips(policy.Ballot((GOOD,) * 16)) == 0
    tie = policy.Ballot((BAD, GOOD) + (EVEN,) * 6 + (GOOD,) * 8)
    assert not tie.accept() and report.flips(tie) == 1
    old = [[0, *OLD, 0], [1, 29, 44, 0], [0, *ALT, 0]]
    new = [[0, *ALT, 0], [1, 44, 29, 0]]
    info = {"ply": 19, "seconds": [2, 3], "paths": [[old, old, old, new]] * 16}
    data = [{"score": 0.5, "events": H + old}] * 8
    branches = {
        k: {"early": {"offer": asdict(OFFER), "score": s, "events": H + new}}
        for k, s in ((1, 1), (6, 0))
    }
    rows = {("130", 1): (ballot, info), ("130", 6): (tie, info)}
    r = report.summarize({"130": ("119", data, branches)}, rows)["new"]
    assert r["table"]["agree"]["wdl"] == [1, 7, 0]
    assert r["table"]["early"]["wdl"] == [1, 6, 1]
    assert r["table"]["agree"]["diff"] == 0.5
    c = r["diagnostics"]
    assert c["sensitive"] == c["sensitive_accepted"] + 1 == 2
    assert c["fast_2"] == 2 and c["reply_2"] == c["arms_2"] == 4
    assert c["arms_3"] == 2 and c["arms_4"] == 0


def test_same_move_with_wrong_combat_breaks_the_next_prefix():
    from collections import Counter

    actual = [[0, *OLD, 0], [1, 29, 44, 3], [0, *ALT, 0]]
    other = [actual[0], [1, 29, 44, 1], actual[2]]
    counts = Counter()
    info = {"ply": 1, "paths": [[other, other, actual, actual]]}
    game = {"events": actual}
    report.coverage(counts, info, game, game)
    assert counts["fast_2_moves"] == counts["fast_2_combats"] == 2
    assert (
        counts["fast_2_results"] == counts["fast_2"] == counts["fast_3_prefixes"] == 0
    )
    assert counts["reply_2_results"] == counts["reply_3_prefixes"] == 2


def test_repeat_keeps_the_prefix_and_checks_the_first_seed_pair(monkeypatch):
    case = ev.Case("127", 115, "128", OWN, 0, H)
    ballot = policy.Ballot((GOOD,) * 16)
    monkeypatch.setattr(report, "restore", lambda *args: ("rule", "post"))

    def draw(rule, own, seat, first, h, post, *, seeds):
        assert (rule, own, seat, first, h, post) == ("rule", OWN, 0, 0, H, "post")
        return ballot if seeds == policy.SEEDS else policy.Ballot(())

    monkeypatch.setattr(policy, "evaluate", draw)
    rr = report.repeat(case, OFFER, ballot, 2)
    assert [r["pick"] for r in rr] == [True, False]
    assert rr[1]["seeds"] == (13003, 13004) and rr[1]["size"] == 0
    with pytest.raises(ValueError, match="first draw"):
        report.repeat(case, OFFER, policy.Ballot(()), 1)
    with pytest.raises(ValueError, match="positive"):
        report.repeat(case, OFFER, ballot, 0)


def test_offline_template_loads_the_selected_pair_lazily():
    items = [
        (
            (1,),
            (1, 0, "校验", "原着", "换着"),
            {"own": OWN[30:], "at": 18, "samples": []},
        )
    ]
    page = study.page(items)
    assert "假想敌阵" in page and "selectGame(0)" in page
    assert "pack.actual[0].moves.slice(0,pack.at)" in page


@LOCAL
@torch.no_grad()
def test_115_terminal_quartets_reproduce_on_both_physical_seats():
    ev.arena.search.setup()
    case = ev.Case("127", 115, "128", OWN, 0, H)
    key, o, ballot, paths, _ = ev.compare(case)
    assert key == case.key and o == OFFER
    assert ballot.margins() == (2, -3, 1, -2)
    assert not ballot.accept() and ballot.accept("fast")
    assert len(paths) == 16 and all(len(quartet) == 4 for quartet in paths)
    record = {
        "group": "127",
        "game": 115,
        "ply": 19,
        "scores": ballot.rows,
        "paths": [[[list(e) for e in line] for line in q] for q in paths],
    }
    assert ev.checked(case, o, record) == ballot
    record["scores"] = [(0, 0, 0, 0), *ballot.rows[1:]]
    with pytest.raises(ValueError, match="incorrect terminal reward"):
        ev.checked(case, o, record)
