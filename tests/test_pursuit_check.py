"""Masked regressions from the frozen 182 vs 061 match, never human data."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from junqi import challenge119, challenge182, challenge184
from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140
from junqi.search import pursuit_check as pc
from junqi.web.service import Service
from scripts import prevent_pressure, route_variants
from scripts.branch_audit import unchanged

ROOT = Path(__file__).parents[1]
CASES = json.loads((Path(__file__).with_name("prevent_cases.json")).read_text())
FROZEN = pytest.mark.skipif(
    not all((ROOT / f).exists() for f in challenge119.FILES),
    reason="needs frozen weights",
)


def example(case=CASES[0]):
    return reconstruct(case["own"], 0, case["first"], case["history"])


def test_only_reconstruct_friendly_setup_and_public_history():
    c = CASES[0]
    v = example(c)
    move, chase = tuple(c["old"]), tuple(c["chase"])

    def step(own, seat, first, h):
        assert own == c["own"] and seat == 0 and first == c["first"]
        assert [list(e) for e in h] == c["history"] + [
            [0, *move, 0, -1, -1],
            [1, *chase, 0, -1, -1],
        ]
        u = reconstruct(own, seat, first, h)
        assert all(r >= 0 or r in (-12, -13) for r in u.board)
        return next(a for a in u.actions if not u.board[a[1]]), None

    assert pc.exposed(SimpleNamespace(step=step), v, move, chase, strict=False)
    b = list(v.board)
    b[b.index(-13)] = -8
    with pytest.raises(ValueError, match="unmasked"):
        pc.propose(SimpleNamespace(actor=None), replace(v, board=tuple(b)), move)


@pytest.mark.parametrize("pending", [True, False])
def test_respect_an_incoming_or_outgoing_plan(pending):
    state, empty = advance140.State(early=True), advance140.State()
    before, post = (state, empty) if pending else (None, state)
    fake = SimpleNamespace(actor=None, step=lambda *args: ((1, 2), post))
    assert pc.Player(fake, fake).step([], 1, 0, [], before) == ((1, 2), post)


def test_history_mismatch_keeps_threat_without_relying_on_policy(monkeypatch):
    monkeypatch.setattr(pc.intent, "agreements", lambda *a, **kw: 1)
    assert pc.justified(None, None, None, None, None)


@pytest.mark.parametrize("hits", [0, 5, 6, 12])
def test_count_only_predicted_chases_that_cause_a_loss(hits, monkeypatch):
    v = example()
    primary = tuple(CASES[0]["chase"])
    harmless = (5, 10)
    predictor = SimpleNamespace(actor=None, base=SimpleNamespace(nets=[]))
    monkeypatch.setattr(pc.intent, "agreements", lambda *a, **kw: 2)
    monkeypatch.setattr(pc.paired_reserve, "sample", lambda *a, **kw: list(range(12)))
    monkeypatch.setattr(pc.pursuit_trap, "traps", lambda *_: {primary, harmless})
    monkeypatch.setattr(
        pc.intent, "reply", lambda p, v, b, m: primary if b < hits else harmless
    )
    checked = []

    def safe(base, v, old, r, *, strict):
        assert r == harmless and not strict
        checked.append(r)
        return False

    monkeypatch.setattr(pc, "exposed", safe)
    assert pc.justified(predictor, v, None, primary, None) == (hits >= 6)
    assert len(checked) <= 1


@FROZEN
@pytest.mark.parametrize("case", CASES, ids=[str(k["game"]) for k in CASES])
def test_confirmed_and_rejected_rescues_both_seats(case):
    torch.set_num_threads(1)
    bot = challenge184.load()[1].player
    v = example(case)
    f, h = case["first"], case["history"]
    old, new, chase = (tuple(case[k]) for k in ("old", "new", "chase"))
    move = new if case["accepted"] else old
    wide = pc.propose(bot.base, v, old, robust=False)
    assert (wide.new, wide.chase) == (new, chase)
    boards = list(route_variants.draws(v, 3, 18401))
    for i, board in enumerate(boards):
        for own, side, first, events in unchanged(v, board, f, h):
            if i == side:
                m, state = bot.step(own, side, first, events)
                assert rotate(m, side) == move and state == advance140.State()
    if case["accepted"]:
        assert set(prevent_pressure.exercise(boards, f, h, bot.base, old, chase)) == {
            "exposed"
        }
        assert set(prevent_pressure.exercise(boards, f, h, bot, new, chase)) == {
            "blocked"
        }


@FROZEN
def test_challenge_uses_a_separate_manifest_and_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("JUNQI_STUDY", str(tmp_path))
    trial = challenge184.load()
    assert trial[1].digest != challenge182.load()[1].digest
    tag = challenge184.TAG
    app = Service(trials={tag: trial})
    assert app.catalog()["models"] == [tag]
    for consent in (False, True):
        token = app.handle({"op": "new", "model": tag, "side": 0, "first": 0})["token"]
        app.handle(
            {
                "op": "begin",
                "token": token,
                "volunteer": consent,
                "participant": "a" * 32,
            }
        )
        report = challenge184.report(trial[1])
        assert report["model"] == tag
        assert report["started"] == int(consent)
        assert report["completed"] == 0


@FROZEN
def test_exit_can_be_uncertain_even_when_the_original_danger_was_certain():
    # Machine game 184-102. 26 can be either a brigade or a division.
    torch.set_num_threads(1)
    case = json.loads(Path(__file__).with_name("prevent_exit.json").read_text())
    v = example(case)
    player = challenge184.load()[1].player
    old, chase = (33, 32), (42, 36)
    weak = pc.propose(player.base, v, old, robust=False)
    strong = pc.propose(player.base, v, old)
    assert weak.chase == strong.chase == chase
    assert weak.new == (31, 32) and strong.new == (33, 38)
    assert pc.exposed(player.base, v, weak.new, chase, strict=True, robust=True)
    assert not pc.exposed(player.base, v, strong.new, chase, strict=True, robust=True)
    boards = list(route_variants.draws(v, 12, 18401))
    f, h = case["first"], case["history"]
    for move, lost in [(old, 12), (weak.new, 4), (strong.new, 0)]:
        outcomes = list(prevent_pressure.exercise(boards, f, h, player, move, chase))
        assert outcomes.count("exposed") == lost
        assert outcomes.count("held") == 12 - lost


def test_missing_predictor_must_not_silently_disable_filtering():
    with pytest.raises(ValueError):
        pc.Player(None, None)
    with pytest.raises(ValueError):
        pc.Player(None, None, mode="unexpected")


@FROZEN
def test_multiple_possible_losses_need_not_occur_together():
    # 182-8. The two contacts in the real control were a trade and a win.
    # The decision must be identical even if the attacker is stronger.
    torch.set_num_threads(1)
    case = json.loads(Path(__file__).with_name("prevent_multiple.json").read_text())
    v = example(case)
    bot = challenge184.load()[1].player
    assert bot.mode == "double"
    player = bot
    old, new = tuple(case["old"]), tuple(case["new"])
    g = pc.Guard(v, pc.Evidence(v.history))
    assert pc.possible_losses(g, old) == {(13, 14), (5, 40)}
    assert pc.possible_losses(g, new) == set()
    assert pc.attack_cost.contacts(g, old) <= pc.attack_cost.contacts(g, new)
    assert not pc.pursuit_trap.traps(g, new)
    f, h = case["first"], case["history"]
    for i, board in enumerate(route_variants.draws(v, 3, 18401)):
        for own, side, first, events in unchanged(v, board, f, h):
            if i == side:
                m, _ = player.step(own, side, first, events)
                assert rotate(m, side) == new
