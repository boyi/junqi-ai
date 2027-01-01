"""Opening re-ranking must be reproducible without either referee's ranks."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from test_attack_cost import army, fake

from junqi.envs.game import reconstruct, rotate
from junqi.search import advance140
from junqi.search import opening_rank as rank
from junqi.search import opening_vote as vote
from junqi.search.evidence import Evidence
from junqi.search.reflection import action, flip, reflected
from junqi.search.sampling import supported
from scripts import reflection_chase as chase
from scripts import reflection_probe as probe
from scripts import reflection_rank as fit
from scripts import reflection_report as report
from scripts import reflection_shadow as shadow
from scripts.branch_audit import unchanged

A, B = chase.LEADER, chase.REVISION
C = (35, 36)
LEFT = vote.Stages(A, C, A, A)
RIGHT = vote.Stages(A, A, B, B)
OFFER = vote.Offer(A, B, LEFT, RIGHT)
NONE = advance140.State()


def position():
    return reconstruct([0] * 30 + list(chase.OWN), 0, 1, [chase.EVENT])


def test_incoming_officer_can_be_four_ranks_even_after_winning():
    v = position()
    assert v.board[32] == -13
    assert supported(Evidence(v.history))[32] == {6, 7, 8, 9}
    assert v.board[43] == 9 and v.board[39] == 5
    assert {A, B, C} <= set(v.actions)
    assert vote.mirror(vote.mirror(v)) == v
    assert vote.mirror(v).history[0] == v.history[0]
    assert LEFT.aligned().aligned() == LEFT
    with pytest.raises(ValueError, match="unmasked"):
        vote.mirror(
            replace(v, board=tuple(-9 if i == 32 else x for i, x in enumerate(v.board)))
        )


@pytest.mark.parametrize("key", ["21", "63", "95", "113", "240", "171-233"])
def test_reflection_round_trip_on_longer_public_histories(key):
    from scripts.press_probe import position as earlier

    own, v, h, *_ = earlier(key)
    other = reconstruct(list(flip(own)), 0, h[0][0], reflected(h))
    assert vote.mirror(v) == other
    assert vote.mirror(other) == v


def test_only_a_disputed_revision_of_a_common_leader_can_change():
    assert vote.common(LEFT, RIGHT) == vote.common(RIGHT, LEFT) == (A, B)
    assert vote.common(LEFT, LEFT) is None
    assert vote.common(RIGHT, replace(LEFT, contact=C)) is None
    assert vote.common(RIGHT, replace(LEFT, before=B)) is None
    assert probe.divergence(LEFT, RIGHT) == "advantage"
    assert probe.divergence(LEFT, replace(LEFT, contact=B)) == "contact"
    assert probe.divergence(LEFT, replace(LEFT, horizon=B)) == "horizon"
    assert probe.divergence(LEFT, LEFT) == "agree"


def test_stage_trace_never_undoes_a_later_override(monkeypatch):
    v = position()

    def dist(m):
        return [float(x == m) for x in v.actions]

    def root(actor, z, p, allow, *, on_comparison):
        assert z is v and allow
        on_comparison(None, None, "guard", dist(A), dist(C), dist(A))
        return dist(B)

    f = SimpleNamespace(search=SimpleNamespace(_root=root))
    monkeypatch.setattr(vote.contact, "reconsider", lambda *args: args[-1])
    assert vote.trace(f, v, dist(A)) is None
    assert vote.trace(f, v, dist(A), require_final=False) == (LEFT, "guard")
    monkeypatch.setattr(vote.contact, "reconsider", lambda *args: dist(B))
    assert vote.trace(f, v, dist(A)) == (replace(LEFT, contact=B), "guard")


@pytest.mark.parametrize("bad", ["probe", "loss", "hang", "reverse"])
def test_blocking_either_orientation_disables_the_change(monkeypatch, bad):
    g = SimpleNamespace(probes=set(), losses=set(), hangs=set())
    if bad == "loss":
        g.losses.add(A)
    if bad == "hang":
        g.hangs.add(B)
    if bad == "probe":
        g.probes.add(C)
    monkeypatch.setattr(
        vote.horizon, "permit", lambda v, g, m: bad != "reverse" or m[0] == A
    )
    assert not vote.safe(position(), g, (A, B))


def test_live_orientation_and_reversed_orientation_offer_the_same_choices(monkeypatch):
    v = position()
    u = vote.mirror(v)

    def act(own, seat, f, h):
        assert (seat, f) == (0, 1)
        assert all(x >= 0 for x in own)
        z = reconstruct(own, seat, f, h)
        return (A if z == v else action(B)), NONE

    base = SimpleNamespace(actor=None, step=act)
    monkeypatch.setattr(vote, "safe", lambda *args: True)
    monkeypatch.setattr(
        vote, "trace", lambda a, z, p: (LEFT if z == v else RIGHT.aligned(), None)
    )
    monkeypatch.setattr(vote, "neural_prior", lambda *args: None)
    assert vote.inspect(base, v, A, NONE) == (OFFER, "offer")
    rev, _ = vote.inspect(base, u, action(B), NONE)
    assert rev == vote.Offer(action(A), action(B), RIGHT.aligned(), LEFT.aligned())
    monkeypatch.setattr(vote, "safe", lambda z, *args: z == v)
    assert vote.inspect(base, v, A, NONE) == (None, "unsafe")
    assert vote.inspect(base, v, C, NONE) == (None, "other")


@pytest.mark.parametrize(
    "mode,gain,selected",
    [
        ("leader", 1, A),
        ("revision", -1, B),
        ("paired", 0, A),
        ("paired", 1, B),
        ("paired", -1, A),
    ],
)
def test_first_choice_and_plan_match_in_both_seats_and_hidden_substitutions(
    monkeypatch, mode, gain, selected
):
    v = position()

    def decide(base, z, m, post):
        assert z == v and m == A and post == NONE
        return OFFER, "offer"

    monkeypatch.setattr(vote, "inspect", decide)
    monkeypatch.setattr(vote, "forecast", lambda b, z, p, **k: ((gain, 0), (0, 0)))
    player = vote.Player(fake(A), mode)
    for i in range(6):
        for args in unchanged(v, army(v, i), 1, [chase.EVENT]):
            assert player.step(*args) == (rotate(selected, args[1]), NONE)


def test_later_turns_and_defence_plans_are_left_alone(monkeypatch):
    pending = advance140.State(warned=True)
    monkeypatch.setattr(
        vote, "inspect", lambda *x: pytest.fail("must leave plan alone")
    )
    base = fake(B)
    bot = vote.Player(base)
    assert bot.step([], 0, 1, [chase.EVENT], pending) == (B, NONE)
    assert bot.step([], 0, 0, [0, 1]) == (B, NONE)
    base.step = lambda *args: (A, pending)
    assert bot.step([], 0, 1, [chase.EVENT]) == (A, pending)
    with pytest.raises(ValueError):
        vote.Player(base, "unknown")
    with pytest.raises(ValueError):
        vote.Player(base, "leader", table={})


def test_pooled_draws_match_on_both_sides_and_keep_the_same_weights(monkeypatch):
    seen = []
    v = position()
    u = vote.mirror(v)
    canonical = min((u, v), key=lambda z: z.board)

    def sample(actor, nets, z, *, count, seed):
        assert count == 8 and seed == vote.SEED
        return [army(z, k) for k in range(count)]

    def margin(actor, z, pair, boards, weights):
        assert len(boards) == 16
        for b in boards:
            assert vote.matched.Simulation(b, z.history).decision() == z
        seen.append((z, pair, boards, weights))
        return (0.5, -0.25)

    monkeypatch.setattr(vote.paired_reserve, "sample", sample)
    monkeypatch.setattr(vote, "margin", margin)
    monkeypatch.setattr(
        rank, "predict", lambda *args: ({}, {6: 0.05, 7: 0.25, 8: 0.1, 9: 0.6})
    )
    base = SimpleNamespace(
        actor=SimpleNamespace(search=None), base=SimpleNamespace(nets={})
    )
    for z, pair in ((v, (A, B)), (u, (action(A), action(B)))):
        assert vote.prefer(vote.forecast(base, z, pair, table={}))
    assert seen[:2] == seen[2:]
    assert seen[0][0] == canonical
    assert seen[1][2] == [list(flip(b)) for b in seen[0][2]]
    assert seen[0][3] == seen[1][3] and sum(seen[0][3]) == pytest.approx(1)


def test_paired_return_weights_apply_to_differences_not_to_individual_moves(
    monkeypatch,
):
    monkeypatch.setattr(vote.matched, "starts", lambda *args: range(4))
    monkeypatch.setattr(vote.paired, "advance", lambda *args: None)
    monkeypatch.setattr(vote.horizon, "estimate", lambda *args: [1, 0, 0, 1])
    actor = SimpleNamespace(search=SimpleNamespace(replies=None, outcome=None))
    assert vote.margin(actor, None, (A, B), [1, 2]) == (0, 0)
    assert vote.margin(actor, None, (A, B), [1, 2], [0.75, 0.25]) == (-0.5, -0.5)


def test_inference_table_is_formed_only_from_past_distinct_opponents():
    b = army(position(), 2)
    g = {"board": b, "events": [chase.EVENT]}
    a = chase.armies([g, g])
    assert len(a) == 1
    assert rank.fit(a)[27, 32] == {-b[27]: 1}
    assert rank.signature((25, 30)) == rank.signature((29, 34))
    with pytest.raises(ValueError):
        chase.armies([g, dict(g, events=[[1, 25, 30, 0, -1, -1]])])
    with pytest.raises(ValueError):
        rank.fit({tuple(b): (27, 32)})


def test_conditional_rank_forbids_incompatible_identities_and_never_reads_true_army(
    monkeypatch,
):
    v = position()
    table = {(27, 32): {9: 214, 7: 46, 8: 6, 5: 1}}

    def prediction(search, z, ev, known):
        assert z == v
        return {32: {r: 0.25 for r in known[32]}}

    monkeypatch.setattr(rank.riposte, "belief", prediction)
    prior, post = rank.predict(None, v, table)
    assert set(post) == {6, 7, 8, 9} and sum(post.values()) == pytest.approx(1)
    assert post[9] == pytest.approx(216 / 274)
    assert rank.predict(None, v, {}) == (prior, prior)
    empty = reconstruct([0] * 30 + list(chase.OWN), 0, 0, [])
    assert rank.predict(None, empty, table) is None
    assert rank.observed(replace(v, history=((1, 27, 32, 3, 5, -1, -1),))) is None
    for seed in range(6):
        b = army(v, seed)
        label = fit.label(v, None, table, b)
        assert label["adjusted"][2] == post[9]
        assert label["commander"] == (-b[27] == 9)


def test_missing_commander_samples_never_create_an_oracle():
    boards = [[-6], [-6], [-7]]
    p = rank.weights(boards, 0, {6: 0.4, 7: 0.3, 9: 0.3})
    assert p == pytest.approx([0.3, 0.3, 0.4])
    assert rank.weights(boards, 0, {6: 0, 7: 0, 9: 1}) == pytest.approx([1 / 3] * 3)
    with pytest.raises(ValueError):
        rank.weights(boards, 0, {7: 1})
    with pytest.raises(ValueError):
        rank.weights(boards, 0, {6: 1, 7: 1})


def test_bomb_price_is_after_action_only_and_counts_either_attacker():
    for away in (False, True):
        assert report.losses(10, 6, 3, away)["bomb"] == 1
        assert not report.losses(10, 7, 3, away)["bomb"]
        assert report.losses(9, 10, 3, away)["bombed"] == 1
        assert report.losses(7, 8, 1 if away else 2, away)["net"] == -1
        assert report.losses(8, 7, 2 if away else 1, away)["net"] == 1
    assert not report.losses(10, 0, 0, False)


def test_follow_ignores_another_piece_arriving_after_the_original_is_gone():
    h = [
        chase.EVENT,
        [0, 43, 38, 0, -1, -1],
        [1, 32, 31, 1, -1, -1],
        [0, 40, 36, 0, -1, -1],
        [1, 31, 36, 3, 1, -1],
        [0, 39, 38, 0, -1, -1],
        [1, 30, 36, 1, -1, -1],
    ]
    assert chase.follow(h) == (1, True)
    assert chase.follow([chase.EVENT, [0, 31, 32, 1, -1, -1]]) == (0, True)
    assert chase.follow(h[:3]) == (1, False)
    with pytest.raises(ValueError):
        chase.follow(h[1:])


def test_audit_rejects_wrong_direction_gains_and_mode():
    r = {
        "old": list(A),
        "offer": asdict(OFFER),
        "gains": [[0.1, 0], [0, 0]],
        "played": "paired",
    }
    moves, step = report.decode(r)
    assert (
        moves == {"base": A, "leader": A, "revision": B, "paired": B}
        and step == "advantage"
    )
    for vals in (
        {"old": C},
        {"played": "leader"},
        {"gains": [[1, 0], [float("nan"), 0]]},
        {"gains": [[1, 0]]},
    ):
        with pytest.raises(ValueError):
            report.decode({**r, **vals})
    with pytest.raises(ValueError, match="opening"):
        report.audit(
            {
                "group": "172",
                "game": 1,
                "side": 0,
                "first": 1,
                "score": 0,
                "events": [chase.EVENT],
            },
            {"key": ["172", 2, 0, 1]},
            set(),
        )


def test_aggregate_human_report_only_checks_the_already_visible_first_turn(monkeypatch):
    monkeypatch.setattr(vote, "inspect", lambda *args: (OFFER, "offer"))
    monkeypatch.setattr(vote, "forecast", lambda *args: ((0.25, 0), (0, 0)))
    monkeypatch.setattr(shadow.trial, "verify", lambda *args: None)
    own = [0] * 30 + list(chase.OWN)
    x = shadow.opening(fake(A), own, 1, [chase.EVENT], B)
    assert x["base_match"] == 0 and x["paired_match"] == 1
    assert all(isinstance(v, int) for v in x.values())
    with pytest.raises(ValueError):
        shadow.opening(fake(A), own, 1, [chase.EVENT, chase.EVENT], B)


def bomb_case():
    own = [0] * 30 + [
        2,
        1,
        9,
        1,
        8,
        10,
        0,
        7,
        0,
        10,
        5,
        1,
        0,
        4,
        3,
        7,
        0,
        3,
        0,
        3,
        6,
        11,
        2,
        4,
        5,
        11,
        12,
        11,
        2,
        6,
    ]
    h = [
        [0, 32, 27, 1, -1, -1],
        [1, 22, 27, 3, 56, -1],
        [0, 37, 36, 0, -1, -1],
        [1, 25, 30, 1, -1, -1],
        [0, 36, 30, 1, -1, -1],
        [1, 20, 30, 3, -1, -1],
        [0, 34, 29, 1, -1, -1],
        [1, 24, 29, 3, -1, -1],
        [0, 35, 15, 3, -1, -1],
        [1, 10, 40, 1, -1, -1],
        [0, 45, 46, 0, -1, -1],
        [1, 40, 41, 1, -1, -1],
    ]
    return own, h


@pytest.mark.parametrize(
    "first,second,protect", [(0.75, 0.75, True), (0.74, 0.95, False), (0.9, 0.7, False)]
)
def test_19_saves_a_bomb_using_only_the_two_preceding_views(
    monkeypatch, first, second, protect
):
    from junqi.search import bomb_budget as bomb
    from scripts import reflection_reserve

    own, h = bomb_case()
    v = reconstruct(own, 0, 0, h)
    m, new = (39, 19), (31, 10)
    assert bomb.previous(v) == 8 and v.board.count(10) == 1
    assert reflection_reserve.second(own, 0, h + [[0, *m, 3, -1, -1]]) == 12
    calls = []

    def estimate(search, z, move):
        k = len(z.history)
        assert z == reconstruct(own, 0, 0, h[:k])
        assert (k, move) in ((8, (35, 15)), (12, m))
        calls.append(k)
        return [], first if k == 8 else second

    monkeypatch.setattr(bomb, "before", estimate)
    monkeypatch.setattr(bomb.regroup, "develop", lambda *args: new)
    player = bomb.Player(fake(m))
    for seed in range(4):
        for args in unchanged(v, army(v, seed), 0, h):
            assert player.step(*args, NONE) == (
                rotate(new if protect else m, args[1]),
                NONE,
            )
    assert calls == ([8, 12] if first >= 0.75 else [8]) * 8
    monkeypatch.setattr(bomb.tempo_cover, "hazards", lambda *args: {20})
    assert player.step(own, 0, 0, h, NONE) == (m, NONE)
    monkeypatch.setattr(bomb, "before", lambda *args: pytest.fail("active defence"))
    assert player.step(own, 0, 0, h, advance140.State(warned=True)) == (m, NONE)


def test_postgame_bomb_audit_distinguishes_low_probability_and_certainty():
    from scripts import reflection_bombs

    y = {"actual": 3, "support": [3, 4, 8], "p": 0.9, "ply": 3}
    z = {"actual": 5, "support": [5], "p": 1.0, "ply": 7}
    d = reflection_bombs.details([(0.5, [y, z])])
    assert d["low"] == d["predicted_low"] == 2 and d["certain"] == 1
    assert d["both"] == 1 and d["both_score"] == 0.5


def test_direction_uses_the_other_proposal_even_when_the_baseline_agrees():
    scores = {"base": 1, "paired": 1, "revision": 1, "leader": 0.5}
    row = {"gains": ((0.1, 0.1), (-0.1, 0)), "scores": scores}
    assert report.direction(row) == (False, "better")
    row["gains"] = ((0, 0), (0, 0))
    scores["paired"] = 0.5
    assert report.direction(row) == (True, "worse")
    scores["revision"] = 0.5
    assert report.direction(row) == (True, "tie")


def test_second_bomb_must_still_take_a_possible_flag(monkeypatch):
    from junqi._engine import Game

    from junqi.search import bomb_budget as bomb

    own, _ = bomb_case()
    board = list(flip([-x for x in own[:29:-1]])) + own[30:]
    for i, j in [(30, 32), (5, 20), (6, 7)]:
        board[i], board[j] = board[j], board[i]
    game = Game(board, 0)
    us = [(30, 25), (25, 15), (15, 5), (34, 29), (39, 24), (35, 5), (5, 6)]
    them = [(20, 21), (10, 11), (11, 17), (6, 11), (17, 13), (13, 17), (17, 13)]
    h = [game.step(m) for pair in zip(us, them, strict=True) for m in pair]
    m = (6, 1)
    v = reconstruct([0] * 30 + board[30:], 0, 0, h)
    assert v.board[1] == -13 and game.step(m)[3] == 4
    monkeypatch.setattr(
        bomb.riposte, "belief", lambda *_: {24: {1: 1.0}, 1: {1: 0.99, 12: 0.01}}
    )
    monkeypatch.setattr(bomb.regroup, "develop", lambda *_: pytest.fail("flag attack"))
    for _ in range(2):
        for args in unchanged(v, board, 0, h):
            assert bomb.Player(fake(m)).step(*args) == (rotate(m, args[1]), NONE)
        board[1], board[3] = board[3], board[1]
