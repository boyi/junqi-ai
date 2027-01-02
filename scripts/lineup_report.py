"""Paired terminal scores, early exchanges and post-game diagnostics only."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from scripts import forward_camp as camp
from scripts import lineup_balance as balance
from scripts import lineup_fit as fit
from scripts import lineup_match as match
from scripts import lineup_switch as switch
from scripts import reexposure_games as games
from scripts import reexposure_match as audit
from scripts.lineup_audit import METHODS
from scripts.replan_eval import summary


def join(controls, picks, changed):
    """Pair by the scheduled index, reusing a game only on identical selections."""
    if len(controls) != 4 * match.COUNT or len(picks) != 2 * match.COUNT:
        raise ValueError("incomplete control or selection")
    changes = {g["game"]: g for g in changed}
    if len(changes) != len(changed) or any(
        (n + 1 if n % 2 else n - 1) not in changes for n in changes
    ):
        raise ValueError("duplicate or unmatched change")
    source = iter(controls)
    for i, (a, b, c, d) in enumerate(zip(source, source, source, source, strict=True)):
        for f, (web, p4) in enumerate(((a, c), (b, d))):
            n = 2 * i + 1 + f
            picked = picks[n - 1]
            fourth = changes.pop(n, picked)
            group = dict(zip(METHODS, (web, p4, picked, fourth), strict=True))
            if [g["game"] for g in group.values()] != [
                4 * i + 1 + f,
                4 * i + 3 + f,
                n,
                n,
            ]:
                raise ValueError("misaligned group")
            for g in group.values():
                if (
                    g["group"] != match.GROUP
                    or g["first"] != f
                    or g["board"][:30] != web["board"][:30]
                ):
                    raise ValueError("opponent or initiative changed")
            for u, v in combinations(group.values(), 2):
                if u["board"] == v["board"] and (
                    u["events"] != v["events"] or u["score"] != v["score"]
                ):
                    raise ValueError("identical lineup changed play")
            yield i, f, group
    if changes:
        raise ValueError("incomplete or unmatched selection")


def source(model, adjusted, control, choice, extra):
    # Readers validate the original schedules and all recorded scores before joining.
    records = list(games.stream(control))
    chosen = list(match.read(choice, match.jobs(model)))
    changed = list(match.read(extra, switch.jobs(model, adjusted)))
    return list(join(records, chosen, changed))


@torch.no_grad()
def verify_first(player, g):
    f = g["first"]
    own = private_setup(g["board"], 0)
    h = g["events"][:f]
    v = reconstruct(own, 0, f, h)
    expected = player.step(own, 0, f, h)
    if expected[0] != tuple(g["events"][f][1:3]):
        raise ValueError("opening move changed")
    inputs = list(audit.test_views(v, f, h))
    if len(inputs) != 2:
        raise ValueError("missing seat")
    audit.verify_choice(player, inputs, None, expected)


def inspect(search, g, show=False):
    b, f, h = g["board"], g["first"], g["events"]
    risk = list(camp.triggers(search, private_setup(b, 0), f, h))
    half = b[30:]
    counts = Counter(
        rail=bool(risk),
        front=half[:5].count(1),
        support=half[5:10].count(10),
        locked=7 <= half[54 - half.index(12)] <= 9,
        center_bomb=half[7] == 10,
    )
    if risk:
        k = risk[0]
        counts["rail_lost"] = "lost" in camp.trace(b, f, h, k, h[k][1])
    env = Game(b, f)
    if show:
        print("formation", b[30:])
    for k, e in enumerate(h):
        s, i, j, c, *_ = e
        if k < 40 or show:
            board = env.get_global_state()[0]
            own, opp = (board[j], -board[i]) if s else (board[i], -board[j])
            if show and (
                k < 16
                or k >= len(h) - 4
                or k in risk
                or (k < 40 and own == 10 and c == 3)
            ):
                print(k + 1, e, board[i], board[j])
            if k < 40:
                if c == 3 or c == (1 if s else 2):
                    counts["engineer"] += own == 1
                    counts["senior"] += 7 <= own <= 9
                if own == 10 and c == 3:
                    counts["active"] += not s
                    counts["low"] += opp <= 6
                    counts["active_low"] += not s and opp <= 6
                    counts["early_active_low"] += k < 16 and not s and opp <= 6
        if env.step((i, j)) != e:
            raise ValueError("replay mismatch")
    if not env.is_terminal() or (env.get_rewards()[0] + 1) / 2 != g["score"]:
        raise ValueError("incorrect result")
    counts["any_active_low"] = int(counts["active_low"] > 0)
    winner, why = env.result()
    if why == "blocked" and winner == env.current_player():
        raise ValueError("blockade assigned to immobile player")
    counts[why + str(winner)] += 1
    if show:
        print("result", len(h), env.result())
    return counts


def forecast(rows, score):
    """Coarse model-implied differences against the same rival, in percentage points."""
    if not rows:
        raise ValueError("empty schedule")
    values = {k: sum(score(g[k]["board"][30:]) for _, _, g in rows) for k in METHODS}
    return {
        k: round(100 * (v - values["web"]) / (len(rows) * fit.SCALE), 4)
        for k, v in values.items()
    }


def report(rows, player, verify, examples):
    if [(i, f) for i, f, _ in rows] != [
        (i, f) for i in range(match.COUNT) for f in (0, 1)
    ]:
        raise ValueError("missing opponent or initiative")
    scores = {}
    for name in METHODS:
        stats = Counter()
        scores[name] = y = [group[name]["score"] for _, _, group in rows]
        for i, f, group in rows:
            g = group[name]
            show = (i + 1, f) in examples
            if show:
                print("example", i + 1, f, name)
            if verify:
                verify_first(player, g)
            stats.update(inspect(player.actor.search, g, show))
        print(
            name,
            Counter(y),
            "score",
            sum(y),
            "first/second",
            sum(y[::2]),
            sum(y[1::2]),
            dict(stats),
            flush=True,
        )
    for u, v in combinations(METHODS, 2):
        x, y = scores[u], scores[v]
        print(v, "minus", u, summary(y, x, 2))
        print(
            "by rival",
            [
                sum(
                    b - a
                    for (i, _, _), a, b in zip(rows, x, y, strict=True)
                    if i % 4 == r
                )
                for r in range(4)
            ],
        )
    print(
        "changed by balance",
        sum(g["pick"]["board"] != g["balanced"]["board"] for _, _, g in rows) // 2,
    )
    if verify:
        print("verified", len(METHODS) * len(rows), "opening decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "price", "control", "choice", "extra"):
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--example", nargs=2, action="append", type=int, default=[])
    a = p.parse_args()
    model = fit.load(a.model)
    adjusted = balance.load(model, a.price)
    games.ev.web.setup()
    rows = source(model, adjusted, a.control, a.choice, a.extra)
    print("predicted vs web (pp)", forecast(rows, model))
    report(rows, games.ev.web.player, a.verify, set(map(tuple, a.example)))
