"""Replay all four seats and measure casualties and tactics independently of scoring."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import Memory, private_setup
from junqi.search import bomb_plan
from junqi.search.bomb_choice import Pair
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.bomb_trial import available
from scripts.contact_trial import index, reference
from scripts.sequence_audit import replay


def exchanges(board, first, events):
    game = Game(board, first)
    count = Counter()
    for t, e in enumerate(events):
        p, i, j, k, *_ = e
        if not p and k:
            b = game.get_global_state()[0]
            if b[i] == 10 and k == 3:
                r = -b[j]
                count["bombs"] += 1
                count["small"] += int(1 <= r <= 4)
                count["major"] += int(7 <= r <= 9)
                count["opening_bomb"] += int(t < 20)
                count["opening_small"] += int(t < 20 and 1 <= r <= 4)
            if k == 2 and b[i] in (7, 8, 9):
                count["failed_senior"] += 1
        if game.step((i, j)) != e:
            raise ValueError("bad outcome")
    return count


def branches(row, prev, main, out, mode):
    a, b = index(row, prev), index(row, main)
    c = index(row, {"key": out["key"], "games": out["variants"][mode]})
    for f, r in enumerate(row["pair"]):
        for p in (0, 1):
            k = f, p
            events, score, plans = reference(r, p, a.get(k), b.get(k))
            board = [-x for x in r["initial"][::-1]] if p else r["initial"]
            ref = {"score": score, "events": events}
            if k not in c:
                yield k, board, ref, None, None
                continue
            g = c[k]
            (z,) = g["trace"]
            t = z["t"]
            if not (
                0 <= t < len(events)
                and available(plans, t)
                and g["base"] == score
                and events[t][:3] == [0, *z["old"]]
            ):
                raise ValueError("wrong departure")
            line = g["line"]
            if (
                not line["events"]
                or line["events"][0][:3] != [0, *z["move"]]
                or z["move"] == z["old"]
            ):
                raise ValueError("bad replacement")
            alt = {"score": line["score"], "events": events[:t] + line["events"]}
            yield k, board, ref, alt, z


def examine(board, first, ref, alt, z):
    t = z["t"]
    mem = Memory(private_setup(board, 0), 0, first)
    for ev in ref["events"][:t]:
        mem.push(ev)
    v = mem.decision()
    old, m = tuple(z["old"]), tuple(z["move"])
    if old not in v.actions or m not in v.actions or not Defence(v).check([m], 3, True):
        raise ValueError("uncertified replacement")
    spend = z["mode"] == "spend"
    if not spend and z["mode"] != "keep":
        raise ValueError("invalid direction")
    pair = Pair(m, old) if spend else Pair(old, m)
    i, j = pair.bomb
    shot, wait = (alt, ref) if spend else (ref, alt)
    if (
        v.board[i] != 10
        or v.board[j] != -13
        or not v.moved[j]
        or shot["events"][t][3] != 3
        or (v.board[pair.keep[0]] == 10 and v.board[pair.keep[1]])
        or (not spend and bomb_plan.exposed(v, pair))
    ):
        raise ValueError("invalid trade")
    r = -board[Evidence(v.history).at[j]]
    reply = wait["events"][t + 1 : t + 2]
    continued = bool(reply and reply[0][1] == j and reply[0][3] == 1)
    bomb = pair.keep[1] if pair.keep[0] == i else i
    hit = bool(reply and reply[0][2] == bomb and reply[0][3] == 3)
    return Counter(
        {
            z["mode"]: 1,
            "small_target": int(r <= 4),
            "major_target": int(7 <= r <= 9),
            "prevents_capture" if spend else "allows_capture": int(continued),
            "bomb_taken_anyway": int(hit),
            "improved": int(alt["score"] > ref["score"]),
            "worsened": int(alt["score"] < ref["score"]),
        }
    )


def audit(sources, parent, main, output, mode, deep):
    old, new, edits = Counter(), Counter(), Counter()
    for (_, row), prev, base, out in zip(
        grouped(sources), records(parent), records(main), records(output), strict=True
    ):
        for (f, p), board, ref, alt, z in branches(row, prev, base, out, mode):

            def count(line, board=board, first=f ^ p):
                return replay(
                    board, first, line["events"], line["score"], [], deep
                ) + exchanges(board, first, line["events"])

            control = count(ref)
            old.update(control)
            if alt is None:
                new.update(control)
            else:
                new.update(count(alt))
                edits.update(examine(board, f ^ p, ref, alt, z))
    if not old["games"]:
        raise ValueError("no games")
    print("096", old)
    print(mode, new)
    print("edits", edits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=bomb_plan.MODES, default="conditioned")
    p.add_argument("--deep", action="store_true")
    audit(**vars(p.parse_args()))
