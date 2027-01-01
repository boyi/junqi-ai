"""Audit both referee continuations and reconstruct the proposal without hidden ranks."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import supported
from scripts import branch_search as search
from scripts import officer_verify as verify
from scripts import partition_check as ck

pairs, ev, play = search.pairs, search.ev, search.play
policy = pairs.policy


def recaptures(v, pair):
    """Independently enumerate legal winning and tying responses after arrival."""
    i, j = pair.attack
    rank = v.board[i]
    s = ck.position(v)
    q = next(r for (_, _, out), r in ck.advance(s, pair.attack) if out == 1)
    q.known = supported(Evidence((*v.history, (0, i, j, 1, rank, -1, -1))))
    responses = {
        a: {r for r in rs if combat(r, rank) in (1, 3)}
        for (a, target), rs in ck.replies(q)
        if target == j
    }
    possible = {k for k, rs in responses.items() if rs}
    certain = {k for k, rs in responses.items() if rs and rs == q.known[k]}
    if policy.counters(v, pair.attack) != (possible, certain):
        raise ValueError("incorrect conditional responses")
    return possible


def label(board, first, h, attack, wait, pair, possible):
    if tuple(attack[0][1:3]) != pair.attack or tuple(wait[0][1:3]) != pair.wait:
        raise ValueError("branch does not begin with its advertised move")
    scores = [ev.arena.result(board, first, h + tail) for tail in (attack, wait)]
    if attack[0][3] == 1:
        lost = (
            len(attack) > 1
            and attack[1][2] == pair.attack[1]
            and attack[1][3] in (1, 3)
        )
        if lost and attack[1][1] not in possible:
            raise ValueError("missed recapture")
        category = 2 if lost else 3
    else:
        category = int(board[pair.attack[1]] != -11)
    return [category, *scores]


def unchanged(v, b, first, h):
    for seat in (0, 1):
        army = [-x for x in b[::-1]] if seat else b
        game = Game(army, first ^ seat)
        own = private_setup(army, seat)
        raw = []
        for e in h:
            event = game.step(rotate(e[1:3], seat))
            if list(reverse(event) if seat else event) != e:
                raise ValueError("different public event")
            raw.append(event)
        if game.is_terminal() or reconstruct(own, seat, first ^ seat, raw) != v:
            raise ValueError("private input changed")
        yield own, seat, first ^ seat, raw


@torch.no_grad()
def fast(item):
    (i, r), row = item
    b, first, h = r["initial"], r["first"], r["events"]
    own = private_setup(b, 0)
    if row["game"] != i or ev.arena.result(b, first, h) != row["base"]:
        raise ValueError("incorrect control")
    hit = next(pairs.scan(ev.web.player.actor, own, first, h), None)
    if not hit:
        if "at" in row:
            raise ValueError("spurious proposal")
        return Counter(games=1)
    t, v, pair = hit
    attack, wait = (h[t:], row["suffix"]) if row["direct"] else (row["suffix"], h[t:])
    possible = recaptures(v, pair)
    if (
        t != row["at"]
        or row["pair"] != json.loads(json.dumps(asdict(pair)))
        or policy.features(ev.web.player, v, pair) != row["x"]
        or label(b, first, h[:t], attack, wait, pair, possible) != row["y"]
    ):
        raise ValueError("mislabelled sample or changed input")
    stats = Counter(games=1, hits=1, lines=2, recapturers=len(possible))
    other = pairs.flip(b, v, pair.attack)
    if (other is None) != ("extra" not in row):
        raise ValueError("incomplete swap data")
    if other is not None:
        if (
            sorted(b) != sorted(other)
            or sum(x != y for x, y in zip(b, other, strict=True)) != 2
        ):
            raise ValueError("invalid compensation")
        if label(other, first, h[:t], *row["lines"], pair, possible) != row["extra"]:
            raise ValueError("wrong hidden label")
        stats.update(
            swaps=1, lines=2, rotations=len(list(unchanged(v, other, first, h[:t])))
        )
    return stats


@torch.no_grad()
def strong(item):
    (_, _, r, arc), row, replay = item
    h, y = ev.baseline(r, arc)
    b, first = r["board"], r["first"]
    hit = next(pairs.scan(ev.web.player.actor, private_setup(b, 0), first, h), None)
    if y != row["base"] or (hit is None) != ("at" not in row):
        raise ValueError("wrong control or missing offer")
    if not hit:
        return Counter(games=1)
    t, v, pair = hit
    old = tuple(h[t][1:3])
    q = play.assess(ev.web.player, search.models, v, old, pair)
    if (
        t != row["at"]
        or (old == pair.attack) != row["direct"]
        or json.loads(json.dumps(asdict(q))) != row["decision"]
    ):
        raise ValueError("different assessment")
    stats = Counter(games=1, hits=1, recapturers=len(recaptures(v, pair)))
    if not q.depth:
        expected = "margin" if max(q.gains.values()) <= play.MARGIN else "safety"
        if row.get("veto") != expected or "rules" in row:
            raise ValueError("wrong safety choice")
        return stats
    if row.get("veto") == "pending":
        if "rules" in row or search.execute(
            r, next(name for name in search.RULES if q.use(name))
        ) != (h, y):
            raise ValueError("unexplained veto")
        return stats + Counter(pending=1)
    o = pair.other(old)
    alt = h[:t] + row["suffix"]
    if (
        h[t:] != row["control"]
        or tuple(alt[t][1:3]) != o
        or ev.arena.result(b, first, alt) != row["score"]
        or [name for name in search.RULES if q.use(name)] != row["rules"]
    ):
        raise ValueError("changed continuation")
    s = ck.position(v)
    if not verify.covers(s, o, q.depth) or (
        q.depth < 3 and verify.covers(s, old, q.depth + 1)
    ):
        raise ValueError("unverified defence")
    j = pair.attack[1]
    weak = min(a for a in s.known[j] if combat(v.board[pair.attack[0]], a) == 1)
    for rank in (weak, 11):
        army = verify.audit.rail.sample(v, j, rank)
        for args in unchanged(v, army, first, h[:t]):
            for name in search.RULES:
                a, state = play.Player(ev.web.player, search.models, name).step(*args)
                if (
                    rotate(a, args[1]) != (o if q.use(name) else old)
                    or not state.considered
                ):
                    raise ValueError("hidden assignment affected decision")
            stats["rotations"] += 1
    if replay:
        for name in search.RULES:
            expected = (alt, row["score"]) if name in row["rules"] else (h, y)
            if search.execute(r, name) != expected:
                raise ValueError("different trajectory when played")
            stats["replayed"] += 1
    return stats + Counter(offers=1)


def run(folder, source, split, archive, runs, replay, workers):
    counts = Counter()
    with ProcessPoolExecutor(
        workers, initializer=search.setup, initargs=(folder,)
    ) as pool:
        if split:
            seed, n = pairs.POOLS[split]
            with (folder / f"{split}.jsonl").open() as f:
                jobs = zip(
                    pairs.paired.intent_plain.jobs(source, n, seed),
                    map(json.loads, f),
                    strict=True,
                )
                for c in pool.map(fast, jobs, chunksize=32):
                    counts.update(c)
            if counts["games"] != 2 * n:
                raise ValueError("incomplete split")
        else:
            with source.open() as f:

                def items():
                    for job, row in zip(
                        ev.data.jobs(archive, runs), map(json.loads, f), strict=True
                    ):
                        if job[:2] != (row["group"], row["game"]):
                            raise ValueError("wrong game")
                        yield job, row, replay

                for c in pool.map(strong, items()):
                    counts.update(c)
    print(dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    search.inputs(p)
    p.add_argument("--split", choices=tuple(pairs.POOLS))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
