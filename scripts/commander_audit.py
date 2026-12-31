"""Replay both branches and attribute casualties to public token trajectories."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from junqi.envs.game import private_setup, reconstruct
from junqi.search import commander
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sequence import covered
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.bomb_audit import branches, exchanges
from scripts.recall_trial import report
from scripts.search_labels import replay_line
from scripts.sequence_audit import replay


def window(board, events, move):
    """Postmortem only. Track the attacker and target through the next six plies."""
    src, dst = move
    counts = Counter()
    b = list(board)
    soldier, enemy = src, dst
    for t, (side, i, j, k, *_) in enumerate(events[:6]):
        if not b[i] or (b[i] < 0) != bool(side):
            raise ValueError("invalid turn")
        if k:
            own = j if side else i
            other = i if side else j
            ours = b[own]
            theirs = -b[other]
            if not ours > 0 or not theirs > 0:
                raise ValueError("missing combatant")
            fall = k == 3 or k == (1 if side else 2)
            kill = k == 3 or k == (2 if side else 1)
            if fall:
                counts["own_officer"] += int(7 <= ours <= 9)
                counts["own_piece"] += 1
                if soldier == own:
                    counts["attacker_lost"] += 1
                    soldier = None
                if enemy == other and not kill:
                    counts["target_captures"] += 1
                    counts["target_takes_officer"] += int(7 <= ours <= 9)
                    if t > 0:
                        counts["later_captures"] += 1
            if kill:
                counts["enemy_officer"] += int(7 <= theirs <= 9)
                counts["enemy_piece"] += 1
                if enemy == other:
                    counts["target_removed"] += 1
                    enemy = None
        if soldier == i:
            soldier = j
        if enemy == i:
            enemy = j
        if k in (0, 1, 4):
            b[j] = b[i]
        elif k == 3:
            b[j] = 0
        b[i] = 0
    return counts


def intervention(v, board, ref, alt, z):
    t = len(v.history)
    old, m = tuple(z["old"]), tuple(z["move"])
    if old not in v.actions or not commander.candidate(v, old):
        raise ValueError("not an eligible reference")
    d = Defence(v)
    g = d.guard
    safe = choices(v, guard=g) - g.hangs - g.losses - g.waste
    if old not in safe or m not in safe or not d.check([m], 3, True):
        raise ValueError("uncertified response")
    if m[1] == old[1]:
        if v.board[m[0]] <= v.board[old[0]]:
            raise ValueError("expected an upgrade")
    elif v.board[m[1]] or not covered(v, old, m, g.known):
        raise ValueError("uncovered retreat")
    # Only now use the full layout for scoring and replay, including the
    # opponent's actual rank at the last instant before the two lines diverge.
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("bad prefix")
    state = sim.game.get_global_state()[0]
    rank = -state[old[1]]
    if rank != -board[Evidence(v.history).at[old[1]]]:
        raise ValueError("target moved incorrectly")
    scores = []
    for line, act in [(ref, old), (alt, m)]:
        suffix = line["events"][t:]
        replay_line(board, v, act, {"events": suffix, "score": line["score"]})
        scores.append(window(state, suffix, old))
    return rank, scores


def run(sources, parent, main, trial, mode, deep):
    a, b, edits, early, late = Counter(), Counter(), Counter(), Counter(), Counter()
    left, right = [], []
    change = Counter()
    for (_, row), prev, ctrl, out in zip(
        grouped(sources), records(parent), records(main), records(trial), strict=True
    ):
        points = {}
        for (f, p), board, ref, alt, z in branches(row, prev, ctrl, out, mode):

            def count(line, board=board, first=f ^ p):
                return replay(
                    board, first, line["events"], line["score"], [], deep
                ) + exchanges(board, first, line["events"])

            old = count(ref)
            a.update(old)
            points[f, p] = (ref["score"], (alt or ref)["score"])
            if alt is None:
                b.update(old)
                continue
            b.update(count(alt))
            v = reconstruct(private_setup(board, 0), 0, f ^ p, ref["events"][: z["t"]])
            rank, (x, y) = intervention(v, board, ref, alt, z)
            early.update(x)
            late.update(y)
            edits[z["mode"]] += 1
            edits["commander"] += int(rank == 9)
            edits["old_failed"] += int(ref["events"][z["t"]][3] == 2)
            edits["changed"] += 1
            change[z["mode"]] += alt["score"] - ref["score"]
        pairs = [points[f, p] for p in (0, 1) for f in (0, 1)]
        left.append([q[0] for q in pairs])
        right.append([q[1] for q in pairs])
    if not left:
        raise ValueError("empty series")
    report(left, right, labels=("096", mode))
    d = np.asarray(right).mean(1) - np.asarray(left).mean(1)
    rng = np.random.default_rng(421100)
    samples = rng.choice(d, (20000, len(d))).mean(1)
    print(
        "paired difference pp",
        np.round(100 * np.array([d.mean(), *np.quantile(samples, [0.025, 0.975])]), 4),
    )
    print("096", a)
    print(mode, b)
    print("edits", edits, "net by mode", change)
    print("six plies old", early)
    print("six plies new", late)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--mode", choices=commander.MODES, default="track")
    p.add_argument("--deep", action="store_true")
    run(**vars(p.parse_args()))
