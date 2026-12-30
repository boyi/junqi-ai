"""Post-hoc audit of provable short defences, never consulted by the 086 actor."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.envs.game import rotate
from junqi.search.guard import prefer
from junqi.search.rescue import Defence
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.deadline_pairs import inputs


def classify(v, original, selected):
    """Look for a defence for all possible replies in the next two opposing turns.

    Lack of a certificate does not mean the opponent can force a win.
    Restrict assessment to public observations, including the opponent's moves.
    """
    if selected == original or any(m not in v.actions for m in (original, selected)):
        raise ValueError("expected two distinct legal moves")
    proof = Defence(v)
    safe = proof.check(v.actions, 2, True)
    if original in safe:
        tag = "both" if selected in safe else "dropped"
    elif selected in safe:
        tag = "gained"
    elif safe:
        tag = "other"
    else:
        tag = "unknown"
    return tag, sorted(safe)


def alternative(v, original, selected, prior):
    """Try a certified third option only when neither side of the comparison is certified."""
    tag, held = classify(v, original, selected)
    if tag != "other":
        return selected
    guard = Defence(v).guard
    choices = prefer(set(held), guard.allowed)
    choices = prefer(choices, guard.legal - guard.losses)
    choices = prefer(choices, guard.legal - guard.hangs)
    return max(
        (m for m in v.actions if m in choices), key=lambda m: prior[v.actions.index(m)]
    )


def audit(source, arena):
    stats = Counter()
    totals = Counter()
    for i, (row, game) in enumerate(
        zip(inputs(source), records(arena), strict=True), 1
    ):
        if row["key"] != game["key"]:
            raise ValueError("misaligned layouts")
        for x in game["games"]:
            if x["mode"] != "matched":
                continue
            r = row["pair"][x["first"]]
            t = x["t"]
            p, a, b, *_ = r["events"][t]
            if p != x["side"] or p != x["mover"]:
                raise ValueError("wrong focus")
            v = decision(r, t)
            previous = rotate((a, b), p)
            selected = tuple(x["move"])
            tag, safe = classify(v, previous, selected)
            delta = x["score"] - x["base"]
            stats[tag] += 1
            totals[tag] += delta
            if tag in ("other", "dropped", "gained"):
                print(
                    i,
                    x["first"],
                    p,
                    t + 1,
                    tag,
                    delta,
                    previous,
                    selected,
                    len(safe),
                    safe,
                    flush=True,
                )
    for name in ("both", "dropped", "gained", "other", "unknown"):
        print(name, stats[name], totals[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("arena", type=Path)
    args = parser.parse_args()
    audit(args.source, args.arena)
