"""Check conditional flag opportunities with replay-compatible worlds and legal opponent replies."""

from random import Random

from junqi.agents.inference import probabilities
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.flag_window import windows
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from scripts import window_trial as trial
from scripts.check_draws import choose
from scripts.teach_probe import best


def worlds(v, seed):
    check(v)
    ev = Evidence(v.history)
    sampler = Sampler(ev, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(seed)
    flags = [i for i, rs in supported(ev).items() if 12 in rs]
    if not flags:
        raise ValueError("no feasible headquarters")
    for h in sorted(flags) if len(flags) > 1 else flags * 2:
        for _ in range(64):
            ranks = sampler.draw(rng, fixed={ev.at[h]: 12})
            b = opening(v)
            for i, k in ranks.items():
                b[i] = -k
            try:
                sim = Simulation(b, v.history)
            except ValueError:
                continue
            if not sim.game.is_terminal() and sim.decision() == v:
                yield h, b
                break
        else:
            raise ValueError("cannot replay a supported flag placement")


def prove(v, army, h, m):
    """A win may already be terminal by blockade. Otherwise actually take the HQ."""
    sim = Simulation(army, v.history)
    if sim.decision() != v:
        raise ValueError("private prefix mismatch")
    sim.move(m)
    if sim.game.is_terminal():
        if sim.game.get_rewards()[0] != 1:
            raise ValueError("unexpected terminal")
        return 0
    tested = 0
    for reply in sim.decision().actions:
        branch = Simulation(army, v.history)
        branch.move(m)
        branch.move(reply)
        take = (m[1], h)
        if branch.game.is_terminal() or take not in branch.decision().actions:
            raise ValueError(f"reply {reply} prevents {take}")
        branch.move(take)
        if not branch.game.is_terminal() or branch.game.get_rewards()[0] != 1:
            raise ValueError("conditional attack failed")
        tested += 1
    return tested


def audit(v, choices, why, review):
    old = choices["061"]
    stage = review.parent.proposal.selected
    live = trial.actors["089"]
    expected = probabilities(live, v)
    if best(v, expected) != choices["089"]:
        raise ValueError("live and recorded decisions differ")
    for tag in ("061", "088", "086"):
        if choose(trial.actors[tag], v) != choices[tag]:
            raise ValueError("incorrect parent action")
    stats = []
    hits = windows(v, [old, stage])
    for h, b in worlds(v, 89061 + len(v.history)):
        u = Simulation(b, v.history).decision()
        if (
            trial.decide(u, old) != (choices, why, review)
            or probabilities(live, u) != expected
        ):
            raise ValueError("policy or forecast sees an unseen rank")
        n = sum(prove(u, b, h, m) for m in (old, stage) if h in hits[m])
        stats.append([h, n])
    if len(stats) != 2:
        raise ValueError("incomplete swaps")
    return {"flags": stats, "old": sorted(hits[old]), "stage": sorted(hits[stage])}


def rollout(b, v, old, parent, variant, opponent, rule):
    from scripts.search_labels import replay_line

    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("invalid branch prefix")
    steps = []
    while not sim.game.is_terminal():
        u = sim.decision()
        check(u)
        if sim.game.current_player():
            m = choose(opponent, u)
        else:
            proposal = choose(parent, u)
            m = rule(u, proposal)
            if not sim.prefix and proposal != old:
                raise ValueError("recorded proposal is stale")
            if m != proposal:
                expected = probabilities(variant, u)
                if best(u, expected) != m:
                    raise ValueError("wrong variant action")
                flags = []
                for flag, army in worlds(u, 890013 + len(u.history)):
                    alt = Simulation(army, u.history).decision()
                    if probabilities(variant, alt) != expected:
                        raise ValueError("changed policy under hidden substitution")
                    flags.append(flag)
                steps.append(
                    {"t": len(u.history), "old": proposal, "new": m, "flags": flags}
                )
        sim.move(m)
    line = {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}
    replay_line(b, v, steps[0]["new"], line)
    return steps, line


def replay_variant(row, arena, parent, variant, opponent, rule):
    """Compare a variant to 089 vs 061. Reuse only the identical prefix."""
    from junqi.envs.game import Memory, private_setup, rotate
    from scripts.habit_audit import score

    if row["key"] != arena["key"]:
        raise ValueError("layout mismatch")
    games = [x for x in arena["games"] if x["mode"] == "full"]
    scores, base, changes = [], [], []
    for p in (0, 1):
        for first, r in enumerate(row["pair"]):
            candidate = next(
                (x for x in games if x["first"] == first and x["side"] == p), None
            )
            before = score(r, p) if candidate is None else candidate["score"]
            start = len(r["events"]) if candidate is None else candidate["t"]
            events = r["events"][:start]
            if candidate:
                if candidate["mover"] != p:
                    raise ValueError("unexpected first departure")
                # Return the mover-relative continuation to absolute coordinates.
                for side, i, j, out, h, k in candidate["line"]["events"]:
                    flags = (
                        [h, k] if not p else [59 - z if z >= 0 else -1 for z in (k, h)]
                    )
                    events.append([side ^ p, *rotate((i, j), p), out, *flags])
            mem = Memory(private_setup(r["initial"], p), p, first)
            base.append(before)
            scores.append(before)
            for t, e in enumerate(events):
                if e[0] == p and not e[3]:
                    v = mem.decision()
                    old = rotate(e[1:3], p)
                    if rule(v, old) != old:
                        b = (
                            r["initial"]
                            if p == 0
                            else [-a for a in reversed(r["initial"])]
                        )
                        steps, line = rollout(
                            b, v, old, parent, variant, opponent, rule
                        )
                        changes.append(
                            {
                                "first": first,
                                "side": p,
                                "t": t,
                                "steps": steps,
                                "line": line,
                            }
                        )
                        scores[-1] = line["score"]
                        break
                mem.push(e)
    return {"key": row["key"], "base": base, "scores": scores, "changes": changes}


def main():
    import argparse
    from pathlib import Path

    from junqi.models.policy import load_actor
    from junqi.training.storage import append, records
    from scripts.afterstate_pairs import load
    from scripts.deadline_pairs import inputs
    from scripts.window_finish import FinishSearch, convert
    from scripts.window_recall import RecallSearch, recall

    parser = argparse.ArgumentParser()
    for name in ("root", "source", "arena", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--rule", choices=["recall", "convert"], required=True)
    a = parser.parse_args()
    trial.setup(a.root)
    variant = load_actor(a.root / "088.pt")
    method, rule = (
        (RecallSearch, recall) if a.rule == "recall" else (FinishSearch, convert)
    )
    variant.search = method(load(a.root / "088.pt"))
    a.target.touch(exist_ok=False)
    for row, arena in zip(inputs(a.source), records(a.arena), strict=True):
        result = replay_variant(
            row, arena, trial.actors["089"], variant, trial.actors["061"], rule
        )
        append(a.target, [result])


if __name__ == "__main__":
    main()
