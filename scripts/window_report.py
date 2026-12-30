"""Report each match on complete four-seat blocks, including identical games."""

import argparse
import json
from pathlib import Path

from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.window_trial import MATCHES


def totals(row, arena, probes):
    if not row["key"] == arena["key"] == probes["key"]:
        raise ValueError("layout mismatch")
    base = [score(r, p) for p in (0, 1) for r in row["pair"]]
    out = {mode: base.copy() for mode in (*MATCHES, "probe")}
    seen = set()
    for group, probe in ((arena, False), (probes, True)):
        for x in group["games"]:
            p, f = x["side"], x["first"]
            mode = "probe" if probe else x["mode"]
            if not probe and mode not in MATCHES:
                raise ValueError("unknown match")
            q = p if probe else x["mover"]
            if (mode, p, f) in seen or any(a not in (0, 1) for a in (p, f, q)):
                raise ValueError("duplicate or invalid seat")
            seen.add((mode, p, f))
            if not probe and MATCHES[mode][1] == "061" and q != p:
                raise ValueError("opponent cannot depart from itself")
            r = row["pair"][f]
            first = x["changes"][0] if probe else x
            t = first["t"]
            if not 0 <= t < len(r["events"]) or r["events"][t][0] != q:
                raise ValueError("invalid divergence")
            b = r["initial"] if not q else [-a for a in reversed(r["initial"])]
            replay_line(b, decision(r, t), tuple(first["move"]), x["line"])
            own = x["line"]["score"]
            points = own if q == p else 1 - own
            if x["base"] != base[2 * p + f] or (not probe and x["score"] != points):
                raise ValueError("incorrect score perspective")
            out[mode][2 * p + f] = points
    return out


def report(source, arena, probes):
    blocks = [
        totals(*group)
        for group in zip(inputs(source), records(arena), records(probes), strict=True)
    ]
    results = {}
    for mode in (*MATCHES, "probe"):
        baseline = (
            "parent" if mode in ("full", "flag", "defend", "camp", "geometry") else None
        )
        results[mode] = summary([b[mode] for b in blocks])
        if baseline:
            delta = [
                x - y for b in blocks for x, y in zip(b[mode], b[baseline], strict=True)
            ]
            results[mode].update(
                better=sum(x > 0 for x in delta),
                worse=sum(x < 0 for x in delta),
                points_vs_parent=sum(delta),
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "arena", "probes"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.source, args.arena, args.probes), indent=2))
