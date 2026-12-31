"""Private, opt-in human evaluation. Never place these records in the public catalog."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
from tempfile import NamedTemporaryFile

from junqi.audit_tactics import inspect_game
from junqi.envs.game import BOARD, RULES
from junqi.training.storage import version


def directory():
    return Path(os.environ.get("JUNQI_STUDY", Path.home() / ".local/state/junqi-ai/volunteers"))


@lru_cache(16)
def fingerprint(path, mtime):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(1)
def engine_version():
    return version()


def write_record(path, data):
    # Rename in the same private directory. A crash leaves either a start
    # or a complete game, never a partially serialized or double-counted match.
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(data, f)
    os.replace(f.name, path)


def enroll(match, req, files, *, weights=None):
    browser = req.get("participant")
    if req.get("volunteer") is not True or match.opponent not in files:
        return None
    if not isinstance(browser, str) or not re.fullmatch("[a-f0-9]{32}", browser):
        return None
    model = files[match.opponent]
    info = dict(
        consent=1,
        participant=browser,
        side=match.side,
        first=match.first,
        model=match.opponent,
        weights=weights or fingerprint(model, model.stat().st_mtime_ns),
        code=engine_version(),
        rules=RULES,
        board=BOARD,
    )
    path = directory() / (secrets.token_hex(16) + ".json")
    write_record(path, info)
    return path, info


def finish(match):
    path, info = match.entry
    players = ["a", "a"]
    players[match.side] = "human"
    write_record(
        path,
        dict(
            info,
            players=players,
            initial=match.initial,
            events=match.events,
            result=match.game.result(),
        ),
    )


def summarize(folder, model, digest, code):
    """Stratify by initiative. Give each anonymous browser equal weight."""
    counts, audit = Counter(), Counter()
    groups = defaultdict(list)
    completed = defaultdict(lambda: ([], []))
    first, second = [], []
    for path in sorted(folder.glob("*.json")):
        rec = json.loads(path.read_text())
        if (rec.get("consent"), rec.get("model"), rec.get("weights"), rec.get("code")) != (
            1,
            model,
            digest,
            code,
        ):
            continue
        counts["started"] += 1
        uid = rec["participant"]
        if "result" not in rec:
            counts["unfinished"] += 1
            groups[uid].append(None)
            continue
        audit.update(inspect_game(rec, deep=True))
        winner = rec["result"][0]
        side = rec["side"]
        if rec["players"][side] != "human" or rec["players"][1 - side] != "a":
            raise ValueError("invalid human seat")
        score = 0.5 if winner == 2 else float(winner != side)
        counts["draw" if winner == 2 else "win" if score else "loss"] += 1
        groups[uid].append(score)
        completed[uid][int(rec["first"] == side)].append(score)
        (second if rec["first"] == side else first).append(score)

    def mean(values):
        return sum(values) / len(values) if values else None

    scores = first + second
    # Descriptive only. A player may choose whether to start the other game
    # after seeing the first result. Keep incomplete starts in the main bound.
    pairs = [(mean(a), mean(b)) for a, b in completed.values() if a and b]
    # Sensitivity analysis: count every incomplete start as a loss. Under
    # independent browser groups, Hoeffding gives a one-sided 95% lower bound.
    worst = [mean([x or 0 for x in group]) for group in groups.values()]
    low = max(0, mean(worst) - math.sqrt(math.log(20) / (2 * len(worst)))) if worst else None
    return dict(
        model=model,
        code=code,
        weights=digest,
        started=counts["started"],
        unfinished=counts["unfinished"],
        completed=len(scores),
        browsers=len(groups),
        win=counts["win"],
        draw=counts["draw"],
        loss=counts["loss"],
        score=mean(scores),
        ai_first=dict(n=len(first), score=mean(first)),
        ai_second=dict(n=len(second), score=mean(second)),
        both_initiatives=dict(
            browsers=len(pairs),
            ai_first=mean([a for a, _ in pairs]),
            ai_second=mean([b for _, b in pairs]),
            score=mean([(a + b) / 2 for a, b in pairs]),
        ),
        conservative_browser_score=mean(worst),
        lower95=low,
        audit=audit,
    )


if __name__ == "__main__":
    from junqi.web.service import BUNDLED

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=directory())
    parser.add_argument("--model", choices=BUNDLED, default="TACTIC-010")
    args = parser.parse_args()
    path = BUNDLED[args.model]
    print(
        json.dumps(
            summarize(
                args.folder,
                args.model,
                fingerprint(path, path.stat().st_mtime_ns),
                engine_version(),
            ),
            indent=2,
        )
    )
