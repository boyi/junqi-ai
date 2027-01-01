"""Host-only aggregate of verified voluntary records. Never save individual scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge140
from junqi.envs.game import Memory, private_setup
from junqi.models.riposte import HEADS, predict
from junqi.search import advance140, riposte
from junqi.search import front_cover as front
from junqi.search.handoff import State
from scripts import reexposure_match as match
from scripts import riposte_audit
from scripts.reexposure_audit import human
from scripts.reexposure_games import orient


@torch.no_grad()
def tally(base, model, records):
    totals = {name: Counter() for name in ("computer", "human")}
    for record in records:
        for side, c in enumerate(totals.values()):
            b, f, h = orient(*record, side)
            c["games"] += 1
            own = private_setup(b, 0)
            mem = Memory(own, 0, f)
            referee = Game(b, f)
            for t, e in enumerate(h):
                if not e[0]:
                    c["decisions"] += 1
                    m = tuple(e[1:3])
                    v = mem.decision()
                    if riposte.valid(v.board, m):
                        x, _ = riposte.features(base.actor.search, v, m)
                        predicted = {name: predict(model, x, name) for name in HEADS}
                        y = riposte_audit.labels(referee.get_global_state()[0], h, t)
                        c["attacks"] += 1
                        for name, p in predicted.items():
                            c[name] += int(y[name])
                            c[name + "_expected"] += p
                        if predicted["bad"] >= front.THRESHOLD:
                            c["high"] += 1
                            c["hit"] += int(y["bad"])
                        if front.eligible(v.board, v.moved, m):
                            c["front"] += 1
                            c["bad_front"] += int(y["bad"])
                            c["eligible_played"] += int(
                                bool(front.offer(base, model, v, m))
                            )
                    if not side and any(
                        front.eligible(v.board, v.moved, a) for a in v.actions
                    ):
                        c["possible"] += 1
                        prefix = h[:t]
                        ref, state = base.step(own, 0, f, prefix)
                        q = front.offer(base, model, v, ref)
                        if q and state == advance140.State():
                            c["cold_offer"] += 1
                            c["same_attack"] += int(ref == m)
                            match.verify_choice(
                                front.Player(base, model),
                                match.test_views(v, f, prefix),
                                None,
                                (q.camp, State(decided=True)),
                            )
                if referee.step(tuple(e[1:3])) != e:
                    raise ValueError("invalid record")
                mem.push(e)
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("model", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    player = challenge140.load()[1].player
    match.ev.web.player = player
    head = json.loads(a.model.read_text())["full"]
    print(json.dumps(tally(player, head, human(a.folder)), sort_keys=True))
