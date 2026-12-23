"""Test 004 attack labels by changing only our next three decisions."""

import argparse
import json
from pathlib import Path

import torch

from junqi.models.policy import encode, load_actor
from junqi.search.balanced import sample
from junqi.search.evidence import Evidence
from junqi.training.branches import check_game, decision, finish
from junqi.training.paired import branches
from scripts.check_draws import choose
from scripts.flag_race import attack
from scripts.score_pooled import held_games


@torch.no_grad()
def play(actor, sim, search):
    # Both start after the same action. The opponent always plays 004.
    for _ in range(6):
        if sim.game.is_terminal():
            break
        v = sim.decision()
        if search and sim.game.current_player() == 0:
            move = choose(actor, v)
        else:
            move = v.actions[int(actor(encode([v], informed=True))[0].argmax())]
        sim.move(move)
    short = sim.game.is_terminal() and sim.game.result()[0] == 0
    return dict(short=short, score=finish(actor, [sim])[0])


def screen(actor, v, actions):
    e = Evidence(v.history)
    rows = actor.search.distribution(e, v.history).tolist()
    boards = list(sample(v, e, rows, tag="teacher-race", count=32))
    return [sum(attack(b, v.quiet, m) for b in boards) for m in actions]


def measure(actor, game, row):
    check_game(game)
    if row["game"] != game["game"] or not 0 <= row["ply"] < len(game["events"]):
        raise ValueError("unexpected game or ply")
    v = decision(game, row["ply"])
    actions = list(map(tuple, row["actions"]))
    if len(set(actions)) != len(actions) or not set(actions) <= set(v.actions):
        raise ValueError("invalid move list")
    counts = screen(actor, v, actions)
    selected = [i for i, count in enumerate(counts) if count >= 16]
    # Only after the screen is fixed may the replay referee restore the game.
    initial = game["initial"]
    if game["first"] ^ (row["ply"] % 2):
        initial = [-r for r in initial[::-1]]
    trials = []
    for i in selected:
        a, b = branches(v, [actions[i]], [initial, initial])
        control, search = play(actor, a, False), play(actor, b, True)
        if control["score"] != row["scores"][i]:
            raise ValueError("004 continuation mismatch")
        trials.append(dict(move=actions[i], count=counts[i], control=control, search=search))
    return dict(source=row["source"], game=game["game"], ply=row["ply"] + 1,
                actions=len(actions), trials=trials)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--held", type=Path, required=True)
    p.add_argument("--files", type=Path, nargs="+", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = load_actor(args.model)
    for game, row in held_games(args.files, args.held):
        print(json.dumps(measure(actor, game, row)), flush=True)
