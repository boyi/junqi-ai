"""Independent scalar checks for a sampled decision, its GAE and PPO terms."""

import argparse
import json
import math

import torch
import yaml

from junqi.agents.inference import Player
from junqi.envs import probe
from junqi.envs.game import private_setup
from junqi.models.policy import load_actor
from junqi.training.storage import experiment, records


def audit(out, game, player, step):
    s = next(
        x
        for x in records(out / "samples.jsonl")
        if (x["game"], x["player"], x["step"]) == (game, player, step)
    )
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    metrics = next(x for x in records(out / "metrics.jsonl") if x["iteration"] == s["version"] + 1)
    rec = next(x for x in records(out / "replay.jsonl") if x["game"] == game)
    path = out / "versions" / f"{s['version']}.pt"
    if cfg["kind"] == "probe":
        q = probe.Question(rec["clue"], rec["mirror"], rec["mine"])
        probs = load_actor(path)(probe.encode([q])).softmax(1)[0].tolist()
        terminal = q.reward(rec["action"])
    else:
        own = private_setup(rec["initial"], player)
        dist = Player(path).distribution(
            own, player, rec["first"], rec["events"][: s["history_end"]]
        )
        if list(dist) != list(map(tuple, s["actions"])):
            raise ValueError("candidate mismatch")
        probs = list(dist.values())
        winner = rec["result"][0]
        terminal = 0 if winner == 2 else 1 if winner == player else -1
        if rec["events"][s["history_end"]][1:3] != s["actions"][s["selected"]]:
            raise ValueError("selected action mismatch")
    values = s["values"][step - 1 :]
    gamma, lam = cfg.get("gamma", 1), cfg.get("lam", 0.95)
    deltas = [gamma * v_next - v for v, v_next in zip(values, values[1:])]
    deltas.append(terminal - values[-1])
    adv = math.fsum((gamma * lam) ** i * d for i, d in enumerate(deltas))
    normalized = (adv - metrics["mean_adv"]) / metrics["std_adv"]
    errors = [
        abs(adv - s["advantage"]),
        abs(terminal - s["terminal"]),
        abs(values[0] - s["old_value"]),
        abs(normalized - s["normalized"]),
        abs(math.log(probs[s["selected"]]) - s["old_logp"]),
        abs(s["before"] - probs[s["selected"]]),
    ]
    errors += [abs(x - y) for x, y in zip(s["probabilities"], probs, strict=True)]
    terms = []
    for row in s["updates"]:
        ratio = math.exp(row["logp"] - s["old_logp"])
        clipped = min(1 + cfg["clip"], max(1 - cfg["clip"], ratio))
        loss = -min(ratio * normalized, clipped * normalized)
        errors.append(abs(loss - row["loss"]))
        terms.append(
            dict(batch=row["batch"], ratio=ratio, loss=loss, contribution=loss / row["size"])
        )
    if max(errors) > 2e-5:
        raise ValueError(f"sample mismatch {max(errors)}")
    return dict(
        game=game,
        player=player,
        step=step,
        terminal=terminal,
        selected=s["actions"][s["selected"]],
        old_value=values[0],
        gae=adv,
        terms=terms,
        before=s["before"],
        after=s["after"],
        max_error=max(errors),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--game", type=int, default=1)
    parser.add_argument("--player", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            audit(experiment(args.experiment), args.game, args.player, args.step),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
