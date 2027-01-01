"""Compare private consented games to the same screen on machine control games."""

import argparse
from collections import Counter
from math import exp, fsum, log
from pathlib import Path

import torch

from junqi import challenge140
from junqi.challenge119 import reverse
from junqi.envs.game import Memory
from junqi.models import aftermath as model
from junqi.search import aftermath
from junqi.search import aftermath_watch as watch
from scripts.aftermath_rows import labels, masked, pressure
from scripts.column_games import source
from scripts.margin_gamescore import lost
from scripts.paired_reserve_replies import volunteered

EXPERTS = tuple(i / 10 for i in range(11))
FIELDS = ("static", "uniform", "reply", "adapt")


class Trust:
    """Predict first. Update the posterior only after a public opponent reply."""

    def __init__(self):
        self.weights = [1 / len(EXPERTS)] * len(EXPERTS)

    def mix(self, prob):
        w = fsum(a * b for a, b in zip(EXPERTS, self.weights, strict=True))
        return w, [w * p + (1 - w) / len(prob) for p in prob]

    def update(self, prob, idx):
        values = [
            p * (a * prob[idx] + (1 - a) / len(prob))
            for p, a in zip(self.weights, EXPERTS, strict=True)
        ]
        total = fsum(values)
        self.weights = [p / total for p in values]


class Tempo:
    """Retrospective test of a per-game correction using non-overlapping windows."""

    def __init__(self):
        self.weights = [1 / 12, 2 / 12, 6 / 12, 2 / 12, 1 / 12]
        self.pending = None

    def forecast(self, history, p):
        # The last opponent turn is at offset 7. Allow the recapture at
        # offset 8 before updating. Nothing past the current view is read.
        if self.pending is not None:
            start, branches = self.pending
            if len(history) >= start + 9:
                reached = pressure(history[start : start + 9], 1)
                weights = [
                    w * (a if reached else 1 - a)
                    for w, a in zip(self.weights, branches, strict=True)
                ]
                total = fsum(weights)
                self.weights = [w / total for w in weights]
                self.pending = None
        p = min(1 - 1e-7, max(1e-7, p))
        branches = [p / (p + (1 - p) * exp(-k)) for k in (-4, -2, 0, 2, 4)]
        if self.pending is None:
            self.pending = len(history), branches
        return fsum(a * w for a, w in zip(branches, self.weights, strict=True))


def observe(actor, nets, own, f, h, y):
    a, b = Memory(own, 0, f), Memory(own[::-1], 1, 1 - f)
    counts = Counter()
    trust = Trust()
    tempo = Tempo()
    for t, e in enumerate(h):
        if not e[0]:
            counts["our_turns"] += 1
            v = a.decision()
            if v != b.decision():
                raise ValueError("different seats")
            m = tuple(e[1:3])
            if not v.board[m[1]]:
                counts["all_quiet_losses"] += lost(v, h[t : t + 3])
            if watch.eligible(v, m) and t + 1 < len(h):
                options = aftermath.encode(actor, v, m)
                forecasts = model.estimate(nets, options)
                pred = forecasts["reply"]
                alert = watch.choose(actor, nets, v, m, before=pred)
                prob = forecasts["prob"]
                w, adaptive = trust.mix(prob)
                forecasts["adapt"] = [
                    w * x + (1 - w) * z
                    for x, z in zip(pred, forecasts["uniform"], strict=True)
                ]
                corrected = tempo.forecast(v.history, pred[2])
                backed = bool(alert and watch.backed(actor, v, m, alert.move))
                # The recorded reply and result are used for diagnostics only.
                later = h[t : t + 10]
                s = {"own": own, "first": f, "prefix": h[:t]}
                truth = labels(v, s, later, y)
                idx = options.actions.index(tuple(later[1][1:3]))
                counts["trust"] += w
                counts["sharpness"] += max(prob)
                counts["uniform_nll"] += log(len(prob))
                counts["reply_nll"] -= log(max(prob[idx], 1e-30))
                counts["adapt_nll"] -= log(adaptive[idx])
                counts["online_home"] += corrected
                counts["online_error"] += (corrected - truth[2]) ** 2
                counts["observed_home"] += truth[2]
                counts["predicted_home"] += pred[2]
                counts["adapted_home"] += forecasts["adapt"][2]
                trust.update(prob, idx)
                counts["decisions"] += 1
                counts["top"] += prob.index(max(prob)) == idx
                counts["top3"] += (
                    idx
                    in sorted(range(len(prob)), key=prob.__getitem__, reverse=True)[:3]
                )
                counts["immediate"] += lost(v, later)
                counts["loss"] += truth[1]
                counts["alarm"] += pred[1] >= watch.DANGER
                counts["alarm_hit"] += pred[1] >= watch.DANGER and truth[1]
                if alert:
                    counts["offers"] += 1
                    counts["offers_hit"] += truth[1]
                    counts["first_offer"] += counts["offers"] == 1
                    counts["first_backed"] += counts["offers"] == 1 and backed
                    counts["first_backed_hit"] += (
                        counts["offers"] == 1 and backed and truth[1]
                    )
                    counts["first_offer_hit"] += counts["offers"] == 1 and truth[1]
                for key in FIELDS:
                    for name, x, z in zip(
                        model.TARGETS, forecasts[key], truth, strict=True
                    ):
                        counts[key + "_" + name] += (x - z) ** 2
        a.push(e)
        b.push(reverse(e))
    return counts


def run(folder, archive, machine):
    torch.set_num_threads(1)
    base = challenge140.load()[1].player
    nets = model.load(folder)
    games = (
        (masked(g) for g in source([archive], True, (machine,)))
        if machine
        else volunteered(archive, scored=True)
    )
    data = [observe(base.actor, nets, *args) for args in games]
    c = sum(data, Counter())
    print("games", len(data))
    if not c["decisions"]:
        return
    for name in (
        "our_turns",
        "decisions",
        "all_quiet_losses",
        "immediate",
        "loss",
        "top",
        "top3",
        "alarm",
        "alarm_hit",
        "offers",
        "offers_hit",
        "first_offer",
        "first_offer_hit",
        "first_backed",
        "first_backed_hit",
    ):
        print(name, c[name])
    for k in (
        "trust",
        "sharpness",
        "uniform_nll",
        "reply_nll",
        "adapt_nll",
        "observed_home",
        "predicted_home",
        "adapted_home",
        "online_home",
        "online_error",
    ):
        print(k, round(c[k] / c["decisions"], 6))
    for key in FIELDS:
        print(key, [round(c[key + "_" + n] / c["decisions"], 6) for n in model.TARGETS])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--machine", choices=("160", "161"))
    run(**vars(p.parse_args()))
