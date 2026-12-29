"""Reconsider only the final choice of an uncertain exposed-flag attack."""

import torch

from junqi.models.commitment import alternative, features, forecast
from junqi.models.pursuit import routes

MIN_GAIN = 0.04


@torch.no_grad()
def decision(net, x):
    event, delta = net(torch.tensor([x], dtype=torch.float32))
    scores = forecast(event, delta)[0].tolist()
    mean = scores[4] - scores[0] + (scores[3] - scores[1]) / 2
    return {
        "gain": mean,
        "probabilities": scores,
        "reply": event.softmax(-1)[0].tolist() if event is not None else None,
        "use": x[0] < 0.8 and mean > MIN_GAIN,
    }


@torch.no_grad()
def proposal(actor, v, attack, prior=None):
    if attack not in routes(v):
        return None
    if prior is None:
        from junqi.agents.inference import neural_prior

        prior = neural_prior(actor, v)
    wait = alternative(v, attack, prior)
    if wait is None:
        return None
    x = features(actor, v, attack, wait, prior)
    return {"moves": [attack, wait], "x": x}


@torch.no_grad()
def reconsider(actor, v, scores, prior):
    original = v.actions[scores.index(max(scores))]
    plan = proposal(actor, v, original, prior)
    if plan is None or not decision(actor.search.commitment, plan["x"])["use"]:
        return scores
    return [float(m == plan["moves"][1]) for m in v.actions]
