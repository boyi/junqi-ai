"""Bradley-Terry training with optional direct attack-versus-attack comparisons."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from junqi.models.preference import Preference, inputs, restore
from scripts.afterstate_pairs import load

MODES = {"anchor": (False, False), "repeat": (True, False), "rank": (True, True)}
PENALTIES = (0.05, 0.5, 5.0)


def pairs(groups):
    """All unordered pairs within a position, including nonadjacent moves."""
    if groups.ndim != 1 or len(groups) == 0 or not torch.all(groups[1:] >= groups[:-1]):
        raise ValueError("expected ordered positions")
    _, rev, counts = torch.unique_consecutive(
        groups, return_inverse=True, return_counts=True
    )
    if counts.max() > 3:
        raise ValueError("too many actions in group")
    first = []
    second = []
    for k in (1, 2):
        i = torch.where(groups[k:] == groups[:-k])[0]
        first.append(i)
        second.append(i + k)
    return torch.cat(first), torch.cat(second), counts[rev]


def targets(y, repeat):
    """The teacher's values are same-army score differences, never outcomes as inputs."""
    if y.ndim != 3 or y.shape[1:] != (7, 3):
        raise ValueError("expected seven aligned continuations")
    learned, flat = ([0, 1, 3, 4], [2, 5, 6]) if repeat else ([0, 1], [2])
    return torch.stack([y[:, k, 1].double().mean(1) for k in (learned, flat)], dim=1)


def comparisons(z, delta, weight, groups, direct):
    # Quiet has anchored logit zero. Form any additional comparisons before
    # flattening to avoid mixing observations or different hidden armies.
    left, right, n = pairs(groups)
    if direct and len(left):
        extra = weight[left] * 2 / (n[left] - 1)
        z = torch.cat((z, z[left] - z[right]))
        delta = torch.cat((delta, delta[left] - delta[right]))
        weight = torch.cat((weight, extra))
    if delta.abs().max() > 1 + 1e-7:
        raise ValueError("inconsistent terminal scores")
    y = (delta.flatten() + 1) / 2
    w = weight.double().repeat_interleave(2)
    return z.flatten(0, 1), y, w / w.sum()


def fit(features, y, w, g, mode, penalty):
    repeat, direct = MODES[mode]
    model = Preference()
    seen = features.double().flatten(0, 1)
    model.mean.copy_(seen.mean(0))
    model.scale.copy_(seen.std(0).clamp_min(0.1))
    x, target, weight = comparisons(
        model.transform(features), targets(y, repeat), w, g, direct
    )
    theta = torch.zeros_like(model.coefficients, requires_grad=True)
    opt = torch.optim.LBFGS(
        [theta], max_iter=45, tolerance_change=1e-10, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        data = binary_cross_entropy_with_logits(
            x @ theta, target, weight=weight, reduction="sum"
        )
        loss = data + penalty * theta[:-1].square().sum() / 2
        loss.backward()
        return loss

    opt.step(closure)
    model.coefficients.copy_(theta.detach())
    return restore(model.state_dict())


def error(pred, target, groups):
    # Equal emphasis on getting the sign against quiet and ranking attacks.
    a, b, _ = pairs(groups)
    point = (pred - target).square().mean()
    if len(a) == 0:
        return point.item()
    contrast = ((pred[a] - pred[b]) - (target[a] - target[b])).square().mean()
    return (point + contrast).item()


def train(data, output):
    torch.set_num_threads(1)
    x, p, y, weight, _, groups, folds = load(data)
    if set(folds.tolist()) != set(range(5)):
        raise ValueError("expected five training folds")
    a, b, _ = pairs(groups)
    if not torch.equal(folds[a], folds[b]):
        raise ValueError("position split across folds")
    output.mkdir(exist_ok=False)
    print("training", len(x), len(a), flush=True)
    features = inputs(x, p)
    for mode in MODES:
        errors = []
        for penalty in PENALTIES:
            oof = torch.zeros(len(x), dtype=torch.float64)
            for k in range(5):
                keep = folds != k
                model = fit(
                    features[keep], y[keep], weight[keep], groups[keep], mode, penalty
                )
                oof[~keep] = model.estimate(x[~keep], p[~keep])[:, 0]
            errors.append(error(oof, y[:, 0, 1], groups))
            print("cross-validation", mode, penalty, errors[-1], flush=True)
        penalty = PENALTIES[errors.index(min(errors))]
        model = fit(features, y, weight, groups, mode, penalty)
        print("selected", mode, penalty, flush=True)
        torch.save(model.state_dict(), output / (mode + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    train(**vars(parser.parse_args()))
