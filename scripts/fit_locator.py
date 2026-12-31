"""Fit a distribution over unique commander locations, split by layout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.commander import WIDTH
from junqi.models.locator import Locator, load, predict, prior
from scripts.contact_stats import grouped_interval


def data(path, start, stop):
    with np.load(path, allow_pickle=False) as z:
        groups = int(z["groups"])
        stop = groups if stop is None else stop
        key = z["key"]
        if not 0 <= start < stop <= groups or key.ndim != 2 or key.shape[1] != 10:
            raise ValueError("invalid layout split")
        keep = (key[:, 0] >= start) & (key[:, 0] < stop)
        key = torch.from_numpy(key[keep]).long()
        x = torch.from_numpy(z["x"][keep])
        base = torch.from_numpy(z["base"][keep])
        offers = bool(z["offers"])
    n = len(key)
    index = torch.arange(n)
    tgt, rank, y = key[:, 7:10].T
    if (
        not n
        or x.shape != (n, 25, WIDTH)
        or base.shape != (n,)
        or min(int(tgt.min()), int(y.min())) < 0
        or max(int(tgt.max()), int(y.max())) >= 25
        or not torch.isfinite(x).all()
        or not ((base > 0) & (base < 1)).all()
        or not (x[index, y, 0] == 1).all()
        or not (x[index, tgt, 0] == 1).all()
        or not ((rank == 9) == (tgt == y)).all()
        or not (x[:, :, 0].sum(1) >= 2).all()
    ):
        raise ValueError("invalid labels or features")
    return key, x, base, stop - start, offers


def objective(logits, key):
    target, y = key[:, 7], key[:, 9]
    k = torch.arange(len(y))
    # The second proper score emphasizes the contact without giving the
    # chosen target to the model. Compute both binary outcomes in log space.
    norm = torch.logsumexp(logits, 1)
    other = logits.clone()
    other[k, target] = -torch.inf
    event = torch.where(target == y, logits[k, target], torch.logsumexp(other, 1))
    return F.cross_entropy(logits, y) + 0.5 * (norm - event).mean()


def fit(key, x, seed, scale):
    torch.manual_seed(seed)
    model = Locator(scale)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    for epoch in range(10):
        if epoch == 7:
            opt.param_groups[0]["lr"] = 0.0008
        for ids in torch.randperm(len(x)).split(256):
            loss = objective(model(x[ids]), key[ids])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
        print(
            "scale" if scale else seed,
            epoch + 1,
            round(float(model.power.detach()), 4),
            flush=True,
        )
    return model.state_dict()


def measure(dist, contact, key):
    truth = key[:, 9]
    hit = key[:, 8] == 9
    categorical = -dist[torch.arange(len(key)), truth].double().clamp_min(1e-12).log()
    q = contact.double().clamp(1e-12, 1 - 1e-12)
    binary = -torch.where(hit, q, 1 - q).log()
    return torch.stack(
        (
            categorical,
            binary,
            (q - hit.double()).square(),
            (dist.argmax(1) == truth).double(),
        ),
        dim=1,
    )


@torch.no_grad()
def evaluate(path, models, start, stop=None):
    key, x, base, n, offers = data(path, start, stop)
    groups = key[:, 0].numpy() - start
    target = key[:, 7]
    observed = key[:, 8] == 9
    result = {}
    print(
        "layouts",
        n,
        "offers",
        offers,
        "positions",
        len(x),
        "commanders",
        int(observed.sum()),
    )
    for name in ("061", "scale", "track"):
        dist = (
            prior(x).softmax(1)
            if name == "061"
            else torch.cat([predict(models[name], b) for b in x.split(512)])
        )
        if (
            not torch.allclose(dist.sum(1), torch.ones(len(x)), atol=1e-6)
            or (dist[x[:, :, 0] == 0] != 0).any()
        ):
            raise ValueError("infeasible probability")
        q = base if name == "061" else dist[torch.arange(len(key)), target]
        result[name] = measure(dist, q, key).numpy()
        print(
            name,
            "location NLL, contact NLL, Brier, top1",
            np.round(result[name].mean(0), 6),
        )
        for tag, ids in (
            ("061-low", base < 0.1),
            ("self-low", q < 0.1),
            ("senior", (key[:, 6] >= 7) & (key[:, 6] <= 9)),
        ):
            print(
                tag,
                int(ids.sum()),
                "expected",
                round(float(q[ids].sum()), 3),
                "observed",
                int(observed[ids].sum()),
            )
        if name != "061":
            for j, metric in enumerate(("position", "contact", "Brier")):
                print(
                    metric,
                    "delta",
                    grouped_interval(
                        groups, result[name][:, j] - result["061"][:, j], n
                    ),
                )
    print(
        "track-scale position",
        grouped_interval(groups, result["track"][:, 0] - result["scale"][:, 0], n),
    )


def run(source, output, split, start, stop, check):
    torch.set_num_threads(1)
    if not check:
        if output.exists():
            raise FileExistsError(output)
        key, x, _, _, offers = data(source, 0, split)
        if offers or start < split:
            raise ValueError("need disjoint contact layouts")
        print("fit", len(x), split, flush=True)
        models = {
            "scale": [fit(key, x, 1001, True)],
            "track": [fit(key, x, k, False) for k in (1001, 1003, 1007)],
        }
        with output.open("xb") as f:
            torch.save({"models": models, "width": WIDTH, "split": split}, f)
    evaluate(source, load(output), start, stop)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int, default=6496)
    p.add_argument("--start", type=int, default=6496)
    p.add_argument("--stop", type=int)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
