"""On-policy, complete-game PPO. GAE recurs over one player's decisions."""

from dataclasses import dataclass

import numpy as np
import torch

from junqi.models.policy import Inputs


def gae(values, terminal, gamma=1.0, lam=0.95):
    adv = [0.0] * len(values)
    carry, future = 0.0, 0.0
    for t in reversed(range(len(values))):
        reward = terminal if t == len(values) - 1 else 0.0
        delta = reward + gamma * future - values[t]
        carry = delta + gamma * lam * carry
        adv[t], future = carry, values[t]
    return adv


@dataclass
class Rollout:
    inputs: Inputs
    selected: torch.Tensor
    old_logp: torch.Tensor
    old_value: torch.Tensor
    advantages: torch.Tensor


def loss_terms(logits, actions, old_logp, adv, clip):
    logp = logits.log_softmax(dim=1)
    chosen = logp.gather(1, actions[:, None]).squeeze(1)
    log_ratio = chosen - old_logp
    ratio = log_ratio.exp()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    entropy = -(logp.exp() * logp.masked_fill(~logp.isfinite(), 0)).sum(1)
    return -surrogate, entropy, ratio - 1 - log_ratio, chosen


def update(actor, critic, opt, batch: Rollout, cfg, audit_indices=()):
    x, a, old, values, raw = (
        batch.inputs,
        batch.selected,
        batch.old_logp,
        batch.old_value,
        batch.advantages,
    )
    n = len(a)
    target = raw + values
    mean, std = raw.mean(), raw.std(unbiased=False).clamp_min(1e-8)
    adv = (raw - mean) / std
    audit = {i: [] for i in audit_indices}
    totals = np.zeros(4)
    updates = 0
    size = cfg["minibatch"]
    clip = cfg["clip"]
    with torch.no_grad():
        log_before = torch.cat(
            [
                actor(x.select(s)).log_softmax(1).gather(1, a[s, None])[:, 0]
                for s in (slice(k, k + size) for k in range(0, n, size))
            ]
        )
        ratio_error = float(((log_before - old).exp() - 1).abs().max())
    if ratio_error > 1e-4:
        raise RuntimeError(f"policy or inputs changed during sampling: {ratio_error}")
    for epoch in range(cfg["epochs"]):
        epoch_kl = 0.0
        for indices in torch.randperm(n, device=a.device).split(size):
            piece = x.select(indices)
            losses, entropy, kl, logp = loss_terms(
                actor(piece), a[indices], old[indices], adv[indices], clip
            )
            value_error = (critic(piece) - target[indices]).square()
            loss = (losses - cfg["entropy"] * entropy + 0.5 * value_error).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            updates += 1
            stats = torch.stack([v.detach().sum() for v in (losses, entropy, kl, value_error)])
            totals += stats.cpu().numpy()
            epoch_kl += float(stats[2])
            for j, i in enumerate(indices.tolist()):
                if i in audit:
                    audit[i].append(
                        dict(
                            epoch=epoch + 1,
                            batch=updates,
                            size=len(indices),
                            logp=float(logp[j].detach()),
                            loss=float(losses[j].detach()),
                        )
                    )
        if epoch_kl / n > cfg["target_kl"]:
            break
    metrics = dict(
        zip(("policy_loss", "entropy", "kl", "value_mse"), (totals / (n * (epoch + 1))).tolist())
    )
    metrics.update(
        epochs=epoch + 1, ratio_error=ratio_error, mean_adv=float(mean), std_adv=float(std)
    )
    with torch.no_grad():
        for i, trace in audit.items():
            after = actor(x.select([i])).softmax(1)[0, a[i]]
            audit[i] = dict(
                normalized=float(adv[i]),
                updates=trace,
                after=float(after),
                before=float(log_before[i].exp()),
            )
    return metrics, audit
