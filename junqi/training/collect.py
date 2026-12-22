from collections import Counter

import torch

from junqi.algorithms.ppo import Rollout, gae
from junqi.envs import probe
from junqi.envs.game import TRAIN_LAYOUTS, deal, rotate
from junqi.models.policy import encode
from junqi.training.games import Table, draw_opponent, play


@torch.no_grad()
def questions(cfg, actor, critic, rng, start):
    n, device = cfg["rollout"], cfg["device"]
    cases = [q for q in probe.CASES for _ in range(round(probe.weight(q) * 12))]
    qs = (cases * ((n + 11) // 12))[:n]
    rng.shuffle(qs)
    x = probe.encode(qs).on(device)
    logits, values = actor(x), critic(x)
    a = torch.multinomial(logits.softmax(1), 1).flatten()
    logp = logits.log_softmax(1).gather(1, a[:, None]).flatten()
    outcomes = [q.reward(k) for q, k in zip(qs, a.tolist())]
    rewards = torch.tensor(outcomes, device=device)
    q = qs[0]
    sample = dict(
        game=start,
        player=0,
        step=1,
        history_end=len(q.events),
        history=q.events,
        features=q.features(),
        actions=["工兵", "连长"],
        selected=int(a[0]),
        probabilities=logits[0].softmax(0).tolist(),
        values=[float(values[0])],
        terminal=outcomes[0],
    )
    records = [
        dict(game=start + i, clue=q.clue, mirror=q.mirror, mine=q.mine_at_x, action=k, reward=r)
        for i, (q, k, r) in enumerate(zip(qs, a.tolist(), outcomes))
    ]
    return (
        Rollout(x, a, logp, values, rewards - values),
        {0: sample},
        records,
        dict(mean_reward=sum(outcomes) / n),
    )


def trajectories(tables, cfg):
    rows, advantages, samples = [], [], {}
    for t in tables:
        winner = t.result[0]
        for p, trace in enumerate(t.traces):
            if not trace:
                continue
            terminal = 0 if winner == 2 else (1 if winner == p else -1)
            values = [d.value for d in trace]
            adv = gae(values, terminal, cfg["gamma"], cfg["lam"])
            if t is tables[0]:
                for j, d in enumerate(trace[:3]):
                    samples[len(rows) + j] = dict(
                        game=t.game,
                        player=p,
                        step=j + 1,
                        history_end=d.ply,
                        actions=[rotate(a, p) for a in d.view.actions],
                        selected=d.index,
                        probabilities=d.probs,
                        values=values,
                        terminal=terminal,
                    )
            rows.extend(trace)
            advantages.extend(adv)
    x = encode(
        [r.view for r in rows],
        cfg["kind"] == "history",
        tactical=cfg["kind"] == "tactical",
        informed=cfg["kind"] == "informed",
    ).on(cfg["device"])
    a, logp, values, adv = [
        torch.tensor(z, device=cfg["device"])
        for z in (
            [r.index for r in rows],
            [r.logp for r in rows],
            [r.value for r in rows],
            advantages,
        )
    ]
    return Rollout(x, a, logp, values, adv), samples


def collect(cfg, actors, critic, rng, start):
    if cfg["kind"] == "probe":
        return questions(cfg, actors["current"], critic, rng, start)
    tables, count = [], 0
    opponents = Counter()
    while count < cfg["rollout"]:
        group = []
        for i in range(start + len(tables), start + len(tables) + cfg["tables"]):
            enemy = cfg["opponent"]
            if enemy == "pool":
                enemy = draw_opponent(rng, list(actors)[1:])
            opponents[enemy] += 1
            players = ("current", enemy) if i % 2 else (enemy, "current")
            mix = cfg.get("layout_weights")
            layouts = rng.choices(TRAIN_LAYOUTS, weights=mix, k=2) if mix else ()
            group.append(Table(i, deal(rng, "train", *layouts), ((i - 1) // 2) % 2, players))
        play(group, actors, rng, cfg["device"], critic, sample=True)
        count += sum(len(trace) for t in group for trace in t.traces)
        tables.extend(group)
    batch, samples = trajectories(tables, cfg)
    results = Counter(t.result[1] for t in tables)
    lengths = [len(t.events) for t in tables]
    returns = [
        0 if t.result[0] == 2 else (1 if p == t.result[0] else -1)
        for t in tables
        for p in (0, 1)
        if t.traces[p]
    ]
    return (
        batch,
        samples,
        [t.record() for t in tables],
        dict(
            opponents=opponents,
            outcomes=results,
            max_plies=max(lengths),
            mean_plies=sum(lengths) / len(lengths),
            terminal_signals=sum(map(abs, returns)),
            mean_reward=sum(returns) / len(returns),
        ),
    )
