import argparse
import copy
import json
from pathlib import Path
import random
import resource
import time

import torch
import yaml

from junqi.algorithms.ppo import update
from junqi.envs.probe import evaluate
from junqi.models.policy import networks
from junqi.training.collect import collect
from junqi.training.storage import append, records, save, version


def report(out, cfg, metrics, actor):
    evaluation = {"decisions": metrics["decisions"], "kind": cfg["kind"]}
    lines = [
        f"# {out.name}",
        "",
        f"有效决策 {metrics['decisions']}，更新 {metrics['iteration']} 轮。",
        f"本轮首次更新前最大概率比偏差 {metrics['ratio_error']:.3g}。",
    ]
    if cfg["kind"] == "probe":
        scores = evaluate(actor, cfg["device"])
        evaluation.update(scores)
        lines += [
            "",
            "|线索|最优动作|平均正确概率或收益|",
            "|---|---|---:|",
            f"|X 移动过|连长|{scores['x_correct']:.3%}|",
            f"|Y 移动过|工兵|{scores['y_correct']:.3%}|",
            f"|都未移动|等价|{scores['none_return']}|",
            "",
            f"交换真相的概率差 {scores['hidden_delta']:.3g}。"
            f"三组期望 {scores['expected']:.6f}，上限 2/3。"
            f"去历史期望 {scores['no_history']:.3g}，上限 0。",
        ]
        sample = next(records(out / "samples.jsonl"))
        lines += [
            "",
            "## 首条真实样本",
            "",
            f"选择{sample['actions'][sample['selected']]}。终奖 {sample['terminal']}，"
            f"旧估值 {sample['old_value']:.8f}，两者相减得到优势 {sample['advantage']:.8f}。",
            f"旧 log p 为 {sample['old_logp']:.8f}，标准化优势为 {sample['normalized']:.8f}。",
            "概率比为 exp(本批 log p − 旧 log p)。策略损失取未裁剪与裁剪后两项的较小值再取负。",
            "",
            "|批次|本批 log p|策略损失|对批均值的贡献|",
            "|---|---:|---:|---:|",
        ]
        for row in sample["updates"]:
            lines.append(
                f"|{row['batch']}|{row['logp']:.8f}|{row['loss']:.8f}|"
                f"{row['loss'] / row['size']:.8f}|"
            )
        lines += [
            "",
            f"整轮更新前后所选动作的概率为 {sample['before']:.6f} → {sample['after']:.6f}。",
        ]
    else:
        lines += [
            "",
            f"本轮平均局长 {metrics['mean_plies']:.1f} 手，"
            f"每秒 {metrics['decisions_per_sec']:.1f} 次有效决策。",
            "此处只统计训练采样。使用 junqi.duel 在独立阵库换边评估棋力。",
        ]
    lines += [
        "",
        f"核查首条样本可运行 `python -m junqi.inspect_sample --experiment {out} "
        "--game 1 --player 0 --step 1`。",
    ]
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2))
    (out / "report.md").write_text("\n".join(lines) + "\n")


def train(cfg, out, resume=False):
    torch.set_num_threads(1)
    out = Path(out)
    if not resume and out.exists() and any(out.iterdir()):
        raise ValueError("experiment exists, choose a new --out or use --resume")
    if (
        min(cfg[k] for k in ("rollout", "decisions", "epochs", "minibatch")) <= 0
        or cfg.get("tables", 1) <= 0
    ):
        raise ValueError("positive training sizes required")
    if cfg["kind"] != "probe" and cfg["opponent"] not in ("pool", "random", "current", "rule"):
        raise ValueError("unknown opponent")
    if cfg.get("opponent") == "pool" and cfg["snapshot"] <= 0:
        raise ValueError("snapshot interval must be positive")
    out.mkdir(parents=True, exist_ok=True)
    (out / "versions").mkdir(exist_ok=True)
    device = cfg["device"]
    rng = random.Random(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    actor, critic = [m.to(device) for m in networks(cfg["kind"])]
    actors = {"current": actor}
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg["lr"])
    count = games = iteration = 0
    streams = ["replay.jsonl", "samples.jsonl", "metrics.jsonl"]
    if resume:
        ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
        if ck["config"] | {"decisions": cfg["decisions"]} != cfg:
            raise ValueError("only the decision budget may change on resume")
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        for name, state in ck["pool"].items():
            actors[name] = copy.deepcopy(actor).eval()
            actors[name].load_state_dict(state)
        rng.setstate(ck["random"])
        torch.set_rng_state(ck["torch"])
        if device == "mps":
            torch.mps.set_rng_state(ck["mps"])
        count, games, iteration = ck["counters"]
        for name, size in ck["sizes"].items():
            if (out / name).stat().st_size < size:
                raise ValueError("incomplete log")
            with (out / name).open("r+b") as f:
                f.truncate(size)
    code = version()
    (out / "config.yaml").write_text(yaml.safe_dump(cfg | {"code": code}))
    while count < cfg["decisions"]:
        start = time.monotonic()
        payload = dict(kind=cfg["kind"], actor=actor.state_dict())
        save(out / "versions" / f"{iteration}.pt", payload)
        batch, samples, records, stats = collect(cfg, actors, critic, rng, games + 1)
        elapsed_sample = time.monotonic() - start
        metrics, changes = update(actor, critic, opt, batch, cfg, samples)
        n = len(batch.selected)
        count, games = count + n, games + len(records)
        for i, row in samples.items():
            row.update(
                version=iteration,
                old_logp=float(batch.old_logp[i]),
                old_value=float(batch.old_value[i]),
                advantage=float(batch.advantages[i]),
                **changes[i],
            )
        for record in records:
            record["version"] = iteration
        iteration += 1
        if cfg.get("opponent") == "pool":
            freq = cfg["snapshot"]
            if count // freq > (count - n) // freq:
                actors[f"v{iteration}"] = copy.deepcopy(actor).eval().requires_grad_(False)
        elapsed = time.monotonic() - start
        metrics.update(
            stats,
            iteration=iteration,
            code=code,
            decisions=count,
            games=games,
            batch_size=n,
            seconds=elapsed,
            sampling_seconds=elapsed_sample,
            decisions_per_sec=n / elapsed,
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        append(out / streams[0], records)
        append(out / streams[1], samples.values())
        append(out / streams[2], [metrics])
        save(out / "actor.pt", dict(kind=cfg["kind"], actor=actor.state_dict()))
        save(
            out / "checkpoint.pt",
            dict(
                config=cfg,
                counters=(count, games, iteration),
                actor=actor.state_dict(),
                critic=critic.state_dict(),
                opt=opt.state_dict(),
                random=rng.getstate(),
                torch=torch.get_rng_state(),
                mps=torch.mps.get_rng_state() if device == "mps" else None,
                pool={k: v.state_dict() for k, v in actors.items() if k != "current"},
                sizes={s: (out / s).stat().st_size for s in streams},
            ),
        )
        report(out, cfg, metrics, actor)
        print(
            f"round={iteration} decisions={count} games={games} "
            f"reward={stats['mean_reward']:.3f} kl={metrics['kl']:.5f} "
            f"decisions/s={n / elapsed:.0f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--decisions", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    cfg.pop("code", None)
    for k in ("device", "decisions", "seed"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    train(cfg, args.out, args.resume)


if __name__ == "__main__":
    main()
