# TACTIC-047 从终局学习局面价值

沿用 [045](TACTIC-045.md) 的守旗与搜索。若大子准备进攻后两排的疑似雷，允许 [046](TACTIC-046.md) 在完整雷阵仍有可能时也提案。没有不同提案时比较原搜索前两名。保留紧急回防、连续救援与明确吃司令等限制。

两着共用一批 8 套符合公开记录及库存的假想暗阵。每方只看自己的观察来应招，走到第 4、8 手评估假想棋盘，已终局则用确切得分。换一批再算，两批平均分差都为正、各批被立即夺旗的比例均未增加才换着。

双方共享网络，交换视角的两个输出相减。用 65,536 局快策略自博弈训练，8,192 局异布局验证，每局最多取 12 个局面。验证集均方误差从 0.1877 降到 0.1752。用旧的 768 局换边赛回测，双方模型共用相容暗阵，2,670 个局面从 0.2096 降到 0.1978。成对分差微调仅用于消融。

独立的 144 张棋盘各交换模型、先手共 4 局。047 对 045 得 280 胜 40 和 256 负，得分率 52.08%。按布局组内整盘重抽的 95% 区间为 48.44% 至 55.82%。师长及以上撞雷 155 → 133 次，前十回合炸到师长及以上 234 → 204 次。保留线上 045，尚未验证真人优势。

## 复测

准备 016、045 权重和 045 应手文件，从仓库根目录运行，输出目录需留空。

```bash
w=junqi/web
m=$w/tactic045.pt
d=experiments
python -m scripts.posterior_games "$m" $d/data --batches 1024 --validation 128 --seed 570200
python -m scripts.fit_outcome $d/data "$m" $d/outcome.pt
python -m scripts.build_verified "$w/tactic016.pt" experiments/047.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt
python -m scripts.safe_pairs $d/047.pt $d/scatter --other "$m" --blocks 6 --seed 573601 --scattered
python -m scripts.counter_pairs $d/047.pt "$m" $d/scatter
python -m scripts.mobility_audit $d/scatter
```

网站布局换用 `web`、572601 和 `--mixed`，常规布局换用 `six`、571601 并移除 `--scattered`。
