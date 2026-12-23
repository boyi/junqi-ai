# 014 行动轨迹与连续进攻

[013](TACTIC-013.md) 首次报警后很快丢旗的 82 局中，76 局有同一枚敌子连续推进。第 261004 组第 28 局，[回归测试](../tests/test_tracks.py)验证第 31 手军长从 33 到 30 拦截，保留旗前营长。

014 在 012 上训练单层四头 Transformer，按敌子原位汇总所有可见行动和交战，校正军衔预测。没有叠加 013 的旗雷校准。每个候选在四份假设布阵上检查同一敌子进入最后三排、攻入旗旁再夺旗的路线，枚举防守方全部应对。危险样本比例乘 7 后从对数权重扣除，不作为禁着依据。可能漏掉绕路和多子配合。

## 训练和复测

先按 README 生成 8,192 局训练棋谱。再加 2,048 局挪雷阵，每个文件每 16 局留一局验证，随机起点每九手取样。训练 53,783 个局面，验证 3,615 个，按未确定存活棋子的负对数似然选轮次。未使用真人记录。

```sh
sh scripts/build.sh
d=experiments/014
python -m junqi.training.displaced --out "$d/games.jsonl"
python -m junqi.training.tracks --games experiments/005-data/games.jsonl "$d/games.jsonl" --out "$d/fit"
python -m junqi.duel --agent-a "$d/fit/defended.pt" --agent-b junqi/web/joint.json --split test --red screen --black screen --games 128 --seed 281001 --out "$d/main/screen"
python -m scripts.audit_raids "$d"/main/*/replay.jsonl
python -m scripts.score_tracks "$d"/main/*/replay.jsonl --models junqi/web/coverage.json "$d/fit/control.pt" "$d/fit/history.pt"
```

沿用 013 的阵型顺序与配对方法。种子从下表起点加 1 至 6，挪雷阵按 013 方法加 7。重采样种子加 222。胜 1 分，和半分。

| 对手 | 起点 | 局数 | 得分率 | 95% 区间 |
| --- | ---: | ---: | ---: | --- |
| 013 | 281000 | 768 | 54.75% | 52.02%–57.49% |
| 同权重关闭连续进攻检查 | 282000 | 384 | 53.52% | 51.30%–55.86% |
| 013 挪雷阵 | 283000 | 256 | 56.64% | 51.56%–61.72% |
| 012 红方固定 screen | 284000 | 384 | 56.38% | 52.47%–60.29% |

`control.pt` 去掉新增轨迹，`history.pt` 保留轨迹，`defended.pt` 另启用防守。主测试赛后用真值发现另有选择的突破从 328 次降至 100 次，军官撞雷从 169 次增至 232 次。不能外推真人胜率。

[015 实验](TACTIC-015.md)从这些撞雷局面出发，比较根据交战结果估计终局得分和直接降低损兵风险的效果。
