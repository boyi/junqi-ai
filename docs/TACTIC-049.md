# 049　大子反吃与进攻收益

在 [048](TACTIC-048.md) 后复核前 24 手。先假设大子存活，用占位计算炸弹通路。模型分别估计存活率和存活后有炸弹可以反吃的概率，乘积为联合风险。训练标签由裁判生成，输入仅取自当前棋手视角。

从 64 套相容布阵按风险重采样，所有候选共用同一批布阵。降低反炸风险、提高交换收益、不新增样本内的即时夺旗危险，并通过两批续弈估分才改着。保留避雷复搜和已知攻防。

## 复测

准备 048 的原始权重。用空目录运行下列命令。

```bash
d=experiments
python -m scripts.contact_games junqi/web/tactic045.pt $d/048.pt $d/positions --seed 592010 --train 1024 --valid 192
python -m scripts.fit_cover $d/positions $d/048.pt $d/cover.pt
```

沿用 048 构建命令，输出改为 `experiments/049.pt`，追加 `--cover experiments/cover.pt`。与 048 换边，每组 3 批。常规、网站、分散雷阵和独立随机布阵种子依次为 591601 至 594601，步长 1000。对应无选项、`--mixed`、`--scattered`、`--free`。

```bash
python -m scripts.safe_pairs $d/049.pt $d/free --other $d/048.pt --blocks 3 --seed 594601 --free
python -m scripts.counter_pairs $d/049.pt $d/048.pt $d/free
```
