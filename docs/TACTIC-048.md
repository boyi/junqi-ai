# 048　开局猜子与反吃

045 和 [047](TACTIC-047.md) 完整搜索，取前 24 手。训练 512 盘，选轮 128 盘，布局及镜像分区隔离。根据己阵、公开走棋和合法攻击修正身份概率，用全军库存约束分布。裁判真值只生成标签。048 复核 047 的前两名，交换评估和两批终局估分都支持才改着。048R 额外用两版估计各抽 128 套相容暗阵。如果改着使大子存活后可被炸弹反吃的概率在两批中都上升，就保留原着。

## 换边测试

每盘交换模型和先手共四局。按布局分组、整盘重抽 10,000 次。

|比较|胜和负|得分率及 95% 区间|
|---|---|---|
|048 对 047|179 / 30 / 175|50.52%（47.79% 至 53.13%）|
|048R 对 048|92 / 8 / 92|50%（47.40% 至 52.60%）|

048R 在 28 对首次分歧中把大子下一手遭炸从 12 次降至 0 次。前 24 手共 78 次降至 69 次，直接损失大子从 109 次升至 114 次。固定双方后续策略，只改分歧一手，两种续下方式分别净少 0.5 分和持平。未验证对人优势。

## 复测

准备原权重并使用空输出路径。按下列命令构建 048，另将输出改为 `048R.pt` 并追加 `--protect-contact` 构建保护版。

```bash
w=junqi/web
d=experiments
python -m scripts.contact_games $w/tactic045.pt $d/047.pt $d/positions
python -m scripts.fit_contact $d/positions $w/tactic045.pt $d/contact.pt
python -m scripts.build_verified "$w/tactic016.pt" experiments/048.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt
python -m pytest tests/test_contact.py -q
python -m scripts.safe_pairs $d/048.pt $d/scatter --other $d/047.pt --blocks 4 --seed 583601 --scattered
python -m scripts.counter_pairs $d/048.pt $d/047.pt $d/scatter
python -m scripts.mobility_audit $d/scatter
```

网站布局用 `web`、582601 和 `--mixed`，常规布局用 `six`、581601 并移除 `--scattered`。
保护版对 048 使用独立棋盘，三组种子各加 3000，批次减至 2。
