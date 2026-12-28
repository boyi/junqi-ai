# TACTIC-046 雷阵推断实验

沿用 [045](TACTIC-045.md) 的搜索和守旗检查。只有旧策略准备让师长、军长或司令攻入后两排的未动暗子，且公开战况已排除两座大本营的完整三雷护旗阵时，才重新搜索一次。跳过大本营、已知身份、紧急防守和连续 24 手未交战的局面。

从 168 种军旗与三雷组合中剔除无法凑齐全军的方案，阵亡棋子仍占名额。模型根据旧网络概率、位置及曾可走动、可吃子却留在原位的机会给组合打分。只把旗雷边际概率用于重搜，可移动身份保留条件比例。阵型类别和裁判真值不进入决策。

用 16,384 局自博弈训练，4,096 局验证，按双方布局及镜像分区。排除完整护旗阵后，5,289 个目标的布雷概率均方误差从 0.369 降至 0.208，去掉时间特征后为 0.227。复盘 045 对 044 的 102 个触发局面，当前手大子撞雷从 53 次降至 10 次。每盘只改第一处分歧，73 盘净增 2 分。

分散雷阵对 045 换边 384 局，189 胜 4 和 191 负，得分率 49.74%。常规 256 局 50.20%，网站 128 局 50%，合计 365 胜 37 和 366 负。保留线上 045，暂无真人优势证据。

## 复测

先准备 045 权重。

```bash
w=junqi/web
m=$w/tactic045.pt
d=experiments
python -m scripts.posterior_games "$m" $d/data
python -m scripts.posterior_examples "$m" $d/data $d/rows
python -m scripts.fit_posterior $d/rows $d/p.json
python -m scripts.build_verified "$w/tactic016.pt" $d/candidate.pt --committed --material "$w/exchange037.json" --counter 1 --extend --advantage "$w/advantage045.json" --replies "$w/replies045.json" --posterior $d/p.json
python -m scripts.safe_pairs $d/candidate.pt $d/scatter --other "$m" --blocks 12 --seed 563601 --scattered
python -m scripts.counter_pairs $d/candidate.pt "$m" $d/scatter
```

常规改为 8 批、种子 561601，移除 `--scattered`。网站为 4 批、种子 562601，改用 `--mixed`。各用独立目录。
