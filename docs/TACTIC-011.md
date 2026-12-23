# 011 走法排序实验

[010](TACTIC-010.md) 最多搜索三个候选。复盘 136 个丢旗局面，赛后用原布阵枚举发现 64 个能避开紧接着的两手夺旗，其中 8 个的解围着全被过滤，49 个在搜索前落选。这个统计依赖赛后真值，不能用作训练样本。

实验保留 010 的暗子识别和局面估值。防守对照组在所有相容交战结果下都会放任敌子突破旗口时，若有其他未被排除的选择，就剔除这步棋。筛查没报警也可能输。

学习组在此基础上借鉴 [Ataraxos 的走棋网络](https://arxiv.org/pdf/2511.07312)，用两层 Transformer 编码 60 格，起点与终点向量的点积和风险特征共同调整搜索前排序。训练监督来自同一局面的两条路线，固定首着后由 004 按各自视角下完。拟合两着的终局得分差，辅助预测两者平均得分。每组只用一种布阵，结果受续弈策略影响。这里没有重训布阵和暗子网络。

先按 README 生成 8,192 局 004 自博弈。以下命令从仓库根目录运行，输出路径须未使用。

```sh
python -m junqi.training.branches --games experiments/005-data/games.jsonl --workers 6 --out experiments/011/pairs.jsonl
python -m junqi.training.rerank --games experiments/005-data/games.jsonl --pairs experiments/011/pairs.jsonl --out experiments/011/fit
python -m junqi.duel --agent-a experiments/011/fit/actor.pt --agent-b junqi/web/intercept.json --split test --seed 221001 --games 128 --red screen --black screen --out experiments/011/duel
python -m junqi.audit_tactics --deep experiments/011/duel
```

`intercept.json` 只启用防守筛查。将任一方换为 `junqi/web/tactic010.pt` 可对比原版。实验不改变网站默认模型。
