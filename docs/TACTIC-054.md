# TACTIC 054　把雷概率和攻防收益分开估计

053 在一组旧谱中预测地雷更准，但在首处分歧固定后续棋手时，换一个同样符合公开历史的雷位就可能让战果反转。本轮冻结 051 的价值网络和 053 的布阵网络，只改变大子攻后排时怎样比较两种走法。这个实验不需要新训练的数据或任何人机对局。

## 计算方法

1. 从己方布阵和公开历史恢复行动前的观察。沿用 051 的搜索结果和 053 的替代着生成、防守、抢旗与强制战术检查。只处理师长、军长或司令准备攻击后排非大本营、未移动、有多种可能身份且其中包括雷的棋子。若最高分并列则不改着。
2. 053 只在目标有雷的概率至少为 40% 时用 16 个假想阵检查。054 对所有合格目标复核。把军旗和三雷的合法联合布局按目标是否有雷、军旗三入口是否全有雷分层。每个有概率质量的层独立抽 12 套全军布阵。每套都匹配军衔库存，包含已经阵亡的棋子。各层独立使用由观察、批次编号及分层编号生成的随机流。改变一层的总权重不应改变层内样本。
3. 同一个假想阵同时用于两手候选。两方按各自视角续弈。第 4 手和第 8 手读取冻结的 051 局面估值，已经结束则取实际得分。仅模拟裁判与估值器使用假想阵的全局状态。实战对手的暗子身份不能进入决策。严禁对每个阵单独选最佳着再平均。
4. 每个样本先取替代着相对原着的得分差，再取两种深度的平均值。各层均值按后验质量加权。令层内两种深度的平均差的样本标准差为 s，样本数为 n，归一化质量为 w，则总体标准误为各层 (w·s)²/n 之和的平方根。这样保留同一局面下两种走法、两个深度之间的相关性。标准误只反映抽样波动，不能衡量价值网络的偏差。
5. 将目标为雷的赔率分别乘以 0.5、1、2，保留有雷与无雷两侧各自的条件分布。若某一侧不可能，仍保持零质量。三种混合下都要通过四个条件，即不会提高估计的被突袭风险，第 4 手收益为正，第 8 手收益为正，平均收益同时高于 1 个百分点和一个标准误。固定条件分布后，风险和两种收益都随雷概率线性变化，标准误是仿射向量的范数，具有凸性。因此端点通过也覆盖区间内的概率。赔率范围属于人为设定的敏感性检查，不代表真实概率的置信区间。
6. 054C 是在观察 054 复测的抽样波动后新增的候选。若第一个批次建议改着，用独立随机流再做两次，任何一批不通过就保留 051 的决定，早停节省计算。保留原着仍可能出错。三批都采用同一个后验和同一套网络，不能视为独立的棋力证据。

原有模型文件不启用新逻辑。需要 053 的组件。构建方法见 [053 说明](TACTIC-053.md)。

```bash
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/054.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --conditional
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/054C.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --conditional --confirm-rear
python -m pytest -q tests/test_conditional.py tests/test_series_tactics.py
```

## 复现换边及固定后续复盘

```bash
python -m scripts.conditional_pairs experiments/054.pt experiments/053.pt experiments/primary --seed 731601 --blocks 4 --workers 8
python -m scripts.conditional_pairs experiments/054.pt experiments/053.pt experiments/control --seed 741601 --blocks 2 --workers 5
python -m scripts.conditional_pairs experiments/054C.pt experiments/053.pt experiments/confirm --seed 751601 --blocks 2 --workers 5
for name in primary control confirm
do
    model=054
    if [ "$name" = confirm ]; then model=054C; fi
    python -m scripts.counter_pairs "experiments/$model.pt" experiments/053.pt experiments/"$name"/*
    python -m scripts.mobility_audit experiments/"$name"/*
    python -m scripts.conditional_replay experiments/051.pt experiments/053.pt "experiments/$model.pt" experiments/"$name"/*/*.jsonl > "$name-forks.jsonl"
done
```

每次都从无交手记忆开始。每张棋盘固定双方的布阵，各模型轮流执两边、轮流先手。每批含 8 张棋盘，包括 32 局。四种布阵组使用独立种子。按整张棋盘重采样，胜记 1，和记 0.5。模型交换后从头到尾相同的比赛也计入总分。单着复盘另有两个对照。

* 固定后续棋手。对同一先手的两局取第一处分歧，只改变那一手，再由 053 分执两边直至终局。
* 对调暗雷。决策分布冻结后，由裁判尝试对调目标与附近一枚相反雷状态的棋子，重演此前所有走子、战斗及亮旗事件，确保棋手的观察和完整行动分布都不变，再做一次固定后续复盘。没有兼容交换则不强行生成。选取顺序不使用战果。这个干预检验敏感性，不代表真实布阵的抽样分布。

重复抽样使用 `python -m scripts.conditional_probe experiments/051.pt experiments/054.pt views.json --repeats 6`。输入为 JSON 列表，每项的 `v` 只含观察者视角的己方 30 格初始布阵 `own`、先手 `first` 和此前事件 `events`。测试集只保存可见前缀。分歧筛选发生在第一次抽样之后，对分歧局面额外抽样的复现率不能推广到所有局面。

## 两个容易误判的战术警报

* 主赛常规阵第一批第 23 局第 70 手，营长撞已知地雷。公开信息搜索在 61 种走法中只找到这一种四步夺旗起手。它腾出铁路端点，工兵抵达后排，排雷后夺旗。
* 同批第 30 局第 78 手，工兵退营仍会丢旗。公开防守搜索发现全部 32 种着法都挡不住对方在两次行动内取胜。逐手固定后续策略复演，3 种两手后输，29 种四手后输。需要从更早的走法查找机会。

两例已固化为单方可见数据。可避免的强制失利、局部的材料警报与胜负应分开统计。以上实验仅使用机器对局。


## 独立对照 054H

丢旗局向前回溯到第 72 手时，AI 已能排除左侧大本营有军旗，仍让连长吃进大本营，之后不能再动。分别从第 70、72、74 手开始，穷举当手的 20、18、12 个合法选择，后续仍由原模型对战，结果全部落败。它们只说明冻结策略下单改这一步没能挽回，无法证明此前整局必输。

筛查主赛前两批各组共 256 局，加上独立复测 256 局，在 054 的选择中发现 22 次进入明确非旗的敌方大本营，其中 9 次使用司令。054H 单独基于 053，保留原来的雷概率门槛和 16 套抽样。只在最终唯一首选要进入不可能有军旗的敌方大本营时复核。真旗、尚可藏旗、确定胜着、强制应对、临近静默和棋和无合格替代着的情况不动。按现有防守搜索逐层检查到敌方第三次行动。原着能证明守住时，替代着也要证明守住。其余情况下排除可证明失败的着法。余下选择优先沿用现有搜索分数，同分按原始网络先验选择。

22 个旧局面上，053 全部重现原着，054H 全部改着。此数据是发现问题的样本，只能验证行为变化。另用 64 张新棋盘独立对照。

```bash
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/054H.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --keep-mobile
python -m scripts.conditional_pairs experiments/054H.pt experiments/053.pt experiments/mobile --seed 761601 --blocks 2 --workers 4
python -m scripts.conditional_replay experiments/051.pt experiments/053.pt experiments/054H.pt experiments/mobile/*/*.jsonl > mobile-forks.jsonl
python -m pytest -q tests/test_headquarters.py
```

## 重抽验证

在此前 052 换边赛的 421 个公开前缀中，410 个有替代着。每个局面形成 6 批抽样。053 和 054 比较第 1、4 批，054C 比较前 3 批与后 3 批分别一致通过的结果。三种策略两次决定不一致的局面分别为 24、44、14 个。两轮都选择替代着的局面分别为 19、25、10 个。054C 比 054 少变动，也更少采用替代着。其独立换边结果为 120 胜、14 和、122 负。不能从这批结果推导棋力提高。

054 主赛 241 胜、26 和、245 负，独立复测 122 胜、17 和、117 负。合计 363 胜、43 和、362 负，得分率 50.07%。复测产生的 19 个决策分歧中，改用 31 个另外的抽样种子后，有 7 个局面的 054 原决定未在过半数的重复中出现。这 7 处贡献了复测的全部 2.5 分净收益。单个种子上的胜利可能不稳定。没有用这批机器成绩决定替换真人对手。
