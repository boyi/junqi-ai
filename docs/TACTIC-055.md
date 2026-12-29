# TACTIC 055　同一暗子该派谁去碰

[054](TACTIC-054.md) 的 41 个旧局面里，大子和工兵都能碰到同一枚后排暗子。问题有两层。第一层是该处有多大概率是雷，第二层是两种结果分别值得付出多少代价。前者沿用 053 的整阵分布，后者用同阵双分支的终局结果学习。三个版本都仅作实验，保留线上 051 自愿挑战。

## 构造训练样本

从 047 的 65,536 局训练谱和 8,192 局验证谱出发，先核对双方半盘及镜像的分桶。训练用 0 至 7，验证用 8，所有换边测试只用 9。每方只收到己方布阵和公开事件，逐手重建视图。选择对方后两排、非大本营、未移动且未现明的目标，要求营长至司令与工兵都能打到。每方对同一目标和同一级别取第一次机会。多名工兵同达时按己方视角的起点序号取最小值。选点时不看该手实战走法、结果或敌方身份。

同一前缀、同一阵型，一条分支用军官，另一条用工兵。之后双方都用冻结的 054H 基础策略网络，关闭树搜索，各自从自己的可见信息选分数最高的合法着，一直走到终局。胜 1，和 0.5，负 0。记工兵分支得分减军官分支得分为 Δ。原始样本分别有 33,221 和 4,104 对。剔除紧急回防、已有强制走法、连续平静手数达到 24、目标雷身份已确定或已排除的局面后，保留 28,988 和 3,628 对。

两路回归共用 16 个隐藏单元，输入 26 个公开或己方特征，包括剩余工兵、军官等级、走铁路是否暴露工兵、可能的回吃点、靠近军旗的概率。训练时裁判只把实际是否有雷用于选择计算平方误差的输出。决策时始终同时预测两项，用公开推断的雷概率 p 混合。

```text
预计改着收益 = (1 − p) × Δ非雷 + p × Δ有雷
```

训练与验证沿用 047 的布雷分布。实战用 053 的对手先验，本次换边赛每盘冷启动。只复核 054H 唯一首选的师长、军长或司令进攻。不干预确定的夺旗、终局胜着和四步内有证明的胜法。两着都须通过原有安全筛选，保留一至三层的守旗证明。055 要求收益严格大于 0.05。055P 只去掉这 0.05 的余量，仍要求收益严格为正，网络权重相同。

## 验证集

限定师长及以上的 1,773 对。表中“多得分”是对每对局面都选大子的累计增量。同一盘可以贡献多个局面，不能把每行的得分当成独立对局的胜率。

| 回归方式 | Δ 均方误差 | 收益 > 0 时派工兵 | 多得分 | 收益 > 0.05 时派工兵 | 多得分 |
|---|---:|---:|---:|---:|---:|
| 只按雷概率混合两组训练均值 | 0.26009 | 1,219 | 132 | 570 | 81 |
| 把概率作为输入直接回归 | 0.25909 | 1,337 | 145.5 | 636 | 90 |
| 分开学习再加权 | 0.25861 | 1,526 | 149.5 | 709 | 114 |

总派工兵多得 151.5 分，超过三种回归在零门槛下的成绩。误差较低不等于选择更好。这里选点没有要求 054H 搜索已经决定派大子，实战的剩余机会更少。

## 同阵换边

每张棋盘固定双方布阵，交换模型执色与先手共四局。常规六类、网站布局、分散雷阵、自由布局各占四分之一。055 的 128 张棋盘不重复 045 至 054 的 1,944 张，055P 和 055R 各再用 64 张独立棋盘，去重同时考虑换边及左右镜像。

| 候选及对手 | 胜 | 和 | 负 | 得分率 | 首次分歧数 |
|---|---:|---:|---:|---:|---:|
| 055 对 054H 主赛 | 118 | 20 | 118 | 50.00% | 0 |
| 055 对 054H 复测 | 122 | 10 | 124 | 49.61% | 2 |
| 055 对 054H 合计 | 240 | 30 | 242 | 49.80% | 2 |
| 055P 对 054H | 116 | 22 | 118 | 49.61% | 4 |
| 055R 对 055 | 127 | 2 | 127 | 50.00% | 5 |

055 的 128 张棋盘中只有一张改变了总得分。以整张棋盘作单位双侧符号翻转检验，p 值为 1。不能从这次结果推断 055 更强，也不能据此认定两版等效。

原 512 局在 055 的行棋路径上只有 30 次通过安全筛选的机会，其中 11 个目标为雷，模型合计预计 8.67 个。回放其他门槛时，一旦与原谱决策不同就从分歧处按各自策略重新下到终局。按收益正值、按雷概率至少四成，分别都是 240 胜 30 和 242 负。总派工兵为 241 胜 30 和 241 负。这三项复用相同起点，不计入独立测试。正收益策略主赛挽回两局，合并复测后相对 055 恰好三局转胜、三局转负。

055R 对 055 有 5 处首次分歧。完整对局五处都同分，大子撞雷由 68 次降到 65 次。把分歧后的策略固定为 055，只允许一次进营以及可选的下一回合接力，原阵反而少得 1 分，换雷后多得 2 分。五例中两例确实改派工兵。单看进营是否避雷，会忽略攻旗速度和后续应手。没有足够依据替换线上版本。

四批共 1,024 局，每局抽一个中盘决策，在至少两套与公开前缀相容的阵型上比对完整动作分布。11 处首次分歧另复核双方决策和后续结果。在候选方 41,309 次决策中，没有检出三层守旗检查能证明要输、同时存在同深度保证守住的漏救，也未检出错过明确夺旗或炸小子的告警。该检查有深度限制，不能据此宣称没有漏洞。

52 次空走送子告警中，39 次为救旗且同等防守证明下也要暴露棋子，12 次所有走法均有三层内败证。剩余 1 次在 055R 分散雷阵第 1 批第 3 局第 36 手，四个有守旗证明的候选中，唯一未标记为暴露的走法是工兵直接撞已确定的军长。逐一替换，四条路线以相同后续策略均负。另有 12 次往返、3 次两步露旗告警，复核时均只剩一手未证败或全部走法已证败。

## 复盘

41 张旧谱决策中，055 对原谱提议建议改派工兵 6 次，5 次遇雷。沿用原先双方固定 053 的续弈，原阵合计增加 2 分，交换一枚雷和一枚非雷棋子后增加 1 分。054H 本来就有 5 次不同提议。在同样派大子的 36 例中，055 真正新增改着 2 次，原阵增加 1 分，调雷后持平。它们用于发现问题，不作新赛成绩。

055 复测的分散雷阵第 0 批第 24 局，第 23 手，目标 B5 的雷概率约 50.1%。司令直接进攻能赢，工兵探路碰到连长，后续司令又在 B4 撞雷而负。调换暗雷，保持此前的走法、交战结果和军旗位置不变，恰好变成司令输、工兵赢。另一处首次分歧在自由布局第 0 批第 12 局，两着原阵与调雷后都输。

在复测分散雷阵这盘，换另一名工兵也未能挽回。真正有用的时点在第 27 手，B5 的司令挡住了 G4 工兵的铁路。司令可以先去 C4 行营，让出 B5。按相同的对方应手，如果第 29 手仍让司令攻击 B4，原阵依旧输。如果改派 G4 工兵攻击 B4，原阵胜，对调 B4 暗雷后也胜。

在原 512 局每张棋盘取第一处合格的司令进攻，找到 10 例。比较直接进攻、只进营、进营后检查工兵接力，固定其他决策都用 055。三种方法原阵分别得 7、7、9 分，换雷后分别得 6、7、7 分。排除发现问题的这例后，后者仍比直接进攻多 1 分。原阵只有 3 例实际继续改派工兵，也有原本能赢、进营反而输的局面。

055R 把这个配合接入独立开关。仅当司令原本要攻击可能有雷的暗子、工兵当下到不了、进营能让出铁路且司令仍能接应，才考虑改着。下一回合从己方布阵和公开历史重建前一回合的 055 决策。只有当时确实会进营让路、本轮仍想用同一司令攻击原目标、工兵可达并通过最新战术检查，才让工兵先探。计划不依赖跨局缓存。该接力是单独的策略实验，不要求收益回归为正。重新启动 055R，从第 27 手前只给己方布阵和公开走法，它在两种阵型下自主完成接力并获胜。

在 055 对 054H 的两处分歧用 053 的后验分布按目标是否为雷和是否三雷护旗分层，各层 12 个假想阵，两着使用完全相同的暗阵，双方后续均用 054H 搜索。B5 一例 36 个样本，按各层概率加权的工兵收益为 +0.455，模拟标准误 0.070。自由布局一例 24 个样本，收益 +0.551，标准误 0.095。两处都支持派工兵，实际原阵合计却少得 1 分。标准误只描述假想分布内的抽样波动，不能涵盖分布偏差。两例也不足以判断后验是否系统失准。

## 从训练策略转到搜索时，收益方向会不会变

在 045 至 052 的 1,432 张旧棋盘上，按四局换边组扫描实战大子进攻。每张棋盘取第一处 054H 冷启动也选同一手且工兵通过筛选的局面，得到 320 例。这是有条件的旧谱诊断。先固定同一公开前缀、同一真实阵型、两种候选动作，再分别用快速网络和 054H 完整搜索续弈。每种策略在两条分支中都控制双方。

| 原阵 | 例数 | 快速网络下工兵相对大子总分差 | 完整搜索下总分差 |
|---|---:|---:|---:|
| 目标为雷 | 99 | +14 | +12.5 |
| 目标非雷 | 221 | −42 | −12.5 |
| 全部 | 320 | −28 | 0 |

两套策略都判出分差的 49 例中，21 例方向相反。差异主要出在非雷，这批样本上完整搜索下的工兵损失较小。在这批 054H 已经选大子的机会中，模型合计预计 88.94 个雷，实际 99 个。055 选择改着 29 次，完整搜索续弈合计少得 1.5 分。055P 会改 137 次，多得 5.5 分，按棋盘重抽 10,000 次，折算到每百个局面的增量 95% 区间约为 −1.88 至 +5.31 分。对调暗雷后两版分别多得 3 和 23.5 分，调换后的有雷占比也从 99/320 变为 221/320，不能当作第二批独立实战。

训练时直接增加快策略局数，仍然会拟合快策略下的回报。后续优先给搜索实际会选的攻击局面补全双方搜索续弈的成对标签，单列有雷、非雷两类验证集，保留随机抽取的未改着作对照。上述 320 例只用于诊断，不进入训练或当作真人证据。

## 复现

准备 [054H](TACTIC-054.md) 和其依赖的权重，以及 [047](TACTIC-047.md) 的自博弈数据。实验权重和对局单独保存。所有命令在项目根目录执行，输出目录需为新目录。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=experiments
python -m scripts.contest_examples "$d/054H.pt" "$d/data" "$d/paired" --workers 7
python -m scripts.contest_features "$d/054H.pt" "$d/data" "$d/paired" "$d/inputs" --workers 7
python -m scripts.fit_contest "$d/inputs" "$d/contest.pt" --seed 75523
w=junqi/web
python -m scripts.build_verified "$w/tactic016.pt" experiments/055.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --keep-mobile --contest experiments/contest.pt
python -m scripts.build_verified "$w/tactic016.pt" experiments/055P.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --keep-mobile --contest experiments/contest.pt --positive
python -m scripts.build_verified "$w/tactic016.pt" experiments/055R.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt --keep-mobile --contest experiments/contest.pt --camp-route
python -m scripts.conditional_pairs "$d/055.pt" "$d/054H.pt" "$d/primary" --blocks 2 --workers 8 --seed 781601
python -m scripts.conditional_pairs "$d/055.pt" "$d/054H.pt" "$d/control" --blocks 2 --workers 4 --seed 791601
python -m scripts.conditional_pairs "$d/055P.pt" "$d/054H.pt" "$d/positive" --blocks 2 --workers 8 --seed 801601
python -m scripts.conditional_pairs "$d/055R.pt" "$d/055.pt" "$d/route" --blocks 2 --workers 8 --seed 811601
for run in primary control positive; do
    model=055
    if [ "$run" = positive ]; then model=055P; fi
    python -m scripts.contest_replay "$d/054H.pt" "$d/$model.pt" "$d/$run"/*/*.jsonl > "$d/$run-forks.jsonl"
    python -m scripts.counter_pairs "$d/$model.pt" "$d/054H.pt" "$d/$run"/*
    python -m scripts.mobility_audit "$d/$run"/*
done
python -m scripts.contest_sensitivity "$d/054H.pt" "$d/055.pt" "$d/primary"/*/*.jsonl "$d/control"/*/*.jsonl > "$d/thresholds.jsonl"
python -m scripts.contest_probe "$d/054H.pt" "$d/control"/*/*.jsonl --search --workers 2
python -m scripts.contest_probe "$d/054H.pt" "$d/control"/*/*.jsonl --repeats 48
python -m scripts.contest_route "$d/055.pt" "$d/primary"/*/*.jsonl "$d/control"/*/*.jsonl
python -m scripts.contest_route "$d/055.pt" "$d/route"/*/*.jsonl --challenger "$d/055R.pt"
python -m scripts.counter_pairs "$d/055R.pt" "$d/055.pt" "$d/route"/*
python -m scripts.mobility_audit "$d/route"/*
python -m pytest -q tests/test_contest.py
```

对旧换边谱用 `scripts.contest_replay` 加 `--archive`。仅处理机器自博弈的四局换边组。每个决策都从该方可见的前缀重建，检查另两套相容暗阵的完整分布。反事实分支从裁判复原的原阵或合法换雷阵运行。双方从下一手起都用 054H，逐手核对公开事件与终局计分。对调暗雷是压力测试，不按真实对手的自然布雷频率计分。真人挑战单独按模型、权重和代码版本统计，未把机器棋谱当成真人证据。
