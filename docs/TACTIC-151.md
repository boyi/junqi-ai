# 151 · 哪些子值得救

[问题 #326](https://github.com/boyi/junqi-ai/issues/326) 接续 [150](TACTIC-150.md)。[先下三道题](http://51.79.229.74:8080/junqi/151.html) · [挑战线上 140](http://51.79.229.74:8080/junqi/duel-140.html)

**和棋估值改善了，主方案在新阵没有增分。** 通过复盘第 96 局设计的补充方案能挽回这一局，但仍会因抽样改变选择。保留 140。下列实验为机器比赛，无法据此判断真人胜率。

## 学习目标

- 140 对带搜索的 061，取 1,088 局全程搜索对局。在行动方落子后、对手行动前，己方剩余可移动兵种不超过七枚（排除大本营）且尚未终局时取样。双方分别只读自己的半阵和公开前缀。每个样本在换座后核对棋盘、历史和无交战计数。每个局面等权，所以长局会贡献更多样本。
- [模型](../junqi/models/quiet_outcome.py)沿用 133 项子力、威胁和旗位特征，另加 20 项连续不交战时长、往返和棋子分布特征。每种网络训练四次，平均输出概率。普通网络预测负、和、胜。细分网络将和棋拆为本段连续 70 手无交战直接走和、以后还有交战再走和。只有标签计算能读余下手数。74,316 个样本依次为 30,124 负、7,805 直接和、10,567 再交战后和、25,820 胜。
- 采用 150 的第一次保子候选，保留强制防守与后续承诺。直接版比较两手走完后的己方观察。搜索版在同一套相容暗阵上走两条线，分叉后再搜两手或四手，双方各依自己的信息决策，最后用己方视角估值。已终局则取实际结果。12 阵平均胜率加一半和率，保子比原着高出 0.03 才改走。主方案固定为细分网络搜四手。
- 训练、历史、新阵各含 816、912、96 种半阵，含镜像检查跨区隔离。每个决策从首尾两套抽样局面换掉敌方布阵，重新核对候选与整批抽样。每条推演用对侧裁判核对逐手走法和估值输入。新阵 32 组，每组两种己阵各执先后手。从开局各坐一边重下，另清缓存倒序推演，换边不重复计分。

## 结果

基线 140 在历史 1,216 局为 588 胜 106 和 522 负，新阵 128 局为 61 胜 7 和 60 负。分别有 126、6 个决策点。表中为相对 140 的累计分差。Brier 是所有决策点上两条路线的三分类概率平方误差之和的均值，越小越好。

| 方法 | 历史分差 | 新阵分差 | 历史 Brier | 新阵 Brier |
| --- | ---: | ---: | ---: | ---: |
| 150 搜四手再走先验 | +4 | +1 | 0.671 | 0.402 |
| 普通直接估值 | +3.5 | +1 | 0.427 | 0.162 |
| 普通搜两手 | +3 | 0 | 0.432 | 0.268 |
| 普通搜四手 | +2 | 0 | 0.415 | 0.267 |
| 细分直接估值 | −1.5 | 0 | 0.421 | 0.285 |
| 细分搜两手 | +0.5 | 0 | 0.428 | 0.363 |
| **细分搜四手** | **+1.5** | **0** | **0.409** | **0.387** |

主方案历史改走 26 局，5 局提高、3 局下降。得分率增加 0.123 个百分点，按四局一组重抽一万次的 95% 区间为 −0.206 至 +0.452。新阵改走两局都未改变得分。仅第 96 局两条路线得分不同。所有区间未作多重比较校正。

历史 252 条实际路线有 73 和。150 的推演合计预期 0.92 和，主方案为 74.54 和。但两手分差的均方误差仍有 0.1046，恒猜同分为 0.1012。单独检验 150 特选的 72 条换阵线，前五手均与全程搜索一致。52 条和棋中主方案命中 37 条，漏判 15 条，另误报 14 条。合计预期 39.22 和，150 为零。不能从这些特选难例估计总体表现。

## 什么时候继续下到终局

以下为看过结果后制定的探索方案。普通网络搜两手作初选。在旗位已能确定时，若原着出动的棋子能再走不超过三手沿空路夺旗，而保子后任一己方棋子都需要更多手数，保留原着。这个静态距离固定其他棋子，不能保证挡得住反击。曾试过把可能吃掉最后一枚守子的路线也算在内，并允许原着路线改用别的棋子。历史区触发从 10 次增加到 53 次，普通两手的增分反而从 3 降到 0.5。

在余下局面中，若至少 6 套暗阵预见刚走的子立即被吃或互兑，改用 150 的两条完整模拟线比较得分。否则维持普通两手。这个组合历史上改走 22 次，4 局提高、0 局下降，净增 3 分。新阵改走 4 次，净增 1 分。后者由参与设计的第 96 局贡献，不能当作独立验证。

- 新阵第 96 局第 92 手，营长 C2 → B1，9 阵预计被吃。主方案给保子估计仅 +0.017，错过翻盘。补充方案走 C2 → D2，19 手后夺旗。
- 140b 第 52 局第 74 手，10 阵预计连长在 G3 被吃，继续推演仍选择牺牲连长，工兵最终从 B2 夺旗。
- 150 第 158 局保留 K1 → D1 的夺旗路线。148 第 39 局同样保留进攻却漏掉了 E1 → E2 的守和机会。

四个抽样种子 15001 至 15004 分别重算。上轮 15 个决策里，150 有 9 个选择反转，主方案有 5 个，补充方案有 3 个。补充方案第 86 局仍有三批把和棋走成负棋。在本轮 6 个决策中，主方案四批得分差均为零，补充方案依次为 +1、0、+1、+1。重复抽样不增加实战样本数。

## 复现

先按 [150](TACTIC-150.md#复现) 准备引擎、权重与历史文件。使用新的输出目录和文件名。在仓库根目录执行。模型与完整阵型只在本地生成。

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_quiet_outcome.py tests/test_paired_reserve.py
cat base150.jsonl ctrl150.jsonl > past
cat pairs150.jsonl new150.jsonl > pairs151
cat labels150.jsonl new-labels150.jsonl > labels151
cat draws150.jsonl new-draws150.jsonl > prior151
python -m scripts.outcome_train past model151
python -m scripts.outcome_games fresh alternatives
python -m scripts.outcome_search past pairs151 model151 held
python -m scripts.outcome_search fresh alternatives model151 forecasts --part fresh --cold
python -m scripts.paired_reserve_draws fresh alternatives legacy
python -m scripts.outcome_verify fresh alternatives model151 verified
python -m scripts.outcome_verify fresh alternatives model151 short --short
python -m scripts.outcome_verify fresh alternatives model151 contact --contact
python -m scripts.outcome_report past labels151 held prior151 --fresh fresh alternatives forecasts legacy verified --short short
python -m scripts.outcome_tempo history past labels151 held prior151
python -m scripts.outcome_tempo fresh fresh alternatives forecasts legacy --contact contact
python -m scripts.outcome_probe model151 --source past --part history
python -m scripts.outcome_probe model151 --source fresh --part fresh
python -m scripts.outcome_endings past pairs151 prior151 deep150.jsonl model151
python -m scripts.outcome_seeds 150 labels151 held more150 --generate past pairs151 model151
python -m scripts.outcome_seeds 151 alternatives forecasts more151 --generate fresh alternatives model151
python -m scripts.outcome_contact 150 past pairs151 labels151 model151
python -m scripts.outcome_contact 151 fresh alternatives alternatives model151
python -m scripts.outcome_study past pairs151 fresh alternatives 151.html
```
