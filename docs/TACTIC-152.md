# 152 · 团长离营，下一次交战会在哪发生？

[问题 #328](https://github.com/boyi/junqi-ai/issues/328) · [自己选一手再复盘](http://51.79.229.74:8080/junqi/152.html) · [与线上 140 换边下棋](http://51.79.229.74:8080/junqi/duel-140.html)

第 86 局，团长从 C4 去 D5，看起来能保住两枚可动子。它随后一路走到 F3 被吃，最后一枚排长也没守住。原来的 C4 → B3 反而能进 B2 吃子，走到和棋。用 [151](TACTIC-151.md) 的补充方案换四批暗阵，四次都选了 D5。用双方全程搜索在同样的 48 个样本上走到终局，B3 守和 20 次，D5 仅 12 次。

## 三种改法

所有实验均从 140 第一次满足条件的两枚可动子局面出发。沿用 151 的三分类网络、四个模型平均、12 套相容暗阵和同一组候选。每条模拟线的对手只用自己的观察选择应手。预测只读我方棋子与公开历史。终局由裁判按实际胜、和、负给 1、0.5、0 分。采样在比较两手之前完成。

1. **延长搜索**。保持 151 的已知军旗快速路线保护。若至少 6 阵预见刚走的子立即被吃或互兑，照旧先搜索四手再按网络先验模拟到终局。其余局面只有原先搜两手预计改走能多得 0.03 分以上，才需要进一步检查。每阵从分叉起成对推进两条线，用搜索版 061 选择后续走法，在保子一侧遵守已有防守承诺。每两手检查一次，两个分支都结束就停。否则至少搜六手，任一路线发生过交战，且每条未完路线最近两手均无交战时停，最多十二手。每对在同一深度估值，平均增益仍超过 0.03 才改走。
2. **直接估值复核**。在 151 的普通两手评估通过后，再要求同一个网络直接比较两个落子后的局面时也支持保子，分差须为正。这次估值还没看任何抽样应手。紧急分支继续以走到终局的得分为准。这种做法是在看到延长搜索的历史难例后提出的。
3. **组合**。普通分支必须同时通过以上两项检查。直接估值和延长搜索共用网络，可能有共同偏差。复盘页第三栏采用此方案。

[轻量实现](../junqi/search/rescue_check.py)单独执行第 2 种方案。若直接估值反对保子，只需判断是否进入紧急分支。逐个模拟原着后的对手应手，已有 6 次命中或 7 次未命中即可停止计数。所有 4,096 种命中组合均验证了提前停止条件。进入紧急分支时仍按原来完整的 12 套暗阵比较。

## 历史回归

共 1,472 局，含上一轮 151、151b、151c，基线 140 对搜索版 061 为 722 胜 128 和 622 负。下表保留未触发的整局。增减均相对 140，得分率差按四局一组重抽 10,000 次，未校正多重比较。历史数据参与过设计，区间只作描述。

| 方法 | 改走 | 提高 | 下降 | 累计分差 | 得分率差，百分点 | 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 151 补充方案 | 32 | 5 | 2 | +3 | +0.204 | −0.034 至 +0.476 |
| 延长搜索 | 15 | 4 | 0 | +3.5 | +0.238 | +0.034 至 +0.510 |
| 直接估值复核 | 25 | 5 | 0 | +4 | +0.272 | +0.068 至 +0.544 |
| 组合 | 13 | 4 | 0 | +3.5 | +0.238 | +0.034 至 +0.510 |

151 个决策点中，13 次保护夺旗路线，100 次初筛后保留原着，8 次进入紧急分支，30 次延长搜索。360 对模拟中，116 对停在第 6 手、66 对在第 8 手、39 对在第 10 手、139 对在第 12 手。组合相对 151 挽回两局，也错过了 149 第 23 局工兵撤到 I1 的守和机会。净增半分，得分率差的区间从 −0.068 到 +0.136 个百分点。

### 五个局面四次重抽

每格为选择保子的次数。各行的四个种子为 15001 至 15004。同一局面的多次重算只用于稳定性诊断。

| 局面 | 原着 → 保子 | 151 | 延长搜索 | 直接估值复核 | 组合 |
| --- | --- | ---: | ---: | ---: | ---: |
| 149 第 81 局 | 胜 → 和 | 3 | 1 | 0 | 0 |
| 150 第 86 局 | 和 → 负 | 4 | 3 | 0 | 0 |
| 150 第 158 局 | 胜 → 负 | 0 | 0 | 0 | 0 |
| 151 第 96 局 | 负 → 胜 | 3 | 3 | 3 | 3 |
| 151b 第 24 局 | 负 → 和 | 4 | 4 | 4 | 4 |

第 86 局的两次搜索用了同一批样本。即使加深，第二到第四批仍支持 D5。直接估值给出的分差为 −0.0246，能否决这步棋。但第 96 局直接估值为 −0.0082，若一律照此否决，就会漏掉救营长的机会。那一局四批有三批进入紧急分支并翻盘，另一批只有 5 阵预见立即被吃，仍会输。

## 验证与复现

新阵安排 32 组，每组同一敌阵配两种己阵，各执先后手。训练、历史和新阵各 816、1,104、96 个半阵，检查镜像重复。新阵从开局换物理座位，原着、保子和实际组合决策的走法与结果需一致。核对抽样首尾两阵替换真实暗阵后的观察和候选，清缓存倒序重算，并用对座裁判逐手核对模拟线。对座不重复计分。真人记录仅在原服务器上按自愿授权筛选，不能用机器棋的分数推断真人胜率。

先按 [151 的复现步骤](TACTIC-151.md#复现)准备环境和文件。历史标签使用 `labels151`，包括第三次防守。旧 `pairs151` 存的是不同后续策略，不能直接拿它的终局分数。模型、完整棋谱和全阵均在本地生成。

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_settle.py tests/test_quiet_outcome.py tests/test_paired_reserve.py
python -m scripts.horizon_games previous152 --previous
python -m scripts.horizon_archive past labels151 fresh alternatives previous152 history152
python -m scripts.horizon_eval history152 model151 decisions152
python -m scripts.horizon_report history history152 decisions152 model151
python -m scripts.horizon_fast history152 model151 quick152
python -m scripts.horizon_fast history152 model151 quick152 --check decisions152
set -- 149-81 150-86 150-158 151-96 151b-24
python -m scripts.horizon_eval history152 model151 seeds152 --repeat --cases "$@"
python -m scripts.horizon_eval history152 model151 cold152 --cold --cases "$@"
python -m scripts.horizon_verify history152 model151 replay152 --cases "$@"
python -m scripts.horizon_report repeat history152 seeds152 model151
python -m scripts.horizon_study history152 seeds152 model151 152.html
python -m scripts.horizon_games fresh152
python -m scripts.horizon_eval fresh152 model151 held152 --cold
python -m scripts.horizon_verify fresh152 model151 verified152
python -m scripts.horizon_report fresh fresh152 held152 model151 --verified verified152
python -m scripts.horizon_fast fresh152 model151 fast152
python -m scripts.horizon_fast fresh152 model151 fast152 --check held152
```
