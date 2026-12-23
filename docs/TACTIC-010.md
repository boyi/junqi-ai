# TACTIC-010

010 沿用 [009](TACTIC-009.md) 的残局判断、004 的走棋网络和 006 的局面估值。暗子识别网络从原第 9 轮换成第 17 轮。这是固定的模型。线上人机棋谱不参与训练。

## 为什么要调整排雷

[一局对 6 级电脑的前 24 手](../tests/test_clearance.py)中，敌旗在 A2，B3 的师长挡住了工兵通往 B2 的铁路。新网络估计 B2 是地雷的概率约 95%。直接换网络后，搜索却优先让工兵试探 B1，该格的地雷估计只有 8%。原因是 008 给退营让路的加权取决于师长原先攻 B2 的分数。模型越确定 B2 是雷，师长进攻的分数可能越低。

010 在敌旗位置确定、旗前一格的地雷估计至少 80% 时，调高工兵直接排雷或退营让路的权重，再由搜索比较。新规则只考虑既有筛选后没有发现己旗风险的方案，遇到紧急攻防或即将判和时不启用。该例现在选 B3 退 C4，镜像选 C2。对手若不阻断路线，工兵可以排雷。仍不能保证对手一定配合或目标一定是雷。

## 如何读评测

对手均为 008。每组固定双方布阵与先手颜色，交换策略再打一局。最高权重落子，获胜 1 分，和棋半分。每个半场布阵及其水平镜像都在测试阵库。按种子升序合并，按组重采样 5,000 次，95% 区间只反映阵型抽样的波动。裁判逐局重放，暗子真值仅用于裁判与赛后核对。

### 同类阵型

种子 210001 至 210006，双方分别同用 screen、fortress、advanced、random、screen、screen，每个种子 320 局。按 010 计分，置信区间重采样种子 210222。

|阵型|胜 / 和 / 负|得分率|95% 区间|
|---|---|---|---|
|网站布阵 screen|522 / 46 / 392|56.77%|54.32%–59.38%|
|三雷护旗 fortress|155 / 22 / 143|51.88%|47.34%–56.41%|
|强化前排 advanced|171 / 29 / 120|57.97%|53.75%–62.19%|
|随机 random|164 / 2 / 154|51.56%|47.19%–55.94%|
|合计|1,012 / 99 / 809|55.29%|53.49%–57.08%|

010 先手得分率 54.90%，后手 55.68%。62,512 次决策中，检查器标出的 802 次确定夺旗、1,021 次单威胁可救旗、155 次强制两步夺旗和 10 次其他立即取胜都没有漏走。008 可避免的末子损失为 107 次，010 为 0 次。检查器与策略共享部分规则，无法排除其他错误。

师长及以上军官撞雷从 741 次降到 378 次。其中工兵已能到达或军官有空行营可退且退开就能让工兵到达的情况，从 27 次降到 20 次。010 的这 20 次中有 19 次估计地雷概率低于 50%，另一次出现在种子 210003 第 270 局第 36 手。旗前有雷估计达 85%，但退营也有己旗风险，搜索仍选司令进攻。后续工兵排雷，师长夺旗胜出。按公开历史和身份网络另采样 64 套相容布阵，在每套上分别强制首手进攻 B4 或退入 C2，后续继续用 010 对 008。两条路线各胜 61 局，不能证明弃司令最优。

### 网站布阵面对不同阵型

种子 211001 至 211006，红方固定 screen，黑方分别为 random、fortress、advanced、flank、center、screen。每个种子 160 局，同阵交换策略。010 共 496 胜、58 和、406 负，得分率 54.69%，95% 区间 52.14%–57.29%，重采样种子 211222。该项双方都经历了不同阵型，不能将结果当作某个阵型的胜率。

两批共 1,440 组，布阵与先手组合没有重复。对手只使用 008，不能据此推断真人胜率。网站挑战仅在玩家每局明确勾选后参与统计。代码或权重改变后记录分开计算。

## 复测与训练

从项目根目录执行。下例复现第一组。修改阵型、种子和输出目录可复测其余组。

```sh
python -m junqi.duel --agent-a junqi/web/tactic010.pt --agent-b junqi/web/clearance.json --red screen --black screen --split test --games 320 --seed 210001 --out experiments/sample-010
python -m junqi.audit_tactics --deep experiments/sample-010
python -m junqi.audit_tactics --deep --player b experiments/sample-010
python -m junqi.human --model TACTIC-010
```

随附权重可直接加载。若需要重训，先按 [README](../README.md) 用冻结的 004 在训练阵库生成 8,192 局。以下命令保留验证集身份损失最低的轮次，本次是第 17 轮。CPU、库版本与线程调度可能影响重训结果。新权重仅写入实验目录。

```sh
python -m junqi.search.train --policy junqi/web/informed.pt --games experiments/005-data/games.jsonl --epochs 18 --seed 505 --out experiments/train-010
python - <<'PY'
import torch
base = torch.load("junqi/web/guarded.pt", map_location="cpu", weights_only=True)
fit = torch.load("experiments/train-010/actor.pt", map_location="cpu", weights_only=True)
base.update(kind="endgame", ranks=fit["ranks"], ranks_epoch=fit["ranks_epoch"], flag_route=True)
torch.save(base, "experiments/train-010/tactic010.pt")
PY
```
