# 012 搜索覆盖实验

012 使用 [010](TACTIC-010.md) 的全部网络权重和 [011](TACTIC-011.md) 的两手防守筛查。它没有使用 011 的实验排序网络。策略输入仍然只有己方布阵与公开事件。

原搜索只对权重达到最高值 8% 的前三名进行模拟。012 先将走棋网络的概率开平方，缩小首选与备选的差距。然后按原强度执行吃子、救旗、排雷与残局筛查，保留被屏蔽走法的零权重。

只剩一个候选时直接走。否则抽取四份符合公开事件的完整敌阵，所有候选共享抽样。裁判模拟首着后，终局直接计分，其余用局面网络批量估值。选出前三名，再在同样的四份布阵上各模拟至第四手或终局，只有这三着参与最后选择。模拟双方按各自可见信息决策。抽样布阵与真值可能相差很大。

首轮排序按原权重乘以 `exp(1.3 × 一手均分)`，深入比较再乘以 `exp(7 × 四手均分)`。实现中减掉公共偏移量再归一化。系数 1.3 参考 011 的分支终奖数据。按文件顺序从零计数，每 16 组取前 4 组，另保留整局验证集，两着有一着被防守筛查排除就跳过。在 6,231 组训练样本上用走法间的对数权重差、一手和四手估值差无截距拟合终局得分差。两个估值系数约 0.057 和 0.307，按已有深搜尺度 7 换算。此比例只作经验参考，样本来自冻结的 004 续弈，不能代表各种对手。

## 复测

在仓库根目录的 Python 环境中运行，输出目录须为空。下例为第一组。

```sh
python -m junqi.duel --agent-a junqi/web/coverage.json --agent-b junqi/web/tactic010.pt --split test --games 192 --seed 241001 --red screen --black screen --out experiments/run-012
python -m junqi.audit_tactics --deep experiments/run-012
python -m junqi.audit_tactics --deep --player b experiments/run-012
python -m junqi.human --model TACTIC-012
```

主对照种子为 241001 至 241006，黑方依次用 screen、fortress、advanced、random、flank、center。前四组红方用与黑方相同的阵型，后两组红方用 screen。每组固定布阵和先手颜色，交换策略再下一局。按种子顺序合并，按组重采样 5,000 次，种子 241222。

为了分开比较搜索和调平权重的作用，另用下面的命令创建同样启用调平与防守筛查、保留原搜索方式的对照。把对手换为该文件，种子改为 242001 至 242006，每个种子 96 局，重采样种子 242222。

```sh
python - <<'PY'
import torch
base = torch.load("junqi/web/tactic010.pt", weights_only=True, map_location="cpu")
base.update(intercept=True, temper=True)
torch.save(base, "experiments/control-012.pt")
PY
```

人机评估只统计自愿参加、代码和权重相符的对局。机器间的成绩不能当作真人胜率。
