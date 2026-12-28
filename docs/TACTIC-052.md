# TACTIC 052 后排暗子与布阵推断

051 的换边复盘中，大子撞雷且工兵当时也可到达的情况有 18 次。对全部 46 个符合行动前条件的局面无差别换工兵，续弈合计少半分。赛后确认目标是地雷，本身不足以证明这手棋在当时可以避免。

## 证据和分布

保留军旗和三雷的 168 种候选组合。对每种布阵先用公开约束及全军人数做匹配，阵亡棋子仍然占名额。对方后两排的十枚原始棋子分别编码。静态版使用仍可能的等级、是否移动以及是否还在棋盘上。完整版从己方初始布阵和公开记录逐步重建占位，假设未动的后排棋子是普通军官，统计它曾有机会移动、攻击我方小子、大子或炸弹而没有行动的次数。对手的沉默只改变概率，不能排除一个身份。

先对十枚棋子共用一个编码器，再将整排证据组合起来。用同一网络分别站在左侧和右侧军旗的坐标系中，对每个雷位及护旗雷数量打分。经合法性过滤后统一归一化。训练数据中 0、1、2、3 枚护旗雷的先验相同。实战复查统一把三雷护旗假设的权重乘三，等价于将完整护旗的先验设为一半。这个假设适用于全部对手。布阵类别、棋谱编号和实际暗子均不送入网络。

## 搜索

只复查 051 最终打算用师长、军长或司令攻击后两排未动暗子的情况。保留强制走法、军旗防守、总部攻势和静默残局。估计雷概率至少 40% 时，依次考虑同格的小子、为工兵让出通路的行营和其他候选，保留通过原短程攻防筛查的第一项。40% 和下述得分门槛是实验参数。

按目标是否为雷分层，从联合分布系统抽取 16 套军旗和三雷位置，按库存补全其余棋子，双方模拟分别读取自己的观察。一次比较中两手共用所有假想布阵。新着若增加模拟中的立即失旗次数则放弃。分别汇总第 4、8 手的 051 估值，两个阶段均改善且平均得分增量超过 0.01 才替换。对手布阵在每次模拟中固定，不能按真实布阵选出不同首着。

## 复现

沿用 047 的 65,536 局快速自博弈训练数据和 8,192 局验证数据。双方布局连同水平镜像按桶隔离。每方最多保留三个观察时刻，分别是首次可攻击有雷位歧义的目标、首次可用大子攻击该类目标，以及首次排除完整护旗且仍可攻击这类目标。重合时只计一次。每次先冻结局面输入和可达目标，再由裁判提供整套布阵标签。

```bash
d=experiments
python -m scripts.formation_examples "$d/data" "$d/rows"
python -m scripts.fit_formation "$d/rows" "$d/formation.pt"
python -m scripts.fit_formation "$d/rows" "$d/counts.pt" --static
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/052.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --formation experiments/formation.pt
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/052S.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --formation experiments/counts.pt
python -m scripts.formation_probe "$d/051.pt" "$d/formation.pt" "$d/counts.pt" "$d"/{web,six,free,scatter}/*.jsonl
python -m pytest tests/test_formation.py tests/test_posterior.py tests/test_leaf.py
```

构建命令需要 051 的原始模型组件，估计误差用已有的完整换边棋谱评估。训练选择验证集完整布阵交叉熵最小的一轮。静态对照 052S 保留同样的后续搜索。模型权重未安装时，相关实战走法断言会跳过，其余测试仍可执行。

`scripts.formation_twins.swap_mine` 只供裁判使用。在同一公开前缀下，它尝试只对调一枚雷和一枚活动棋子的初始位置，保持军旗不动。若存在这种布阵，比较模型在两套真实布阵中的走法分布，并分别走到终局。选择对调对象时不读取后续结果。该实验仅检验改着是否依赖一次幸运猜测，不能从精选案例推断真人胜率。
