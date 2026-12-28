# TACTIC 053　同一对手的连续对局

052 对后排暗子使用统一的三雷护旗先验。其 512 局换边赛的分析发现，051 的 421 次合格大子进攻中，网站阵型 126 个目标只有 6 枚雷，模型预计 29.6 枚。分散雷阵 127 个目标有 74 枚，预计 46.6 枚。合起来的误差掩盖了两个方向的偏差。

## 两种证据

单局模型从当前可见信息估计军旗和三枚地雷的联合分布。052 只编码后两排。053 把观察扩展到全部 25 枚对手棋子，包括阵亡者。每枚棋子输入公开约束允许的身份、存活、是否行动、移动与吃子次数、相对起点的位移。后排另有未利用的移动与进攻机会。两侧军旗共用镜像对称的网络。仍通过全军库存匹配排除不可能的布阵。

学习仍用 047 的 65,536 局训练和 8,192 局验证，按单方布阵及水平镜像隔离。保留 052 的可进攻时刻，并给每方增加一次终局观察。终局时只用原有的己方布阵与公开事件，不读赛后对手亮子。先冻结输入，再由训练程序提供标签。训练 344,877 个观察，验证 43,169 个。按完整布局交叉熵选择 12 轮中的最优轮。共 28,654 个参数。可进攻目标的雷概率均方误差为 0.20946，052 为 0.20971。这个单局差距很小。

连续交手时，每局结束后仅更新一次布雷习惯的分布。假设对手采用三雷护旗的概率为 θ，其余三种护旗雷数等权。训练中 0、1、2、3 枚护旗雷分别等概率，因此从观察得到的完整护旗概率 q 对应的近似似然比为 3q/(1−q)。把每个候选 θ 的权重乘以 3θq + (1−θ)(1−q) 后归一化。采用 25 个等间隔中点，以均匀分布开始。每局更新后混入 1/8 的初始分布，允许临时变阵。这是实验假设，无法预知对手何时换阵。

下一局在每次检验大子攻后排时，先估计本局联合分布，再把其中完整护旗的假设乘以 3p/(1−p) 后归一化，p 为此前交手后 θ 的期望。首局 p 为 0.5。整局不再修改 p，避免重复计入同一局的线索。其余候选、16 套假想布阵、4 手和 8 手的比较及防守条件沿用 052。

## 接口

`Player` 仍可单独使用，默认没有跨局记录。要在本地明确的同一对手系列赛中使用适应功能，每个独立对手使用一个 `SeriesPlayer`。调用方应只在该局已经结束时传入一次最终公开记录。切换对手应重置。对象只在内存保留概率权重，无棋谱、账户或设备标识。网页真人评估与该接口分开，本实验没有自动关联真人对局。

```python
from junqi.agents.inference import SeriesPlayer

player = SeriesPlayer("experiments/053.pt")
# own 是只有己方棋子的 60 格初始布阵，使用绝对坐标。
# 每次决策只给此前的公开事件。
move = player.choose(own, side, first, events_so_far)
# 终局后由裁判提供公开事件序列。
player.finish_game(own, side, first, completed_events)
# 遇到另一位对手时清空。
player.reset()
```

## 训练与复测

需要 051 的模型组件和 047 的原始自博弈数据。以项目根目录为工作目录，依赖见 pyproject.toml。可选权重不在代码仓库中。

```bash
python -m scripts.army_examples experiments/data experiments/rows --workers 8
python -m scripts.fit_formation experiments/rows experiments/army.pt --army --seed 71235
w=junqi/web;python -m scripts.build_verified "$w/tactic016.pt" experiments/053.pt --committed --material "$w/exchange037.json" --counter 1 --extend --replies "$w/replies045.json" --advantage "$w/advantage045.json" --posterior "$w/posterior046.json" --outcome experiments/outcome.pt --contact experiments/contact.pt --cover experiments/cover.pt --stable --leaf experiments/leaf.pt --army experiments/army.pt
python -m scripts.habit_series experiments/053.pt experiments/052.pt experiments/primary --workers 8
python -m scripts.habit_series experiments/053.pt experiments/053.pt experiments/control --workers 5 --rounds 1 --seed 724301
python -m scripts.habit_audit experiments/053.pt experiments/052.pt experiments/primary/*/*.jsonl
python -m scripts.habit_audit experiments/053.pt experiments/053.pt experiments/control/*/*.jsonl
python -m scripts.habit_probe experiments/052.pt experiments/053.pt experiments/primary/*/*.jsonl
python -m pytest tests/test_habits.py tests/test_formation.py
```

每个系列含 8 张独立棋盘，每盘换边及先手共下四局。四条轨道各有一份独立的记忆，每条轨道每张棋盘只见一次，每四张棋盘轮遍执棋方与先手。每个系列从首局开始，无预热。主赛对手 052，对照赛对手为从不更新习惯的 053。两种中途换阵系列在第 5 局互换网站与分散雷阵。模型看不到系列类型、棋盘种子或对手代码。比赛结果应以整个系列为重抽单位。同一系列内的观察存在相关性，不能当作独立试验。

`habit_audit` 核实每条轨道的先验、每局一次决策及所有首次分歧，并检查漏防和确定的战术损失。裁判还尝试为每局找到与全部公开事件相符的不同初始布阵，检查此前的暗子对下一局有无影响。`habit_probe` 在双方可进攻的相同目标上依次输出 052、单局 053、连续 053 的概率。复盘时比较不同走法的结果不能替代对真人棋力的验证。


## 单独测量换阵影响

`python -m scripts.habit_shift experiments/053.pt /path/to/052/experiments/s` 用 052 与 052S 的归档棋谱，按原顺序与交换前四局的顺序配对。每个目标在两种顺序下各出现一次，当前局的预测输入和真值一致。四列分别为无记忆、053 的习惯分布、在两种极端风格之间转移的模型以及只看上一局的估计。第三列假设每局有 1/8 的切换概率。所有估计均看不到对手实际换阵的时间。

在后半程 573 个目标上，保持原风格时四列的地雷均方误差分别为 0.19694、0.17933、0.17834、0.17955，中途换阵时分别为 0.19694、0.20259、0.20419、0.21476。仅用最近一局可以更快转向，但在换阵后的第一局偏差很大。该压力测试复用相同棋谱，比较预测而不改动对局。

## 机器比赛与异常复核

在上面的种子下，主赛 16 个系列，连续 053 对 052 得 240 胜、36 和、236 负，得分率 50.39%。在 256 对同先手换边比赛中仅 30 对走法不同。以完整系列为单位有放回重抽 30,000 次，得分率的 95% 区间为 49.71% 到 51.17%。052 与 053 的大子撞雷次数分别为 160 与 158，其中已有工兵当手能到的情况为 24 与 17。把所有 2,381 个候选目标固定后，052、单局 053、连续 053 的雷概率均方误差依次为 0.20124、0.20105、0.18432。换阵后的 244 个目标上分别为 0.21796、0.21496、0.22913。

对照赛 8 个系列，连续 053 对单局 053 得 121 胜、16 和、119 负。128 对同先手的换边比赛只有 4 对出现不同着法，只有 1 对改变得分。两项比赛都缺乏稳定胜率优势的证据。

在 768 局测试中，每盘复核一次中局决策和所有首次分歧。裁判在所有 768 局终局都能找出另一套相容的对手初始布阵，其中 655 局可以改变雷位。保持全部公开记录和终局不变，重建的记忆完全相同。

`tests/series_tactics.json` 只含四个分歧前的单方输入、此前的概率权重和选招。使用 `python -m pytest tests/test_series_tactics.py` 可复核以下情况。原始筛查警报仍保留。

- 对照赛自由布阵第 3 局第 64 手的炸弹吃工兵，及分散雷阵第 20 局第 45 手的排长被吃，都是仅剩的三轮防守选择。后者需要查看第三轮才能解释，较短的跟防检查仍会报未决。
- 对照赛第二组分散雷阵第 16 局第 137 手，旅长往返最终和棋，另外十手在当前对手的续弈下均在四手内输掉。三轮检查未能证明往返一定保和。
- 主赛第一组分散雷阵第 4 局第 87 手出现两步丢旗警报。所有合法走法都能被三轮内攻破，局部警报给出的另一手更早输棋。

防守方知道自己的军旗和棋子身份，进攻方未必能凭自己的观察找到强攻线。炸弹和排长两例均存在对当前机器应手反而能赢的替代着，无法直接据此认定应放弃防守。上述检查没有证明全局无漏洞或对真人占优。
