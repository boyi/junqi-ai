# 双人暗棋 AI

5×12 双人陆战棋，双方独立秘密布阵。Rust 裁判和 PyTorch PPO 支持人机对局、自博弈训练、同阵换边评估和逐手复盘。随附约 142 KiB 的 [TACTIC-001 策略](junqi/web/tactical.pt)，在预留阵库对规则 AI 的 1,024 局中取得 681 胜、343 负。[实测报告](docs/RESULTS.md) 列出了训练前的对照和三个训练种子的结果。

## 直接对局

已建好本地环境时，在项目根目录运行以下命令。

```sh
.venv/bin/python -m junqi.dashboard
```

打开 [本机对局与复盘](http://127.0.0.1:8821/)。选择执棋颜色、先手和电脑对手，点击两枚己子可以交换位置。确认开局后点己子，再点绿色标出的目标格。金点表示暗子移动过，点击暗子可看根据布阵和公开事件推断出的可能身份。点击目标后先显示落子预览，交战由裁判确认。若网络中断，页面自动向服务器核对棋盘，不会重复提交走法。

**回看本局** 在胜负或和棋确定后出现。点击后从实际布阵开始播放，支持暂停、逐手前进后退、拖动进度条和返回终局。默认保留当时的可见信息，勾选“全知复盘”后才向服务器请求完整布阵。播放和拖动均在浏览器中完成。实时对局保存在服务进程内，刷新页面或开始新局前请先看完本局。

“棋谱复盘”读取本地 `experiments/*/replay.jsonl`。新环境可先运行下方对战命令生成棋谱。按局号、手数和执棋方查看原策略与另一模型的候选概率。只在该视角轮到行动时展示，● 表示实战选择。点开全知视角也只按当时的信息计算概率。训练样本另列优势、首个小批次的策略损失贡献和整轮更新前后的选择概率。

页面按 TACTIC-004、TACTIC-003、TACTIC-001 的顺序选择已安装的对手。仓库附带 001，下面两条训练命令分别生成 004 和 003。只想看[五盘失误样例](docs/RESULTS.md#003-的失误复盘)时，可跳过训练，直接复制棋谱。缺少原模型时仍可看实战走法，原策略概率显示为横线。

```sh
python -m junqi.train --config configs/informed_ppo.yaml --out experiments/TACTIC-004
python -m junqi.train --config configs/tactical_ppo.yaml --seed 19 --out experiments/TACTIC-003
mkdir -p experiments
cp -R examples/TACTIC-003-cases experiments/
```

刷新后打开[第 1 局第 38 手之前](http://127.0.0.1:8821/?log=TACTIC-003-cases&game=1&step=38&side=0)。链接中的 `log` 是棋谱目录名，`game` 和 `step` 从 1 开始，`side` 为 0 时看红方，为 1 时看黑方。

## 从空环境构建

使用 Python 3.11、Rust 1.89 和 Cargo。首次构建需要安装 Python 依赖和 Rust crates。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install maturin==1.11.5 torch==2.5.1 numpy==1.26.4 PyYAML==6.0.2 pytest==8.3.4
sh scripts/build.sh
cargo test --locked --manifest-path engine/Cargo.toml
python -m pytest -q
python -m junqi.benchmark.engine --games 100000
```

一直在项目根目录执行命令。以下命令使用已激活的虚拟环境。实验目录须为空，已有实验可用新名称或用 `--resume` 续训。实验大文件默认不提交。

前端测试需要 Node.js 20 与 jsdom 24。可运行 `npm install --no-save --no-package-lock jsdom@24.1.3`，然后执行 `node --test tests/dashboard.test.cjs`。运行游戏本身不需要 Node.js。用子目录提供网页时参考 [部署说明](deploy/README.md)。

## 训练与核查

```sh
python -m junqi.train --config configs/probe.yaml --out experiments/probe-demo
python -m junqi.inspect_sample --experiment probe-demo --game 1 --player 0 --step 1

python -m junqi.train --config configs/tactical_ppo.yaml --out experiments/train-demo --decisions 1024
python -m junqi.train --config configs/tactical_ppo.yaml --out experiments/train-demo --resume --decisions 100000
python -m junqi.inspect_sample --experiment train-demo --game 1 --player 0 --step 3
```

|配置|用途|
|---|---|
|`probe.yaml`|工兵与连长单步题，独立枚举最优期望，训练时只给终奖|
|`mlp_ppo.yaml`|随机对手基线。可将 opponent 改为 rule 训练对固定规则 AI|
|`self_play.yaml`|共享 MLP，当前版、历史快照和固定规则 AI 混合采样|
|`history_ppo.yaml`|因果 Transformer 编码各自可见历史，长局开销较高|
|`tactical_ppo.yaml`|随附策略的训练配置。额外使用公开的战术特征和可学习的初始权重|
|`informed_ppo.yaml`|004 使用完整可见历史推断身份，在随机、三雷护旗和强化前排三类布阵上训练|

默认 CPU、8 桌，整局收集，所以决策数会略超阈值。`--seed` 可改训练种子。`--resume` 只允许调整累计决策预算，按最后一个完整检查点恢复模型、优化器、历史池和随机数状态。每轮分执棋方回推 GAE。冻结对手的落子保留在公开历史中，只有当前策略的决策进入训练。打断采样不会记作和局。

TACTIC 系列共享策略参数，使用局部价值网络和 PPO 自博弈，接近共享参数的 IPPO。004 配置使用 24 桌。采样按双方各自的可见历史构造输入，价值网络只看己方观察。训练通过 GAE 估计优势，用新旧走法概率比计算 PPO 裁剪损失。完整棋盘只供裁判和赛后核查使用。

`actor.pt` 仅含策略，`checkpoint.pt` 用于续训，`versions/N.pt` 是第 N+1 轮采样时的策略。生效配置、源码摘要、速度和更新统计在 `config.yaml` 与 `metrics.jsonl` 中。每轮首局各受训方前三步记入 `samples.jsonl`。核查命令独立重建概率，按标量复算 GAE 与 PPO 裁剪项。完整 `replay.jsonl` 含双方布阵，不能发给实战参与者。

## 同阵换边

```sh
python -m junqi.duel --agent-a junqi/web/tactical.pt --agent-b rule --games 64 --seed 10001 --out experiments/duel-demo
python -m junqi.duel --agent-a experiments/train-demo/actor.pt --agent-b rule --games 1024 --split test --seed 20001 --out experiments/after
python -m junqi.duel --agent-a experiments/train-demo/versions/0.pt --agent-b rule --games 1024 --split test --seed 20001 --out experiments/before
python -m junqi.compare experiments/after experiments/before

python -m junqi.duel --agent-a experiments/TACTIC-004/actor.pt --agent-b experiments/TACTIC-003/actor.pt --games 4096 --split test --seed 61001 --out experiments/004-vs-003
python -m junqi.audit_tactics experiments/004-vs-003
python -m junqi.audit_tactics --player b experiments/004-vs-003
python -m junqi.benchmark.opening --layout advanced --opponent flank
python -m junqi.benchmark.opening --layout screen --opponent flank
python -m junqi.benchmark.opening --layout screen --opponent center
```

对战默认双方随机布阵。`--red fortress --black fortress` 让双方用三颗地雷封住军旗的三个入口。`--red advanced --black advanced` 进一步调整前排军衔与两翼炸弹位置。先布阵，再按最终阵型划分数据集。每组两局只交换走棋策略，布阵与先手颜色完全相同。

审计命令只用行动前的可见信息检查确定夺旗、能确定消除的单一威胁、有其他选择时仍必然单方面阵亡的进攻，以及同子连续五手往返。计数为零的项目不输出。原有 `mistakes.jsonl` 中的防守候选只表示有棋子可以攻击威胁子，不保证能拦住它。

对手可以是 `random`、`rule` 或模型路径。默认取最高概率动作，`--sample` 改为采样。每组固定两份阵型与先手颜色，两策略互换执棋颜色，下一组换先手。得分率按胜 1、和 0.5、负 0 计算。置信区间对整组重采样 5,000 次。比较命令逐局核对布阵和先手。失误候选记在 `mistakes.jsonl`，其中 ply 从 0 起，复盘页输入 ply + 1。

## 仅凭己方信息部署

```python
from junqi.agents.inference import Player
from junqi.envs.game import private_setup
from junqi._engine import Game, formation

initial = formation(21, 35)
game = Game(initial, 0)
own = private_setup(initial, 0)
player = Player("junqi/web/tactical.pt")
events = []
action = player.choose(own, 0, 0, events)
events.append(game.step(action))
```

`Player.distribution(own, side, first, events)` 返回绝对起终点到概率的映射。own 是长度 60 的己方初始布阵，只填己子正军衔，其他格为 0。红为 0、黑为 1。只传行动前已发生的公开事件，格式见 [规则与棋盘](docs/GAME_RULES.md)。模型与规则 AI 统一将自己旋转到下方，敌方未公开身份一律为暗子。代码不依赖其他棋类项目。

004 的电脑开局用 `screen` 规则独立布阵，玩家仍能自由换子。走棋使用 PPO 和确定性战术筛选，页面保留所有合法着，筛掉的走法概率为零。交战估计按剩余候选的初始数量加权，只对唯一司令、军旗等做确定性排除，未推断全盘联合分布。开局规则由人工设计，尚未训练布阵网络。
