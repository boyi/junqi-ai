# 双人暗棋 AI

5×12 双人陆战棋，双方独立秘密布阵。Rust 裁判和 PyTorch 支持人机对局、自博弈训练、同阵换边评估和逐手复盘。默认对手 [TACTIC-012](docs/TACTIC-012.md) 沿用 [010](docs/TACTIC-010.md) 的网络与 [011](docs/TACTIC-011.md) 的防守筛查。所有通过筛查的走法共用四份相容布阵，先比较走一步后的结果，再选最多三着深入搜索。参见[历史版本实测](docs/RESULTS.md)。AI 对战成绩不能直接代表真人胜率。

## 直接对局

[挑战 AI 140，换边下两局](http://51.79.229.74:8080/junqi/duel-140.html) · [28 局机器复盘](http://51.79.229.74:8080/junqi/140.html) · [140 的独立测试与败局分析](docs/TACTIC-141.md)

140 沿用 [119](http://51.79.229.74:8080/junqi/duel-119.html) 的网络。临近残局时，遇到可能绕道袭旗的工兵，它会提前调回守军，并随对手的实际走法重新选择退路。人机对局可只试玩，也可逐局自愿参加评估。真人优势仍待验证。

[和 061 下两局](http://51.79.229.74:8080/junqi/duel.html) · [逐手对照四个攻守选择](http://51.79.229.74:8080/junqi/089.html) · [089 实验记录](docs/TACTIC-089.md)

[100 暗子是司令吗？十二个局面逐手复盘](http://51.79.229.74:8080/junqi/100.html) · [司令位置估计、换边结果与守旗牺牲](docs/TACTIC-100.md)

[099 炸弹该现在用吗？八局互动复盘](http://51.79.229.74:8080/junqi/099.html) · [连吃风险、终局分差与换边结果](docs/TACTIC-099.md)

[098 连续交战复盘](http://51.79.229.74:8080/junqi/098.html) · [反吃、守铁路和兑炸弹的换边结果](docs/TACTIC-098.md)

[097 换子复盘](http://51.79.229.74:8080/junqi/097.html) · [炸弹预测、误判司令与换边结果](docs/TACTIC-097.md)

挑战首局随机分配颜色和先手，次局两者都交换，双方重新布阵。每局由本人选择是否参加评估。选择不参加也能正常下棋和回看。在线页面使用未加密的 HTTP。已安装 061 权重的本机服务也可访问 [两局挑战](http://127.0.0.1:8821/?duel=061)。其他离线实验的结果见各版说明。

已建好本地环境时，在项目根目录运行以下命令。

```sh
.venv/bin/python -m junqi.dashboard
```

打开 [本机对局与复盘](http://127.0.0.1:8821/)。选择执棋颜色、先手和电脑对手，点击两枚己子可以交换位置。确认开局后点己子，再点绿色标出的目标格。金点表示暗子移动过，点击暗子可看根据布阵和公开事件推断出的可能身份。点击目标后先显示落子预览，交战由裁判确认。若网络中断，页面自动向服务器核对棋盘，不会重复提交走法。

**回看本局** 在胜负或和棋确定后出现。点击后从实际布阵开始播放，支持暂停、逐手前进后退、拖动进度条和返回终局。默认保留当时的可见信息，勾选“全知复盘”后才向服务器请求完整布阵。播放和拖动均在浏览器中完成。实时对局保存在服务进程内，刷新页面或开始新局前请先看完本局。

“棋谱复盘”读取本地 `experiments/*/replay.jsonl`。新环境可先运行下方对战命令生成棋谱。按局号、手数和执棋方查看原策略与另一模型的候选概率。只在该视角轮到行动时展示，● 表示实战选择。点开全知视角也只按当时的信息计算概率。训练样本另列优势、首个小批次的策略损失贡献和整轮更新前后的选择概率。

可选的 [TACTIC-014](docs/TACTIC-014.md) 从公开走子轨迹估计军衔，检查同一敌子连续突袭军旗的路线。[TACTIC-016](docs/TACTIC-016.md) 在相同权重上加入机动子数量约束和残局围堵。按对应文档生成文件后按需安装，再重启服务。首页优先使用 016，其次是 014，未安装时默认使用随仓库提供的 012。

[017 守旗实验](docs/TACTIC-017.md)联合检查入侵军衔和敌旗位置，比较风险估计、换边得分与反例。独立测试未证实对 016 的优势，017 仅供离线复现。

可选的 [020 防守实验](docs/TACTIC-020.md)会重新考虑搜索中被筛掉的防守着。训练后复制 `experiments/020/fit/2002.pt` 到 `junqi/web/tactic020.pt`，重启后可从下拉框或[随机先手挑战 020](http://127.0.0.1:8821/?challenge=020) 进入。保留原首页默认对手。运行 `python -m junqi.human --model TACTIC-020` 单独统计自愿参加的对局。

[080 同一局面该选哪手进攻](docs/TACTIC-080.md)比较共享暗阵下的进攻排序和静走，并复查三雷护旗时的保和选择、工兵放弃进攻后的退路。实验版只用于离线评估。[在线挑战](http://51.79.229.74:8080/junqi/?challenge=061)仍为 061。

[079 进攻比静走能多拿几分](docs/TACTIC-079.md)在同一套暗阵上比较两种选择。[下载离线复盘页](docs/079.html)后用浏览器打开，可逐手查看[司令面对两处地雷的 16 组重下](docs/079.html#1)、[第 209 手放弃保和的败局](docs/079.html#2)和[保和错过胜局的反例](docs/079.html#3)。实验版只用于离线评估，[在线挑战](http://51.79.229.74:8080/junqi/?challenge=061)仍使用 061。

[078 争胜还是守和](docs/TACTIC-078.md)检查连续 70 手不交战判和前的决策。可比较[第 184 手的三种选择](http://51.79.229.74:8080/junqi/078.html#1)、[营长踩雷后争胜](http://51.79.229.74:8080/junqi/078.html#4)和[能证明保和的八种走法](http://51.79.229.74:8080/junqi/078.html#7)。实验版用于离线换边测试，在线对手仍是 061。

[077 棋史与雷区](docs/TACTIC-077.md)用 128 套独立交叉布阵检查猜雷和实战得分。可[逐手看 54 个案例的雷位概率](http://51.79.229.74:8080/junqi/077.html#1)，也可以比较[工兵出击还是进营](http://51.79.229.74:8080/junqi/077-end.html#1)和[营长攻旗](http://51.79.229.74:8080/junqi/077-end.html#2)。077 对 061 的 512 局得分率为 49.22%，线上保留 061。

[076 重抽假想敌阵](docs/TACTIC-076.md)可以先看棋史，自己选一步，再比较[师长进攻还是回防](http://51.79.229.74:8080/junqi/076.html#2)和[司令提前夺旗](http://51.79.229.74:8080/junqi/076.html#4)。练习不记录答案。如想参加真人评估，可在 [061 在线对局](http://51.79.229.74:8080/junqi/?challenge=061) 开局前自愿勾选，建议两局交换先手。

[075 首手估值](docs/TACTIC-075.md)对同一局面比较只换一步和更换整局模型的结果。[074 夺旗与回防](docs/TACTIC-074.md)检验何时值得冒险进攻旗旁的暗子。

[073 退路与守旗](docs/TACTIC-073.md)可比较[司令进营后丢旗](http://51.79.229.74:8080/junqi/073.html#1)、[工兵提前回防](http://51.79.229.74:8080/junqi/073.html#2)和[排长抢占 D3](http://51.79.229.74:8080/junqi/073.html#9)。两次修正各在开发盘挽回一局和棋。另抽 32 套新阵，073T 对 061 的 128 局得分率为 50.39%，尚无稳定优势。线上保留 061。

[072 最后一枚机动子](docs/TACTIC-072.md)可对照[旅长封路](http://51.79.229.74:8080/junqi/072.html#7)、[同一棋史的两种退路](http://51.79.229.74:8080/junqi/072.html#5)和[工兵何时该回防](http://51.79.229.74:8080/junqi/072.html#10)。对阵 061 的 768 局中多守和 3 局，得分率 50.20%。保留在线 061。

[071 提前回防](docs/TACTIC-071.md)可比较[排长封住铁路](http://51.79.229.74:8080/junqi/071.html#1)、[连长九次回防](http://51.79.229.74:8080/junqi/071.html#2)和[只差三手的和棋](http://51.79.229.74:8080/junqi/071-end.html#2)。也可保持棋史不变，[把对方团长换成工兵](http://51.79.229.74:8080/junqi/071-rail.html#1)。071V 对 061 的首轮得分率为 51.04%，另取 256 套新阵复验为 49.71%。保留在线 061。

[070 炸弹出动时机](docs/TACTIC-070.md)提供 [129 组对照复盘](http://51.79.229.74:8080/junqi/070.html#1)。可换一套暗阵观察[提前等一手和临阵撤回](http://51.79.229.74:8080/junqi/070.html#2)的差异，也可比较[工兵引出司令](http://51.79.229.74:8080/junqi/070.html#7)和[只换到旅长](http://51.79.229.74:8080/junqi/070.html#8)的代价。另有[守旗转折复盘](http://51.79.229.74:8080/junqi/070-flag.html#2)，可以尝试把旅长提前调回。2,304 局新盘和 640 局旧盘回测均未证实稳定优势，线上保留 061。

[069 远端反击与牺牲防守](docs/TACTIC-069.md)可在[第 1 组](http://51.79.229.74:8080/junqi/069.html#1)切换 64 套相容布阵，查看营长退让后另一头的反击。也可试选[旅长的落点](http://51.79.229.74:8080/junqi/069.html#2)，再比较同一布阵交换先手后的[工兵失分](http://51.79.229.74:8080/junqi/069.html#13)和[工兵救局](http://51.79.229.74:8080/junqi/069.html#14)。四组对照共 3,072 局，线上仍为 061。

[068 如何选应手](docs/TACTIC-068.md)在相同推演次数下，比较[铁路反吃](http://51.79.229.74:8080/junqi/068.html#1)、[连续暂缓](http://51.79.229.74:8080/junqi/068.html#2)和[工兵牵制](http://51.79.229.74:8080/junqi/068.html#7)。可在[第 20 组](http://51.79.229.74:8080/junqi/068.html#20)复盘一次猜对对方应手却输棋的决策。五组换边对照共 3,200 局，线上继续使用 061。

[067 铁路反吃](docs/TACTIC-067.md)分别推演对手反吃和另走一手的结果。[拖动滑块](http://51.79.229.74:8080/junqi/067.html#1)观察工兵改走 B5 的风险，也可对照[连续两次暂缓](http://51.79.229.74:8080/junqi/067.html#2)与[侧翼牺牲](http://51.79.229.74:8080/junqi/067.html#3)。另可检查[旗前的 14 种走法](http://51.79.229.74:8080/junqi/067-defense.html)和[军长往返](http://51.79.229.74:8080/junqi/067-defense.html#14)。

[066 工兵冲旗前，哪一手值得等](docs/TACTIC-066.md)比较了四种估值方法。可在[双盘复盘](http://51.79.229.74:8080/junqi/066.html)中试调交战修正，查看[暂缓错失胜局](http://51.79.229.74:8080/junqi/066.html#11)和[牵制后夺旗](http://51.79.229.74:8080/junqi/066.html#6)的对照。另可[复盘炸弹兑工兵与独立复测](http://51.79.229.74:8080/junqi/066-check.html)。线上仍由 061 应战。

[065 应手预测与抢旗节奏](docs/TACTIC-065.md)比较了三手预测、单换应手和整局得分。可[并排查看双方的抢旗路线](http://51.79.229.74:8080/junqi/065.html)，也可[替换暗阵复盘旅长往返](http://51.79.229.74:8080/junqi/065-endgame.html)。[挑战 061](http://51.79.229.74:8080/junqi/?challenge=061)时可自愿提交对局。

[064 工兵牵制与应手学习](docs/TACTIC-064.md)用完整搜索教快速策略预测接下来的三手。可[并排复盘攻旗与暂缓](http://51.79.229.74:8080/junqi/064.html)，查看铁路绕行、反吃和换边得失。线上挑战仍使用 061。

[063 暗阵与攻旗选择](docs/TACTIC-063.md)把军衔估计和抽样种子分开比较，用完整搜索和快速续弈分别训练。可以[切换暗阵](http://51.79.229.74:8080/junqi/063.html)或[并排复盘换边对局](http://51.79.229.74:8080/junqi/matches-063.html)。[四手搜索补充实验](http://51.79.229.74:8080/junqi/depth-063.html)和以上候选均未作为线上对手。

[062 攻旗与暂缓实验](docs/TACTIC-062.md)比较相同局面下两种走法的终局得分。先用 061 收集实战反馈。安装 `junqi/web/tactic061.pt` 后重启，即可[挑战 061](http://127.0.0.1:8821/?challenge=061)。062 及校准版仅做离线验证，未作为默认对手。

[051 行动历史和局面估值](docs/TACTIC-051.md)可作为独立实验对手。将构建结果安装到 `junqi/web/tactic051.pt` 并重启服务后，可选[随机先手挑战 051](http://127.0.0.1:8821/?challenge=051)。保留 016 的首页优先级与 045 的挑战链接。每局自愿参加，真人评估按模型、权重和代码版本分别统计。

[045 应手蒸馏与复盘](docs/TACTIC-045.md)对 044 换边 1,152 局得分率 55.95%。分散雷阵仍是短板，真人优势待验证。安装可选权重后可进入[随机先手挑战 045](http://127.0.0.1:8821/?challenge=045)，也可继续选择 044。

[044 终局分差实验](docs/TACTIC-044.md)对 039 换边 1,152 局得分率 55.64%。安装可选权重后可进入[随机先手挑战 044](http://127.0.0.1:8821/?challenge=044)。机器对战与自愿真人评估分开统计。

[035 战术与布阵实验](docs/TACTIC-035.md)沿用 016 搜索，复核短程胜法，随机变化工兵和炸弹位置。安装可选权重后可进入[随机先手挑战 035](http://127.0.0.1:8821/?challenge=035)。首页仍优先使用 016。真人评估按局自愿参加。

[036 连续防守](docs/TACTIC-036.md)在隐藏军衔下复核未来一至三次敌方行动，比较单步改着与续防到终局的效果。两个版本都保留为离线实验。

[037 交换与续防](docs/TACTIC-037.md)用自博弈估计子力价值，搜索吃子、反吃和回吃，并在短程危险下连续防守。安装 016 后运行 `python -m scripts.build_verified junqi/web/tactic016.pt junqi/web/tactic037.pt --material junqi/web/exchange037.json --committed`，重启后可进入[随机先手挑战 037](http://127.0.0.1:8821/?challenge=037)。每局可自愿参加评估。机器对战结果与真人对战分开统计。

[039 全盘反击](docs/TACTIC-039.md)检查落点之外的威胁。与 037 换边 1,280 局，得分率 54.10%。沿用 037 的构建命令，将输出改为 `junqi/web/tactic039.pt` 并加 `--counter 1`。重启后可进入[随机先手挑战 039](http://127.0.0.1:8821/?challenge=039)。

[021 接力攻旗实验](docs/TACTIC-021.md)沿用 020 的权重，允许敌方多枚棋子配合攻旗。可在离线棋谱上比较单步纠错和连续防守，并复查被否决的建议。需要重新编译 Rust 引擎。

[022](docs/TACTIC-022.md) 在一批假想布阵中平衡暗子身份。[023](docs/TACTIC-023.md) 消除了这批布阵的排列顺序对防守估值的影响。1,024 局换边未显示棋力提升。复盘还比较了同一着棋由不同策略接手续弈时，训练标签会怎样变化。两版均为离线实验。

[024 和 024b](docs/TACTIC-024.md) 在相同公开棋谱下寻找一套能连续执行的攻旗或围堵方案。两轮离线换边测试都只有少量对局改变胜负，尚未确认优势。文档包含排长牺牲开路、漏看远端围堵和高估进攻的复盘。

[025 布阵实验](docs/TACTIC-025.md)固定 004 对比六类阵型，并测量对手从历史布阵中能获得多少实战收益。

[026 联合训练](docs/TACTIC-026.md)用同一批自博弈训练布阵选择、暗子军衔预测和走棋，分别复测各模块的作用。实验权重通过专用脚本读取。

[027 扩大训练](docs/TACTIC-027.md)在三个独立种子下调整旗位、雷位与炸弹布阵，加入历史对手，比较中期和末期权重，并单独检验短程搜索。

```sh
cp experiments/014/fit/defended.pt junqi/web/tactic014.pt
cp experiments/016/trap.pt junqi/web/tactic016.pt
python -m junqi.human --model TACTIC-016
```

随机先手挑战支持 [016](http://127.0.0.1:8821/?challenge=016)、[014](http://127.0.0.1:8821/?challenge=014)（以上两版需安装）、[012](http://127.0.0.1:8821/?challenge=012)、[010](http://127.0.0.1:8821/?challenge=010) 和 [008](http://127.0.0.1:8821/?challenge=008)。页面首次载入时随机分配先手，布阵时可以调整。普通页面仍默认红方先手。终局后点“换先手再战”会保留模型和执棋颜色，交换先后手，重新生成双方布阵。新局开始前请先看完需要的回放。打开链接和再战均不会报名，每局开局前须单独勾选才能参加评估。

页面仍可选 009、008、007、006、005、004、001 和规则 AI。下方两条训练命令可选，分别生成 004 和 003。复盘样例只需复制棋谱。缺少原模型时仍可看实战走法，原策略概率显示为横线。

```sh
python -m junqi.train --config configs/informed_ppo.yaml --out experiments/TACTIC-004
python -m junqi.train --config configs/tactical_ppo.yaml --seed 19 --out experiments/TACTIC-003
mkdir -p experiments
cp -R examples/TACTIC-003-cases experiments/
cp -R examples/TACTIC-005-cases experiments/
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

[055 工兵探雷与司令接应](docs/TACTIC-055.md)记录了如何从同阵两条分支学习进攻收益、如何测试进营让路的两步配合，以及快速训练策略和完整搜索给出相反结论的情形。实验模型需单独构建。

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

TACTIC-001 至 004 共享双方策略参数，使用局部价值网络和 PPO 自博弈，接近共享参数的 IPPO。004 配置使用 24 桌。采样按双方各自的可见历史构造输入，价值网络只看己方观察。训练通过 GAE 估计优势，用新旧走法概率比计算 PPO 裁剪损失。完整棋盘只供裁判和赛后核查使用。

`actor.pt` 仅含策略，`checkpoint.pt` 用于续训，`versions/N.pt` 是第 N+1 轮采样时的策略。生效配置、源码摘要、速度和更新统计在 `config.yaml` 与 `metrics.jsonl` 中。每轮首局各受训方前三步记入 `samples.jsonl`。核查命令独立重建概率，按标量复算 GAE 与 PPO 裁剪项。完整 `replay.jsonl` 含双方布阵，不能发给实战参与者。

## 复现 005 的搜索模型

下方命令先冻结随附的 004，让它在训练阵库中自博弈 8,192 局。再用已结束棋局中的真实身份和结果训练两个独立模型。训练数据和输出目录须使用新路径。

```sh
python -m junqi.search.selfplay --policy junqi/web/informed.pt --out experiments/005-data/games.jsonl
python -m junqi.search.train --policy junqi/web/informed.pt --games experiments/005-data/games.jsonl --out experiments/005-trained
python -m junqi.duel --agent-a junqi/web/search.pt --agent-b junqi/web/informed.pt --games 768 --split test --seed 92001 --red screen --black screen --out experiments/test-005-screen
python -m junqi.audit_tactics experiments/test-005-screen
```

第三条命令对比随附权重。将 `--agent-a` 改成 `experiments/005-trained/actor.pt` 可测新训练的版本。把双方阵型改成 `random` 可复现随机阵，改成 `advanced` 或 `fortress` 时各跑 384 局。每次换一个新输出目录。

005 的对局接口仍然只收己方布阵与截至当前的公开记录。身份网络估计 25 枚敌子各自的军衔，按起始位置、移动、交战、亮旗和总数约束分配身份。已阵亡的棋子也占用名额。搜索从推测的初始布阵重放到当前手，保留连续未交战手数及已公开的军旗。模拟对手只能看它自己的棋子和公开信息。

004 的战术筛选先排除确定失误。余下走法中，取概率至少为最高值 8% 的前三名。只有一个候选时直接沿用 004。否则在相同的四份采样布阵上分别模拟，最多走四个半回合。对手按 004 应对，己方第二次决策按公开事件序列共享搜索节点，用 PUCT 结合策略先验、访问次数和回传得分选着。每两份布阵更新一次统计量。终局用实际胜和负计分，未终局由局面网络评估采样棋盘，再用平均得分调整根节点走法权重。复盘中的走法概率是归一化后的选择权重，不能解读为胜率。

## 复测 007

007 与 006 使用同一套网络参数。007 的配置文件引用同目录的 `guarded.pt` 并校验 SHA-256，加载时启用旗前行营防守。按下列命令复测网站阵型。将双方阵型同时改为 `random`、`fortress` 或 `advanced`，并更换输出目录，可以复测其余三组。

```sh
python -m junqi.duel --agent-a junqi/web/defended.json --agent-b junqi/web/guarded.pt --games 256 --seed 107001 --split test --red screen --black screen --out experiments/007-holdout-screen
python -m junqi.audit_tactics --deep experiments/007-holdout-screen
python -m junqi.audit_tactics --deep --player b experiments/007-holdout-screen
python -m junqi.human --model TACTIC-007
```

## 复现 006 和人机评估

沿用 005 的训练棋谱和分组，训练卷积网络估计双方局面。005 的身份网络与策略保持冻结。双方交换并旋转棋盘后，模型的得分方向也会反转。

```sh
python -m junqi.search.position --base junqi/web/search.pt --games experiments/005-data/games.jsonl --out experiments/006-spatial
python -m junqi.duel --agent-a junqi/web/guarded.pt --agent-b junqi/web/search.pt --games 512 --seed 106001 --split test --red screen --black screen --out experiments/006-test-screen
python -m junqi.audit_tactics --deep experiments/006-test-screen
python -m junqi.human --model TACTIC-012
```

对战命令默认使用随附权重。用新训练结果时将 `--agent-a` 改为 `experiments/006-spatial/actor.pt`。双方阵型同为 `random` 时测 512 局，`advanced`、`fortress` 各 256 局。复盘页可打开[司令撞已知雷](http://127.0.0.1:8821/?log=TACTIC-005-cases&game=2&step=50&side=0)和[稳夺旗的机会](http://127.0.0.1:8821/?log=TACTIC-005-cases&game=3&step=44&side=0)，比较 005 实战着与 006 的选择。

人机评估默认不参加。只有在布阵阶段主动勾选，才会为本局保存随机浏览器编号、执棋方、先手、规则与模型版本。完局后再保存双方布阵、事件和结果。编号保存在浏览器本地，仅在同意参加时发送。新局须重新勾选。记录默认保存在服务账户的 `~/.local/state/junqi-ai/volunteers`，也可通过 `JUNQI_STUDY` 指向私有目录。不要放入静态目录、公开棋谱目录或版本库。普通回看不需要参加评估。

`junqi.human` 只在服务端读取与所选权重及当前代码版本一致的记录，重放校验并汇总已完局、未完局、双方先后手和战术检查。分数以 AI 为视角。另将每个浏览器的所有未完局计作 AI 负，再对各浏览器等权平均。假设浏览器是独立样本时，`lower95` 为该均值的单侧 Hoeffding 下界。没有记录时得分为空。浏览器编号不能验证真人身份，也无法排除重复参与或自选偏差。参与者数据不混入自博弈训练。

`both_initiatives` 单列同一浏览器在 AI 先手和后手时都至少完成一局的记录。先按浏览器分别计算两种先手下的平均得分，再将两种先手和每个浏览器等权平均。玩家可能根据第一局结果决定是否继续，故此项只作描述。原来的保守统计仍覆盖全部自愿开局。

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
player = Player("junqi/web/defended.json")
events = []
action = player.choose(own, 0, 0, events)
events.append(game.step(action))
```

`Player.distribution(own, side, first, events)` 返回绝对起终点到概率的映射。own 是长度 60 的己方初始布阵，只填己子正军衔，其他格为 0。红为 0、黑为 1。只传行动前已发生的公开事件，格式见 [规则与棋盘](docs/GAME_RULES.md)。模型与规则 AI 统一将自己旋转到下方，敌方未公开身份一律为暗子。代码不依赖其他棋类项目。

004 到 010 的电脑开局用 `screen` 规则独立布阵，玩家仍能自由换子。页面保留所有合法着，筛掉的走法概率为零。004 的交战估计按剩余候选的初始数量加权。005 在此基础上采样符合约束的整套阵型。006 还检查每种候选身份能否与其余 24 枚棋子同时成立。开局规则由人工设计，尚未训练布阵网络。
