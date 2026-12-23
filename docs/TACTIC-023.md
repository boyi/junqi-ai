# 023 消除估值对抽样顺序的依赖

**结论**　023 在 1,024 局同阵换边中对 022 得分 49.37%。两版各对 020 打 256 局也打平。维持原网页对手。023 解决了同一批假想布阵先看哪几套会影响走法的问题，但复盘显示，后续几步的进攻能力会明显改变同一着棋的训练标签。

## 改动和代价

[022](TACTIC-022.md) 为各候选共用 16 套合法布阵。交战频率和攻旗警报使用整批布阵，估值网络却只用前四套的均值、最小值和最大值。将这四套换成另外四套，可能改变防守建议，也可能改变建议能否通过采纳门槛。

[023](../junqi/search/defences.py) 保留原策略、暗子概率、抽样、网络权重、门槛和复核方式。按棋盘排序后，每个候选在 16 套布阵上各估值一次，保留重复样本。枚举全部 1,820 个四元组合，每组按原网络要求计算特征。分别平均终局得分和风险两个输出，最后只选一次走法。单子和接力防守都使用这一方法。没有新增训练局数。

在 022 与 021 首次分歧的 331 个局面中，[轮换四组布阵](../scripts/trace_pooled.py)，重新计算提议和采纳的全过程。022 有 165 处会改变最终走法，023 的各阶段结果全部一致。023 相对 022 原顺序改了 77 着。上一轮只固定提议检查采纳门槛，统计口径不同。这些局面经过分歧筛选，不能用 165/331 估计所有决策的波动率。

本机 Apple M3 单线程交替调用两版，对 016 验证集的 256 局各取中间一次决策。022 平均 45.87 ms、P95 127.74 ms，023 平均 47.11 ms、P95 131.42 ms。同期有其他进程在跑实验，未测网页端到端延迟。

## 换边结果

每套布阵保持棋子和先手不变，交换模型再走一局。胜得 1 分，和得半分。95% 区间按整套开局重抽样。两项测试合计 640 套不同的完整开局，与本地 016 至 022 留存的 5,632 套测试开局逐一去重。代码标识 `19be79405f7d9413`。

| 对局 | 开局数 | 胜 / 和 / 负 | 左方得分率 | 95% 区间 |
|---|---:|---:|---:|---:|
| 023 对 022 | 512 | 427 / 157 / 440 | 49.37% | 48.44%～50.29% |
| 022 对 020 | 128 | 108 / 37 / 111 | 49.41% | 46.88%～51.95% |
| 023 对 020 | 同上 | 108 / 37 / 111 | 49.41% | 47.07%～51.95% |

直接对战中 023 先手得分率 46.19%，后手 52.54%。[对同一对手](../scripts/compare_challengers.py)时再固定双方座位、先手和布阵，逐局核对首次分歧。020 权重与 sg3 的可选 020 一致。两版 38 局走法有差异，7 局得分增加，6 局下降，平均差为 0，95% 区间为 −1.56 至 +1.76 个百分点。以上都是离线电脑对局，不能用来估算真人胜率。

## 复盘中还会漏什么

直接对战全程用各自视角决策。检查暗子实阵时，先锁定走法，再由离线裁判检查短程攻旗路线。表中只计防守筛选后仍有其他选择可以消除当前威胁的位置。能在实阵上找出解法，不代表当时可以从公开信息识别它。

| 完整棋谱 | 022 | 023 |
|---|---:|---:|
| 决策数 | 51,247 | 51,239 |
| 可避单子攻旗 | 85 | 78 |
| 仅接力能攻旗 | 14 | 17 |
| 其中六手内实际丢旗 | 7 | 8 |
| 在对方版本的同一局面能避开危险的次数 | 1/95 | 8/99 |

023 的 281 次确定夺旗、16 次其他确定终局胜、466 次确定防守和 64 次可强制下次夺旗均未漏走。粗筛单独报了一次漏防，定位到 401026 第 11 局第 46 手。结合全军名额可确定 53 是工兵，51→53 与 48→53 都能解围。实战走了前者，换后者仍然输。此处属于粗筛误报，其他未确定身份的局面仍有风险。

[回放旧棋谱](../scripts/replay_balanced.py)时，022 的 96 处可解威胁中有 6 处被 023 改走，单子与接力各 3 处。6 处都解除了当下的危险，固定后续为 022 对 021 时，原有的 1 胜 5 负全部未变。

直接对战的 512 对中有 158 对出现首次分歧。113 对得分不变，19 对提高，26 对降低。对得分改变的 45 对，分别固定后续双方策略，再单独互换这一着。两种续弈配置下一致改善的有 14 对，一致变差的有 20 对。

* 在首次分歧处，7 次消除了原有危险，没新增危险，7 次两着都有危险。另 144 次两着都没触发警报，这组净损失 7 分。整局继续走后会遇到不同局面，因而不能把首次分歧的结果推广到全局。
* [另抽 32 套布阵](../scripts/defence_effects.py)共用同一批布阵比较两着，估计危险率从 7.99% 降至 4.98%。由 004 继续下完的平均得分从 42.76% 变为 42.96%。[反向检查我方进攻](../scripts/flag_race.py)时，实阵有 2 次仅新着能短程强攻成功，1 次两着均可。检查限于引擎定义的攻旗路线，每套假想布阵都可有不同解法，不能当成暗棋必胜证明。

## 从棋谱查训练标签

[五个回归局面](../tests/pooled_cases.json)只保存己方原阵、先手和公开历史。下列格号采用行动方视角，从左上 0 到右下 59。每个案例先记录 022、023 的选择，随后用相同的假想对手布阵分别续弈。

**工兵能否抢先夺旗**　401016 第 13 局第 115 手，已能推断敌旗在 1。022 采纳回防 9→34，估计增益 0.01795。023 估计增益 0.01439，低于 0.015 门槛，保留 9→5。实战工兵随后 5→0→1，五手夺旗。用另外 32 套符合公开信息的布阵重放，两种走法的得分如下。

| 首着以后的策略 | 9→34 | 9→5 |
|---|---:|---:|
| 双方均用 004 | 0/32 | 0/32 |
| 只换我方接下来三次决策用 023，对方固定 004，之后双方用 004 | 6/32 | 26/32 |
| 我方 023，对方 022，全程续弈 | 0/32 | 25/32 |

**反例**　401006 第 10 局第 98 手，022 走 59→54 后旅长经 9、8 抵达 3，七手夺旗。023 先走 11→7，晚一步出动旅长，十手内丢旗。两种固定后续策略下，这一改动都把胜改成负。另抽 32 套布阵，004 续弈更看好原着，得分率为 81.25% 对 59.38%。换成 023 对 022 后仅为 17.19% 对 25%。真阵的结果和不同续弈策略下的平均结果都可能不同。

**扩大样本**　[复核留出集](../scripts/score_pooled.py)的 1,851 个局面、10,993 个候选。重新生成原始特征和 004 的终局标签。每局等权，终局得分均方误差从 0.164491 降至 0.163764，去掉每局平均误差后从 0.081175 变为 0.081151。仅在给定候选中按估计得分选第一名，157 局换了首选，实际平均标签分同为 0.302539，差值 95% 区间为 −0.006483 到 +0.006213。

[筛选攻旗机会](../scripts/teacher_races.py)时，先按当时的信息在 32 套假想布阵中检查候选。至少 16 套能应对所有合法应手、在接下来最多三次己方行动内完成短程进攻，才进入续弈实验。之后才恢复原阵。30 局共有 54 个入选动作。只替换己方接下来三次决策，022 和 023 的逐着终局得分相同，都使 7 负变胜、1 胜变负，合计从 35 分变为 41 分。每局先平均再汇总，从 72.89% 升至 80.83%。三组短程胜利总数均为 21，改善主要反映在后续结果。

这些候选来自旧防守数据，且同局多个动作相关。样本小，不能证明更换训练标签一定能提高棋力。下一轮可先在训练集比较 004 续弈和短时搜索续弈，用同一局面的成对得分差训练走法排序，保持网络规模和对局预算不变。测试另取新开局，分别报告攻旗、守旗和总得分。上述测试局只用于回归，不能混入训练。

## 来回走是否应该扣分

[反复走子复查](../scripts/shuttle_pooled.py)在实阵上对 8 处连续五次来回走的警报，逐一尝试防守筛选保留的所有走法。每次只换第一着，之后固定我方 023、对方 022。3 处只剩一种选择。在其余 5 处中，只有一处能改善实战结果。两版在全部 8 处都会选同一着。

| 局面 | 实阵续弈 | 另抽 32 套相容布阵 |
|---|---|---|
| 401024 第 3 局第 54 手 | 48→54 负，48→44 和，其余 8 着负 | 原着 12 和 20 负，改走 11 和 21 负。原着多救 7 局，改走多救 6 局 |
| 401028 第 18 局第 92 手 | 50→51 胜，另外 10 着都在四手内丢旗 | 50→51 得 7 胜 3 和 22 负，50→45 全负 |

两个备选在复盘后选取，批内样本相关。第一处缺乏足够信息支持稳定改走，第二处若直接禁止重复会丢掉实战中唯一能赢的应对。应结合丢旗风险、无吃子计数和续弈结果判断。

## 复现

先按 [022 的说明](TACTIC-022.md)生成权重和历史棋谱，保留 018 的两份来源棋谱及 020 的留出标签。在项目根目录激活 Python 环境，用 Bash 和新输出目录运行。

```bash
set -e
bash scripts/build.sh
python -m pytest -q
d=experiments/023
mkdir "$d"
base=experiments/022/balanced.pt
new="$d/pooled.pt"
web=experiments/020/fit/2002.pt
python - "$base" "$new" <<'PY'
import sys
import torch
p = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
torch.save(dict(p, pooled=True), sys.argv[2])
PY
models=(--candidate "$new" --base "$base")
held=(--held experiments/020/held.jsonl --files experiments/018/{mixed,unseen}.jsonl)
python -m scripts.score_pooled "${models[@]}" "${held[@]}" > "$d/held.jsonl"
python -m scripts.teacher_races --model "$base" "${held[@]}" > "$d/teacher-base.jsonl"
python -m scripts.teacher_races --model "$new" "${held[@]}" > "$d/teacher-races.jsonl"
python -m scripts.trace_pooled "${models[@]}" --reference \
  --summary experiments/022/test.json > "$d/reference.jsonl"
python -m scripts.replay_balanced --switch pooled "${models[@]}" \
  --opponent experiments/021/relay.pt --cases experiments/022/lines.jsonl > "$d/old.jsonl"

red=(screen fortress advanced random screen screen flank center)
black=(screen fortress advanced random flank center screen screen)
runs=()
for ((i=0; i<32; ++i)); do
  k=$((i%8))
  dir=$(printf '%s/test/duel%02d' "$d" "$i")
  python -m junqi.duel --agent-a "$new" --agent-b "$base" --seed "$((401001+i))" \
    --split test --games 32 --red "${red[k]}" --black "${black[k]}" --out "$dir"
  runs+=(--run "$dir")
done
python -m scripts.verify_containment --switch pooled "${models[@]}" \
  --seed 401222 "${runs[@]}" > "$d/test.json"
python -m junqi.audit_tactics --deep "$d"/test/duel*
python -m scripts.audit_raids --relay --compare "$new" "$base" \
  "$d"/test/duel*/replay.jsonl > "$d/lines.jsonl"
python -m scripts.trace_pooled "${models[@]}" --summary "$d/test.json" > "$d/trace.jsonl"
python -m scripts.flag_race "${models[@]}" --summary "$d/test.json" > "$d/races.jsonl"
python -m scripts.defence_effects --switch pooled "${models[@]}" \
  --summary "$d/test.json" --seed 401600 > "$d/effects.jsonl"
python -m scripts.report_pooled "$d" > "$d/report.json"

runs=()
for ((i=0; i<8; ++i)); do
  a=$(printf '%s/public23/duel%02d' "$d" "$i")
  b=$(printf '%s/public22/duel%02d' "$d" "$i")
  opts=(--agent-b "$web" --seed "$((402001+i))" --split test --games 32
        --red "${red[i]}" --black "${black[i]}")
  python -m junqi.duel --agent-a "$new" "${opts[@]}" --out "$a"
  python -m junqi.duel --agent-a "$base" "${opts[@]}" --out "$b"
  runs+=(--run "$a" "$b")
done
python -m scripts.compare_challengers "${models[@]}" --opponent "$web" \
  "${runs[@]}" --seed 402222 > "$d/public.json"

for name in race veto; do
  opts=("${models[@]}" --cases tests/pooled_cases.json --case "$name" --count 32)
  python -m scripts.probe_pooled "${opts[@]}" > "$d/probe-$name.jsonl"
  python -m scripts.probe_pooled "${opts[@]}" --teacher > "$d/intervene-$name.jsonl"
done
while read -r run game ply; do
  python -m scripts.shuttle_pooled "${models[@]}" --run "$d/test/duel$run" \
    --game "$game" --ply "$ply" || exit 1
done > "$d/shuttles.jsonl" <<'CASES'
01 21 103
11 17 75
11 17 77
11 17 91
11 17 93
16 30 168
23 3 54
27 18 92
CASES
python -m scripts.shuttle_pooled "${models[@]}" --run "$d/test/duel23" --game 3 --ply 54 \
  --count 32 --alternative 48 44 >"$d/shuttle23.jsonl"
python -m scripts.shuttle_pooled "${models[@]}" --run "$d/test/duel27" --game 18 --ply 92 \
  --count 32 --alternative 50 45 >"$d/shuttle27.jsonl"
```
