# 149 · 剩两枚活子，先守棋还是守旗？

[六局两步练习](http://51.79.229.74:8080/junqi/149.html) · [问题 #322](https://github.com/boyi/junqi-ai/issues/322) · [上一轮](TACTIC-148.md)

**保留线上 140。** 192 局新阵全部保子少得 1.5 分。按终局分差学习后只改了两次，各少半分。

## 对手走过一步，再检查能否多守一轮

**149b 第 45 局**。A 行在对面，L 行在己方。第 105 手，140 军长 K2 → K4，允许 J5 → B5 与己方旅长互兑，最后和棋。149 先撤旅长到 C4。对手 J5 → J4。第 107 手军长 K2 → J2，两枚都能动，但对手 J4 → K4 后，任何走法都拦不住下一手夺 L4 军旗。

起初无法保证第三轮安全，看到 J5 → J4 后已有 6 手能保两枚棋一轮、再多守一轮。补救版此时重新检查，能延长就执行到第三步。第 107 手旅长 C4 → D5，对手 J4 → I3，军长 K2 → K4，最后和棋。

**143 第 9 局**。第 165 手军长 K3 → J4，对手 J2 → K2，随即夺 L2 旗。补救版军长改走 K3 → K4，恢复到 140 的和棋。两次丢旗均由候选策略引入。

[补救版](../scripts/outlast_extend.py) 比较每次都保子的两种续着。旧验证阵改变 8 局，143 第 9 局负变和，第 84 局和变负，净得分不变。新阵改变 3 局，1 局负变和，另 2 局得分不变。补救属事后回归，下表保留原成绩。

## 策略

[每局只决策一次](../junqi/search/outlast.py)。大本营外只剩两枚活动子且都能走，连续未交战少于 65 手，140 原定静着可能招致吃子或互兑才考虑。保留已有计划、强制应对、探旗和已识别的攻胜、封锁机会等。按网络先验从安全静着中选一手，对所有相容应手都能保持两枚棋可走，并在看到应手后再保一轮。原着若能守第三轮也需保留。第三轮只保生存。后续优先沿用 140，核对历史与初始半阵再执行计划。

原着后两次轮到己方时任一次不足两枚可走，或四手内已负，记为失去机动性。提前胜和不补回合。

[估值](../junqi/models/outlast.py) 只用己方和公开历史。同局面原着与完整防守均由带搜索的 140 对带搜索的 061 下完。胜和负计 1、0.5、0 分，训练目标为两条路线的终局分差。冻结 140 走子网络和 147 对手模型。

- 风险用 147 预测直接被吃或互兑的概率，达到 25% 就改。[静着预警](../junqi/search/outlast_pressure.py) 加上对手静走后我方无法保证保两枚棋一轮的概率。另测短推演低于 −0.03 时放弃防守。
- 短推演共用八套相容暗阵试两手，按各自视角的网络先验再走三步，防守方兑现第二步。平均估值增量超过 0.03 才改。
- 学习用风险、推演增益、先验差等 14 项拟合成对分差。岭回归系数为 4，截距一起收缩。预测增量超过 0.03 才改。

## 终局得分

拟合用 147 训练和开发区的 1,088 局，旧验证用 142 至 148 各批共 832 局。旧棋已用于过往研究。先固定规则和拟合方法，再测 149 的 128 局。因只有 13 次机会，在查看分差前追加 149b 的 64 局。按两种己阵、同一敌阵和两种先手组成四局，同一局换边只计一次。三个分区有 816、624、144 个半阵，含镜像无跨区重叠。

下表为相对 140 的总分增减，保留所有未干预局。最后一列用 1,024 局按四局整组重抽一万次，给出得分率变化的 95% 区间，单位为百分点，多种比较未校正。

|策略|训练|旧验证|新阵|旧验证加新阵|区间|
|---|---:|---:|---:|---:|---:|
|全部保子|−4.5|+2.5|−1.5|+1|[−0.54, 0.83]|
|仅风险|−1|−0.5|−0.5|−1|[−0.34, 0.20]|
|短推演|−2|+1|0|+1|[−0.24, 0.49]|
|学习|+2|0|−1|−1|[−0.29, 0.10]|
|计入静着|−1|−1|−1|−2|[−0.49, 0.10]|
|再用推演否决|−0.5|−1.5|−0.5|−2|[−0.39, −0.05]|

117 个训练决策仅 24 个改变比分。先验差和推演增益的系数均为负。149 第 81 局，模型给保子加 0.0648 分，其中 0.076 来自原网络不偏好这手，实际胜变和。149b 第 45 局，短推演估计 −0.701，反倒贡献 +0.055，最终以 +0.0302 刚过门槛。下次应扩大同一公开局面下的成对终局采样，检查特征方向能否跨阵复现。

验证共 111 次机会，全部保子避免 25 次失去机动性。只改第一手比 140 少 1 分，兑现续着比只改一手多 2 分。[独立复核](../scripts/outlast_rows.py) 用相容军衔重建 444 个换边视角，候选与特征完全一致。枚举 5,838 个第一轮和 374,495 个第二轮应手分支。新阵全部 17 个机会再用拟合权重从开局换边重下，2 次采纳、15 次拒绝，均与预期棋谱一致。

## 同一个应手，换一套暗阵

第一批新阵中两盘棋，固定第一手和对手已走出的静着，再比较第二手。用此时公开信息和己方半阵，各另抽 16 套相容暗阵，逐套换边下到终局。例子按结果挑选，不进总分。

- 第 95 局，K3 → K1 后对手 J4 → K3。连长 K1 → B1，引来 A1 撞败，守和。改停 C1 则输棋。换暗阵后有 15 次两条路都输，1 次仅停 C1 胜。
- 第 127 局，C1 → G1 后对手 J2 → K2。师长 G1 → D1 落败，G1 → E1 后转回 C1，经 C2、B2、B4 夺 A4 旗。换暗阵后两路都输 7 次、都赢 4 次，仅走 E1 胜和仅走 D1 胜各 1 次，另有 3 次走 D1 负而走 E1 和。

[真人挑战](http://51.79.229.74:8080/junqi/duel-140.html) 仍用 140。核查时该版本完成 0 局。练习页只用机器训练局，旧版自愿记录、练习、模拟和浏览器自测均不计入 140 的真人样本。

## 复现

按 [148 的复现说明](TACTIC-148.md#复现) 准备引擎、模型目录 data147 和两份对照棋谱 hist148.jsonl、ctrl148.jsonl。在仓库根目录执行，使用新的输出路径。可复用已有的对照棋谱。

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_outlast.py tests/test_active.py tests/test_challenge140.py
cat hist148.jsonl ctrl148.jsonl > base149.jsonl

outlast_compare() {
  python -m scripts.outlast_eval "$1" "$2.jsonl" --workers 4
  python -m scripts.outlast_rows data147 "$1" "$2.jsonl" "$2-features.jsonl"
  python -m scripts.outlast_once "$1" "$2.jsonl" "$2-once.jsonl"
  python -m scripts.outlast_pressure data147 "$1" "$2.jsonl" "$2-features.jsonl" "$2-pressure.jsonl"
}
outlast_compare base149.jsonl pairs
python -m scripts.outlast_study base149.jsonl pairs.jsonl pairs-once.jsonl 149.html

outlast_fresh() {
  python -m scripts.formation_eval configs/formation121.json "raw$1.jsonl" --strong --count "$2" --seed "$3" --split test
  python -m scripts.screen_control "ctrl$1.jsonl" --runs "$1" "raw$1.jsonl"
  outlast_compare "ctrl$1.jsonl" "new$1"
}
outlast_fresh 149 32 4501149
outlast_fresh 149b 16 4502149
python -m scripts.outlast_worlds ctrl149.jsonl new149.jsonl
cat ctrl149.jsonl ctrl149b.jsonl > both.jsonl
cat new149-features.jsonl new149b-features.jsonl > both-features.jsonl
python -m scripts.outlast_report base149.jsonl pairs-features.jsonl --weights coeff.json --fresh both.jsonl both-features.jsonl
cat new149.jsonl new149b.jsonl > both-pairs.jsonl
tail -n +1089 base149.jsonl > held.jsonl
tail -n +1089 pairs.jsonl > held-pairs.jsonl
python -m scripts.outlast_extend held.jsonl held-pairs.jsonl
python -m scripts.outlast_extend both.jsonl both-pairs.jsonl
for run in 149 149b
do
  python -m scripts.outlast_verify data147 coeff.json "ctrl$run.jsonl" "new$run.jsonl" "new$run-features.jsonl"
done
```

```sh
python - <<'PY'
import json
from scripts import outlast_once, outlast_pressure

def read(tag):
    with open(tag + ".jsonl") as f:
        return list(map(json.loads, f))

def compare(label, parts):
    print(label)
    def joined(suffix):
        return [r for tag, start in parts for r in read(tag + "-" + suffix)[start:]]
    outlast_once.report(joined("once"))
    outlast_pressure.report(joined("features"), joined("pressure"))

old = [("pairs", 1088)]
new = [("new149", 0), ("new149b", 0)]
outlast_once.report(read("pairs-once")[:1088])
outlast_pressure.report(read("pairs-features")[:1088], read("pairs-pressure")[:1088])
compare("held", old)
compare("new", new)
compare("held + new", old + new)
PY
```
