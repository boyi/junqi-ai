# 150 · 在同一批暗阵比较保子与抢旗

[问题 #324](https://github.com/boyi/junqi-ai/issues/324) 接续 [149](TACTIC-149.md)。**四手搜索提高了对电脑应手的预测准确度，棋力提升仍不确定。** [真人挑战](http://51.79.229.74:8080/junqi/duel-140.html)沿用 140，以下胜负均为机器赛。

## 做法

- 取 149 每局第一次可连续保住两枚可动棋的机会。保留 140 既有计划。见到对方应手后若能再守一轮则执行到第三步。拒绝后本局不再尝试。
- [抽样](../junqi/search/paired_reserve.py)只依赖己方和公开历史。用 119 的联合模型分层抽 12 套旗雷，再根据交战证据和总数匹配其余身份，含阵亡子。相容不保证符合真人习惯。
- 每阵分别走原着与保子到终局。快速版按 061 网络先验走，主方案在分叉后先让双方各搜索两次。每步只用行动方的观察。胜和负计 1、0.5、0，平均分差超过 0.03 才保子。实际标签用全程搜索的 140 与保子线分别对阵搜索版 061。
- 每个分叉用首尾样本替换暗阵并换边，核对候选和重新抽取的整批暗阵。另用换边裁判逐手核对模拟线。新阵还清缓存倒序重跑。15 个新阵分叉从开局各执两边重下，5 次接受与 10 次拒绝均吻合。换边不重复计分。

## 相对 140 的累计分差

训练、历史、新阵分别有 816、768、144 个半阵，含镜像无跨区重复。历史区用过 149 的数据参与设计。新阵有 48 组，每组同一敌阵配两种己阵，各执先后手。下表保留未改走局，基线按胜和负排列。

| 方案 | 训练 1088 | 历史 1024 | 新阵 192 |
| --- | ---: | ---: | ---: |
| 140 | 527/113/448 | 499/95/430 | 89/11/92 |
| 全改 | −3.5 | +1.5 | 0 |
| 快速版 | +0.5 | +1.5 | −1 |
| **四手搜索再走先验** | **+2** | **+3** | **+1** |
| 两版同意 | +1.5 | +1 | 0 |
| 校准 | 0 | +2.5 | 0 |
| 机动风险且预计不亏 | 0 | +3.5 | 0 |
| 只看机动风险 | −2 | +3.5 | −1 |
| 单盘 | +1.5 | −2 | 0 |
| 蒸馏快速版 | −2 | +2.5 | 0 |
| 蒸馏四手搜索 | 0 | +0.5 | 0 |
| 149 短推演 | −2 | +1 | −1 |

主方案历史区改 33 局，6 局提高、2 局下降。新阵改 5 局，2 局提高、1 局下降。按四局一组重抽一万次，新阵得分率增加 0.52 个百分点，95% 区间为 −0.52 至 +1.82，未校正多重比较。

- 训练区 117 个决策用于拟合。用两版分差做非负斜率岭回归，正则为 1，截距 −0.02846，系数 0、0.17013。单盘与两种蒸馏沿用 149 的 14 项特征，目标分别是实际分差与两版 12 阵平均分差。阈值均为 0.03。校准、单盘与四手搜索蒸馏在新阵都未改走。
- 机动风险是至少 6 阵原着后四手内输棋或两次己方行动中有一次不足两枚棋可动。另试[只看风险](../junqi/search/paired_frontier.py)，不算终局，累计 6 个危险或 7 个安全样本即停止。243 个决策均与完整风险判定一致。新阵只推演 126/180 套，中位 3.59 秒，属并发离线测量。

## 复盘

- 新阵第 141 局第 75 手，师长 E2 → D2 最终落败。换 J4 → I5，见 K1 → I1 后先 E2 → D3 再 I5 → C5，35 手后在 B1 吃子取胜。
- 第 158 局第 66 手，连长 K1 → D1 经 C2、B2，9 手夺旗。保子走 K1 → J2 则被排雷，8 手丢旗。快速版预计保子多拿 6/12 分，四手搜索预计少拿 3/12 分，保留了进攻。[回归样例](../tests/paired150.json)只含己方半阵、先行方和公开前缀。
- 第 86 局第 74 手仍误判。团长 C4 → B3 可和，改走 C4 → D5 后失子落败。12 阵中 11 次同负，仅一次多得半分，估值 1/24 刚过门槛。

历史区的两个对照也值得复盘。148 第 103 局，第 117 手连长 H2 → G2，接着旅长被 K1 → G1 吃掉，最终失旗。四手搜索有 11 阵预见机动风险。改走旅长 G1 → G4，经 G3、G2、G1、B1、B2，第 13 手夺下 A2。相反，144 第 59 局第 83 手团长 J5 → C5 后经 D5 到 E4，原局胜。主方案误以为 J5 → E5 更好，胜变和。

## 为什么预测应手变准仍会误判

原着后第一手完整事件至少一次被预测到，历史区从 47/111 提升至 102/111，新阵从 4/15 提升至 13/15。四手搜索随机取一阵的终局分差均方误差为 0.2553、0.2486。用满 12 阵降至 0.1127、0.1367。恒猜打平为 0.0923、0.1667。

[换阵复盘](http://51.79.229.74:8080/junqi/150.html)保留 149 三个难例各两条原局路线，再各换 12 阵全程搜索。72 条换阵线上，四手搜索全部预测对第一手，快速版命中 22 条。但全程搜索 11 胜 52 和 9 负，两种简化推演都没走出和棋。仅第 23 局，四手搜索估计 12 阵保子累计多得 8 分，全程搜索打平。特选难例只能用于诊断。

[应手评估](../scripts/paired_reserve_replies.py)对己方平移后有应手的回合，先预测起终点再评分。按局调整均匀分布与搜索分布的混合权重，只拟合此前应手的走法和交战两项 Brier 误差，另加权重与 0.5 的差的平方。新阵前 8 局与后续 8 局各有 285、298 次应手。搜索的走法误差为 0.633、0.651，固定各半为 0.693、0.717，按局调整为 0.635、0.654。该模型仅作诊断。

## 复现

按 [149 的复现说明](TACTIC-149.md#复现) 准备引擎、权重、棋谱与特征。以下在仓库根目录运行，输出路径须尚不存在。历史与新阵在此使用独立文件。

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_paired_reserve.py tests/test_outlast.py
cat base149.jsonl both.jsonl > base150.jsonl
cat pairs.jsonl both-pairs.jsonl > pairs150.jsonl
cat pairs-features.jsonl both-features.jsonl > x150.jsonl
python -m scripts.paired_reserve_draws base150.jsonl pairs150.jsonl draws150.jsonl --workers 4
python -m scripts.paired_reserve_labels base150.jsonl pairs150.jsonl x150.jsonl labels150.jsonl
python -m scripts.paired_reserve_deep base150.jsonl pairs150.jsonl deep150.jsonl
python -m scripts.paired_reserve_study base150.jsonl pairs150.jsonl draws150.jsonl deep150.jsonl 150.html
python -m scripts.formation_eval configs/formation121.json raw150.jsonl --strong --count 48 --seed 4501150 --split test --workers 5
python -m scripts.screen_control ctrl150.jsonl --runs 150 raw150.jsonl --workers 4
python -m scripts.outlast_eval ctrl150.jsonl new150.jsonl --workers 4
python -m scripts.outlast_rows data147 ctrl150.jsonl new150.jsonl new-x150.jsonl --workers 3
python -m scripts.paired_reserve_draws ctrl150.jsonl new150.jsonl new-draws150.jsonl --cold
python -m scripts.paired_reserve_labels ctrl150.jsonl new150.jsonl new-x150.jsonl new-labels150.jsonl
python -m scripts.paired_reserve_verify ctrl150.jsonl new150.jsonl verify150.jsonl --workers 4
python -m scripts.paired_reserve_report base150.jsonl x150.jsonl labels150.jsonl draws150.jsonl --weights coeff150.json --fresh ctrl150.jsonl new-x150.jsonl new-labels150.jsonl new-draws150.jsonl verify150.jsonl
python -m scripts.paired_reserve_replies --machine ctrl150.jsonl --workers 3
python -m scripts.paired_reserve_replies --machine ctrl150.jsonl --workers 3 --offset 8
python -m scripts.paired_reserve_frontier base150.jsonl pairs150.jsonl quick150.jsonl --workers 2
python -m scripts.paired_reserve_frontier ctrl150.jsonl new150.jsonl new-quick150.jsonl --workers 2
python - <<'PY'
from pathlib import Path
from scripts import paired_reserve_frontier as f, paired_reserve_report as r

def files(*args):
    return [Path(name + "150.jsonl") for name in args]

old = r.load(files("base", "x", "labels", "draws"), ["train", "history"])
new = r.load(files("ctrl", "new-x", "new-labels", "new-draws"), ["fresh"])
quick, recent = map(r.read, files("quick", "new-quick"))
f.check(old["train"], quick[:117])
f.check(old["history"], quick[117:])
f.check(new["fresh"], recent)
PY
```
