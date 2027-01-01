# 147 · 对方会用什么子，走到哪里？

[先选一手，再看 70 组对照复盘](http://51.79.229.74:8080/junqi/147.html) · [问题 #318](https://github.com/boyi/junqi-ai/issues/318) · [上一轮拦截](TACTIC-146.md)

预测对手更准了，保住大子也有效，但换成整局得分还没有稳定优势。继续用 140 对外执棋。本轮全部是机器对局，真人优势仍待自愿换边实战验证。

## 三盘棋

- **145 组第 19 局，第 17 手**。师长在 C5。原着 H4 → G5 把炸弹送上铁路，F5 → C5 吃师长后让出线路，G5 → C5 立即兑掉来子，49 手胜。改成 C5 → C4，对手转吃 J5，50 手负。模型对原着后师长遇险的估计为 59.8%，八次相容暗阵模拟全都预测到了大子被吃。即便识破威胁，撤退也会损失反击机会。
- **142 组第 80 局，第 10 手**。原着 J3 → J2，I1 → J1 吃掉师长后无法保证回吃，85 手负。改走 J1 → J2 把师长撤进营，28 手胜。网络估计遇险概率 48.1%，八次模拟全部漏判。
- **145 组第 108 局，第 12 手**。原着 F4 → E4。预警后改走 I5 → H4 保护另一枚师长，模型给其余大子的总风险只有 0.75%，结果 F5 → F4 马上吃掉未撤的师长。两条线都输。F5 来子可以是军长或司令，单凭公开信息就能排除这次改走。

[测试样本](../tests/rival147.json)只保存这三盘的己方半阵、先手和分叉前公开事件。网页展示原始预警试验的全部分叉，包括第三盘的失败，可切换两条完整路线。条形图是任一大子遇险的总概率，文字说明只针对预警目标。

## 对手模型

在带搜索的 140 对 061 上做监督学习。训练为 136 至 140b 的 896 局，共 40,596 个决策、2,026,317 个候选。开发为 141 和 141b 的 192 局、8,857 个决策。两批历史评估为 142 至 143b、144 至 145，各 320 局。另抽 147 的 16 组 64 局。每组共用一个对方半阵，交叉两种己方布局和先后手。按双方半阵及左右镜像检查分区。前两批在此前的研究里使用过，新批次单报。

[编码](../junqi/models/rival.py)只接收本方观测和公开历史。先求整套军衔数量、步法、战果相容的应手并集。工兵专属转弯只能分到工兵，军旗和地雷不能作为行动棋子。对每个候选将原有暗子先验在可行军衔上归一化。原有 46 维特征外加 10 维先验和 20 维交战、接应、行动痕迹与候选数特征。共享版在同一局面取同起点、同终点和全部应手的三种平均表示，连同自身表示交给预测头。每个行动和军衔组合的权重为先验乘以 exp(行动分数 + 军衔修正)，统一归一化。

[制表](../scripts/rival_rows.py)在候选生成后才读取实际应手和裁判军衔作标签，跳过无前一手的开局。损失为应手交叉熵加一半的条件军衔交叉熵。AdamW，学习率 0.003，批量 192，训练 15 轮。仅按开发损失选出第 15、14、14 轮。换边重建 80,830 个决策，逐项核对输入、动作和标签。军衔命中率衡量给定实际走法后对出动棋子的判断，不能解读成猜中全盘暗子。

|31,377 个评估决策|走法负对数似然|首选命中|前三命中|条件军衔命中|军衔 Brier|
|---|---:|---:|---:|---:|---:|
|083 旧应手头与原先验|2.158|33.66%|65.34%|47.03%|0.619|
|相同数据重训旧结构|2.118|34.63%|66.40%|47.03%|0.619|
|逐着联合预测|2.038|36.57%|68.91%|54.95%|0.541|
|候选间共享表示|1.962|37.71%|70.42%|54.98%|0.541|

按四局一组配对重采样 5,000 次。共享相对逐着的首选命中提高 1.13 个百分点，95% 区间 [0.75, 1.50]。条件军衔命中差的区间为 [−0.79, 0.82]。共享主要改善走法排序。仅看新 64 局，首选命中由旧头 31.87% 升到 36.41%，但在 964 次静走且有潜在危险的决策上，遇险 Brier 从 0.01401 变为 0.01461，略差。旧头只作预测对照，执棋对照始终为 140。

## 改走是否有用

[预警](../junqi/search/rival_save.py)在 140 拟静走时，逐格累计师长、军长或司令下一手被更大军官吃掉或被炸的概率。同级互兑和后续回吃不计。最高一格至少 40% 才尝试挪动该子。限安全候选先验前三，落点排除大本营和任何相容的此类吃子，全军大子剩余风险之和至多 8%。保留紧急防守、可证明的进攻和待执行计划，至少能守两轮，前三轮可证的防守深度不减少。每局只考虑第一次合格建议，之后交还原策略。以下为看评估结果前固定的方案。

|批次|改走|原胜和负|改后胜和负|净得分|得分率变化及 95% 区间，百分点|
|---|---:|---|---|---:|---:|
|历史一|35|161 / 27 / 132|168 / 28 / 124|+7.5|+2.34 [0, 4.69]|
|历史二|31|154 / 24 / 142|152 / 24 / 144|−2|−0.63 [−2.03, 0.78]|
|新 64 局|4|33 / 11 / 20|32 / 11 / 21|−1|−1.56 [−6.25, 3.13]|
|合计 704 局|70|348 / 62 / 294|352 / 63 / 289|+4.5|+0.64 [−0.64, 1.99]|

胜一分、和半分，按四局一组配对重采样 10,000 次。17 局改善，14 局变差，只准改同一枚棋的落点时改了 20 局，净少 1 分。70 次改走的下一手遇险从 34 次降至 1 次。所有改走从开局换边重打并核对完整棋谱，另在相容暗阵和双座位下核查 270 次输入。独立枚举应手、身份支持、概率和防守深度，换边不重复计分。

**复盘后新增的检查**。要求改后全部可行的遇险组合（来子起点、受袭格、军衔）是原着组合的子集。拒绝 143 组第 7、144 组第 17 和 145 组第 108 局的改走。三局均从开局换边重打，与原着一致。其余路线沿用已核验结果。保留的 67 次改走遇险从 33 次降到 0 次，拒绝的 3 局仍有 1 次遇险。总计 353 胜 63 和 288 负，净多 5.5 分，得分率变化 +0.78 个百分点 [−0.43, 2.06]。这是看过结果后的探索，需再用独立棋阵验证。

## 模拟与回吃

[同一局面的两手共用八套暗阵](../junqi/search/rival_draws.py)，种子仅依赖己方观测、公开历史和固定常数。重放历史确认战果，每次让带搜索的 061 只根据其本方观测作答并换边复查。模拟有抽样误差，依赖对手策略和暗阵分布。

- 在 146 第二批的 48 个拦截局面，保留快速棋前缀，改用带搜索的对手。原着后实际直攻 9 次，拦截后 14 次。083 头两侧 Brier 为 0.149、0.255，联合共享版 0.194、0.284，更差。八阵模拟为 0.115、0.146。第 13871 局拦截后，网络给直攻 58%，模拟中无人直攻，最常见的 J5 → H5 与实战相同。
- 在前两批 66 个原着上，单算被更大军官吃掉、来子仍在的情形，网络和模拟 Brier 分别为 0.166、0.148。实战 24 次被吃，9 次能用同一着应对该战果下所有可能军衔，只有 5 次实际立即吃回或兑掉。新批的 4 个原着中仅 1 次被吃，当场兑回。若对预警目标的每条此类吃子路径都能回吃就保留原着，历史两批会放弃 21 次改走的合计 2 分收益。
- 下一轮应比较守子、接应与保持先手的续弈价值。仅给保住大子奖励，会把主动引诱和无人保护的送子混在一起。

## 复现

沿用 [146 的棋谱和引擎](TACTIC-146.md#复现)、[083 的 reaction.pt](TACTIC-083.md) 和 140 的冻结模型。在仓库根目录运行，输出路径须未占用。原始棋阵、裁判信息和训练权重只留在本地。合并输入让制表程序能检查所有分区的镜像重叠。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_rival.py tests/test_camp_screen.py tests/test_challenge140.py
python -m scripts.formation_eval configs/formation121.json new147.jsonl --strong --count 16 --seed 4501147 --split test
python -m scripts.screen_control ctrl147.jsonl --runs 147 new147.jsonl
mkdir data147
cat strong.jsonl ctrl147.jsonl > all147.jsonl
python -m scripts.rival_rows all147.jsonl data147 train dev held late new
python -m scripts.rival_verify all147.jsonl data147 train dev held late new
for mode in basic local context
do
  python -m scripts.rival_fit data147 "$mode"
done
python -m scripts.rival_report data147 dev held late new
for step in rival_eval rival_audit
do
  python -m "scripts.$step" data147 strong.jsonl eval147.jsonl held late
  python -m "scripts.$step" data147 ctrl147.jsonl check147.jsonl new
done
python -m scripts.rival_blocks data147 --record eval147.jsonl held,late --record check147.jsonl new
set -- --record strong.jsonl eval147.jsonl held,late --record ctrl147.jsonl check147.jsonl new
python -m scripts.rival_preserve data147 "$@"
python -m scripts.rival_page data147 147.html "$@"
python -m scripts.rival_follow data147 strong.jsonl eval147.jsonl follow147.jsonl held late
python -m scripts.rival_follow data147 ctrl147.jsonl check147.jsonl follow-new147.jsonl new
```

```sh
compare_responses() {
  source_name="$1"
  screen_name="$2"
  shift 2
  python -m scripts.rival_camp data147 "$source_name.jsonl" "$screen_name.jsonl" "$source_name-camp147.jsonl" "$@"
  python -m scripts.rival_samples "$source_name.jsonl" "$screen_name.jsonl" "$source_name-camp147.jsonl" "$source_name-samples147.jsonl" "$@"
}
compare_responses strong reg146
compare_responses pilot pilot-screen --fast 4500146 2048
compare_responses reserve reserve-screen --fast 4502146 8192
```
