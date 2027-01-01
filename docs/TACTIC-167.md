# 167　炸弹让出铁路以后

[问题 #359](https://github.com/boyi/junqi-ai/issues/359) · [上一轮](TACTIC-166.md) · [真人换边](http://51.79.229.74:8080/junqi/duel-140.html)

**暂留线上 140。** 搜索改善了应手预测，但按预测挑选机会未超过简单的全让路。

## 从旧棋学习

166 第 219 局第 12 手，炸弹 G5→H4 后，旅长下一手可从 I5 吃 D5。直炸第 63 手输，让路第 144 手赢。163 至 166 共 2,048 个角色有 2,807 次炸向非大本营暗子。排除急着、探旗等后，492 次有进营让路机会，其中 157 次目标在敌方半场且没动过。赛后查得 97 枚至多营长，9 枚军长或司令。

[候选](../junqi/search/handoff.py)须让原本打不到的团长至司令打到同一目标，保留守旗三轮等检查。每个角色只考虑首个合格机会。拒绝或执行后都交还 140。用己方初阵和公开记录抽 12 套相容暗阵，原着和让路共用。双方按各自观察行动。[推演](../junqi/search/handoff_forecast.py)先用应手网络或空计划 140 走两手，再用冻结策略推到第 12 手。只用假设暗阵模拟及估值，不读取实战暗阵。

[岭回归](../junqi/models/handoff.py)用两路终局分差做标签。输入含静态信息、目标留下、军官接手、吃赢、未被立即换掉、对手吃赢等概率，双方首次活着到旗口或夺旗的速度差变化，第 4、12 手估值差。正预测才改走。旧谱整批留一，最后用全部旧谱拟合。新批 31 个局面接手 9 次，搜索将接手概率的 Brier 分数从 0.2484 降至 0.1414。

## 对冻结 140 的整局比较

两批新阵各 64 组，每组 3 套初阵配成两对，互换先手和棋手。胜、和、负分别计 1、0.5、0。旋转棋盘换物理座位重下核对，不重复计分。新批基准各为 256 分，旧谱为 1,024 分。下表为改走次数及净增分。末行为看到 167 后增加的对照。

|策略|旧谱|167|167b|
|---|---:|---:|---:|
|全让路|138 / +10.5|31 / +5.5|40 / +2.5|
|预计接手站住概率至少一半|9 / +3.5|5 / 0|—|
|第 12 手估值上升|78 / +7.5|18 / +4.5|—|
|静态|110 / +9|24 / +3.5|—|
|快速|107 / +8|24 / +4.5|—|
|搜索，主方案|100 / +8.5|21 / +2.5|—|
|快慢都同意|93 / +8.5|21 / +2.5|—|
|保留确定的司令交换|137 / +11|29 / +6.5|40 / +2.5|

主方案 167 得 238 胜 41 和 233 负。按组重抽 10,000 次，得分率差 95% 区间为 −0.29 到 +1.37 个百分点。全让路为 +0.10 到 +2.15。多项比较未校正。全部 31 个决策各换 12 套相容暗阵并重建两席观察。首套两席重算七项选择，主方案独立从开局重下，均一致。含两套推演的单次决策 CPU 时间中位数 6.46 秒。

第 190 局第 6 手让路后军长吃旅长，挡住师长回吃，负转胜。第 203 局第 5 手军长攻 F1 阵亡，已能确定目标是司令。第 7 手原本能用炸弹换司令，改走进营后胜转负。[修正](../scripts/handoff_contest.py)仅在已确认司令且接手者全低于司令时保留原着。167b 两版相同，231 胜 55 和 226 负，区间 −0.68 到 +1.66 个百分点。未触发司令例外，无法独立验证这一修正。第 84 局让路后师长吃掉营长，己方却在第 44 手被夺旗。原版第 49 手先夺旗。

## 接手会丢掉什么

[多走一步](../scripts/handoff_continue.py)在全让路后，仅替换下一手空步。目标未走、无紧急任务和既有计划、重抽 12 阵至少 6 阵能吃赢才考虑。163 和 163b 的 9 次攻击在第三轮守旗检查预算为 1.6 万时均未通过，放宽到 100 万时均通过。8 次吃赢、1 次同归于尽，合计只改善 0.5 分。167 多改 5 次，多得 0.5 分。

163 第 65 局抢吃连长，另一翼师长被吃。163b 第 115 局吃排长后被刚移动的炸弹兑掉。检查上一步敌子能否吃掉接手者或原本准备移动的军官能标出两例，也标出了获益局。对得分变化的 4 例各重抽 12 阵，从第二次决策开始清空双方计划，换边打完两路。强行接手得 28 分，原来 36 分。第 115 局吃赢 10 次，其中 8 次被立即反吃。

sg3 的 114 有 8 局授权完局，来自一个浏览器，AI 3 胜 5 负。313 次决策中仅 1 次可让路攻击对方半场的未动暗子，140 从空计划重算未选该进攻。119、140 仍为 0 局，不能推断真人优势。

## 复现

按 [166](TACTIC-166.md#复现) 准备环境、权重及 D163 到 D166。仅在授权主机运行 `python -m scripts.handoff_shadow "$VOLUNTEERS114"`，输出只含汇总。

```bash
set -eu
d=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_handoff.py
run_handoff() { python -m "scripts.handoff_$1" "${@:2}"; }
set -- "$D163/base" "$D163/confirm" "$D164/base" "$D165/base" "$D166/base"
run_handoff audit "$@"
run_handoff trial "$d/old" "$@" --workers 3
run_handoff features "$d/xold" "$@" --workers 2
run_handoff score "$d/old" "$d/xold" "$@" --fit "$d/heads" >"$d/old-report"
head -n 512 "$d/old" >"$d/pilot"
run_handoff continue "$d/extended" "$d/pilot" "$D163/base" "$D163/confirm"
run_handoff resample "$d/draws" "$d/pilot" "$d/extended" "$D163/base" "$D163/confirm"
run_handoff contest "$d/modold" "$d/old" "$@"
python -m scripts.reexposure_games "$d/base" --handoff
run_handoff trial "$d/new" "$d/base" --workers 4
run_handoff features "$d/xnew" "$d/base" --workers 2
run_handoff score "$d/new" "$d/xnew" "$d/base" --test "$d/heads" >"$d/report"
run_handoff verify "$d/base" "$d/new" "$d/xnew" "$d/heads" "$d/verify"
run_handoff continue "$d/second" "$d/new" "$d/base" --workers 3
run_handoff contest "$d/modnew" "$d/new" "$d/base"
python -m scripts.reexposure_games "$d/extra" --contest
run_handoff trial "$d/extra-trial" "$d/extra"
run_handoff contest "$d/contest" "$d/extra-trial" "$d/extra"
```
