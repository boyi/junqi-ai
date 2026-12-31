# 131　暗子能绕路，还能吃掉师长吗？

**建议保留线上 119。** 1,152 局整局对照同分。相容变阵有翻盘，无法推断真人胜率。本次仅离线搜索，网络未变。

## 三盘值得摆出来的棋

- **129 第 60 局，第 78 手。** B2 的暗子从排长到军长都有可能。师长从 B1 硬攻在原阵很快就赢。第 23 套变阵上师长阵亡，后来司令在 B2 被兑掉，第 105 手丢旗。让司令先从 C3 进 C2 行营再攻，在这两阵都于第 82 手夺旗。两种多步搜索都能找到这一步。
- **129 第 89 局，第 51 手。** 军长从 D3 去 E2 后反复调动，第 71 手才轮到工兵出击。新搜索立即走工兵 J4 → I5，实战续以 I5 → B2、B2 → A2，75 手缩至 55 手。证明树覆盖 1,527 次对手应手。其他应手下最多要走 5 次己方棋，含第一手。宽松版本到第 57 手才找到胜路。
- **[130 第 99 局](TACTIC-130.md)，第 61 手。** 军长留在 B3，师长 C4 → B4。B1 的暗子若能绕过军长到 B4，只可能是工兵，不能再把它当成炸弹或军长计算战果。第 63 手夺旗。另在 126 第 4 局也能复现上回找到的修正。

## 怎样核验

从己阵、公开战史及军衔库存推断可能身份。用实际遮挡检验路线。普通棋子无法到达时，只有工兵能参与战斗。合并相同战果，保留相容的幸存军衔。每条可观察路径只准有一个己方决定。

可进入敌方前三排才启动。直接夺已知旗不干预，双旗位须能试探大本营。依次搜己方 2 至 4 步，第 5 步限已知旗位且敌子至多 12 枚。逐层预算 4,500、6,000、10,000、30,000，候选和应手均计数。所有分支均能夺旗或使对手无棋可走才接管。战报手数按双方合计。

Python 用原走法生成器与独立交战计算逐枝验算。树内忽略跨子库存关联及后续揭旗，可能多算防守。候选受距离、排序和预算限制，没找到不代表没有。双旗位仅合成测试触发。

## 开局对照

对手为带搜索的 061。每四局交叉同一敌阵、两种己阵及先后手。逐手核验旋转前后私有视角。改线从开局用两个座位重打，核对证明、棋谱与得分，计一局。多步树只计首次证明。另测 [130 单次补救](TACTIC-130.md) 和同预算但允许工兵路线套用其他军衔战果的宽松树。

|批次|局数|宽松确认|按军衔确认|新版实际改动|四种策略各自的胜 / 和 / 负|
|---|---:|---:|---:|---:|---|
|119 历史|640|58|75|4|306 / 62 / 272|
|128 历史|352|29|42|1|183 / 27 / 142|
|119 新阵|160|10|14|0|83 / 16 / 61|

胜、和、负计 1、0.5、0 分。三批每局同分，四局成组重抽 10,000 次所得配对差与 95% 区间均为 0 [0, 0] 个百分点，不能外推为棋力相同。单次补救改 2 局，宽松树改 3 局，按军衔改 5 局，后者快一局、慢一局，合计少 18 手。更早或同手更浅确认的 41 局中，把宽松树在相同起点和深度的预算加到 100,000，40 局仍未找到，1 局耗尽预算。

看新阵前锁定的版本见 `b9b75b2`。该版在 130 第 97 局第 201 手让连长撞雷。对方只剩旗和三颗地雷，原着排长 C2 → B3 就赢。复盘后补了一条规则，若对方所有可能身份都不能移动，直接沿用原着。重跑后只改变这一局的走法，另取消了 121 第 25 局宽松版在胜负已定时的确认。表中均为修正后的数字，修正没有再用独立新阵检验。

决策数从 49,497 降到 49,488。已知旗位窗口利用从 92 / 94 提高到 94 / 94。两边均未检出漏夺确定军旗、漏救确定威胁或可避免的两轮必败。空走后暴露棋子均为 34 次。另有走法可守两轮的 10 次中，9 次原着能防第三轮强攻，余下一次见 [129 第 123 局](TACTIC-129.md#被迫丢子与四轮防守)。不能直接判为白送。

## 固定战史，换阵重下

固定方案后用等权军衔匹配抽样，种子为 13101 加局号。核验战史与视角，恢复 119 先前计划，同阵换边复测。

|129 局号|相容阵|原版胜|新版胜|新版快 / 同 / 慢|分叉后原版 / 新版总手数|
|---|---:|---:|---:|---:|---:|
|89|24|24|24|24 / 0 / 0|592 / 120|
|60|24|23|24|6 / 2 / 16|157 / 148|

事后选取快慢各一例。48 次续弈只有两个决策点，抽样不代表真实布阵分布。

## 接手残局

从快速 061 自弈的前 4,096 对棋谱中，每对只看首个符合条件的公开前缀，不使用记录里的下一着、真实身份和最终分数来选。用首个合法走法排序，按军衔搜索能赢且宽松版在同样或更浅深度未能确认的有 984 对。依档案顺序取深度 2 的前 32 对和更深的前 48 对。接手时没有先前计划。

四种策略都是 80 胜。原版、单次补救、宽松树都用 310 手。按军衔的版本用 276 手，有 8 局走法不同，6 局更快、1 局相同手数、1 局更慢。79 局当场确认，第 1,050 对受走法排序影响，实际提案先耗掉预算，两手后才确认。固定深度 4 增加预算后，该局用 13,983 次检查找到胜路，超过原来的 10,000。

上述 8 个改线局面各抽 12 套相容阵，种子为 13102 加棋谱对编号（从 1 开始）。原版与宽松树均 87 胜 5 和 4 负，新版 96 胜。第 998 对救回两和，第 1,425 对救回三和两负，第 2,156 对救回两负。第 1,425 对变阵 1，团长回防吃 K3 仍丢旗，工兵 I2 → I1 → B2 → A2 可抢先赢。样本按新版已有胜路筛选，仅检验旧策略会不会放跑胜局。

## 复现

按仓库说明准备本地模型和开发环境，重新编译 Rust 扩展。在空输出目录或使用新文件名运行。棋谱、假想敌阵和模型文件不上传。

```sh
maturin develop --release
cargo test --locked --manifest-path engine/Cargo.toml
python -m pytest -q tests/test_route_attack.py tests/test_route_study.py
python -m scripts.formation_eval configs/formation121.json new.jsonl --strong --count 40 --workers 5 --seed 4501131 --split test
python -m scripts.route_eval fresh.jsonl --run 131 new.jsonl --workers 3
python -m scripts.route_report fresh.jsonl fresh-report.json --run 131 new.jsonl --workers 2
python -m scripts.gate_positions held.jsonl --seed 4500122 --count 4096 --workers 4
python -m scripts.route_cases held.jsonl cases.jsonl --workers 2
python -m scripts.route_pressure held.jsonl cases.jsonl pressure.jsonl --workers 3
python -m scripts.route_variants held.jsonl probe.jsonl --pressure cases.jsonl pressure.jsonl --count 12
python -m scripts.route_study short.html fresh.jsonl --run 131 new.jsonl --extra held.jsonl cases.jsonl pressure.jsonl
```

历史组使用 [129](TACTIC-129.md#复现) 和 [130](TACTIC-130.md#复现) 生成的对照文件，126 至 128 沿用 128 选中的分支。将文件名对应到下面的组名。只传 131 新阵时没有实际分叉，复盘需加入接手局。

```sh
set -- --run 127 held127.jsonl --run 129 baseline129.jsonl --run 121 full121.jsonl --run 122 strong122.jsonl --run 123 strong123.jsonl --run extra extra.jsonl --run 126 held126.jsonl --run 128 fresh128.jsonl --run 130 baseline130.jsonl --run 131 new.jsonl
python -m scripts.route_eval all.jsonl "$@" --workers 4
python -m scripts.route_report all.jsonl report.json "$@" --workers 3
python -m scripts.route_variants baseline129.jsonl variants.jsonl
python -m scripts.route_study review.html all.jsonl "$@" --extra held.jsonl cases.jsonl pressure.jsonl --variations baseline129.jsonl variants.jsonl
```

离线页的“试着拦截”在方案确定后另抽一套相容敌阵，列出这套阵中对手所有合法应手。练习只存己方初阵、公开事件、得分和说明。每条拦截练习路线均重放并旋转验证。
