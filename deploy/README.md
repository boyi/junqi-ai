# 在 /junqi/ 下提供人机对局

`static_site.py` 在 Python 标准库静态文件服务器上增加了 `POST /junqi/api`，仅转发到本机推理服务。HTTP/1.1 连接空闲超时 60 秒。浏览器可以在连续走棋时复用连接。推理服务仍使用独立的本机短连接。

开局默认沿用本浏览器上次确认的己方布阵，换边时保持玩家眼中的相对位置。点击「随机重排」可换一套。浏览器仅在 `junqi-formation-v1` 中存放己方 30 个格子的兵种编号。评估仍逐局自愿参加。复盘、实战走子和对方布局都不会改写该布阵。

更新页面时同步更新 `static_site.py`。新版推理服务直接接受 `new.formation`。对旧版服务，代理只在新建的布阵阶段使用新令牌在本机执行合法交换，不需要重启已有的推理服务。双局挑战中，困毙一方本局得 0 分，对手得 1 分。每局结果与两局总分分开展示。

## 本地验证

在仓库根目录按 [README](../README.md) 构建，激活虚拟环境。以下命令生成 64 局示例棋谱供复盘和检查脚本使用。已有相同实验时跳过第一条命令。

```sh
python -m junqi.duel --agent-a junqi/web/tactical.pt --agent-b rule --games 64 --seed 10001 --out experiments/TACTIC-001-vs-rule
python -m junqi.dashboard --port 18821
```

另开终端，准备一个只有公开页面的静态目录。不要把仓库根目录或实验目录作为静态目录。

```sh
site=$(mktemp -d)
mkdir "$site/junqi"
cp junqi/web/index.html "$site/junqi/index.html"
python3 deploy/static_site.py 8080 --bind 127.0.0.1 --directory "$site"
```

打开 [本机子目录页面](http://127.0.0.1:8080/junqi/)，或另开终端运行 `python3 deploy/check.py 127.0.0.1 8080`。此检查会新开两局并验证连接复用、来源检查、双方走棋、暗子遮蔽和示例复盘。

## 运行说明

- `junqi-ai.service` 是可选的 systemd 用户服务示例，使用前按安装位置调整工作目录和虚拟环境路径。
- 此示例按连接使用的 IPv4 地址和端口验证 Host 和 Origin。访问时使用实际地址。接入域名或 TLS 代理时，需要把校验调整为所用的可信外部来源。
- 重启推理服务会清空当前对局。自愿评估的记录单独保存在私有目录，配置见 [README](../README.md)。已结束对局通过浏览器内存中的初始布阵与公开事件回放，只有在终局后开启全知视角时才请求双方真实布阵。
- 安装 016 后可运行 `python3 deploy/check.py 127.0.0.1 8080 --expect TACTIC-016`，同时检查页面和模型列表，防止在模型缺失时误测旧版。检查不参加评估。
- 安装实验版 020 后可另运行 `python3 deploy/check.py 127.0.0.1 8080 --expect TACTIC-020`，指定它执两种颜色应答并检查复盘。普通首页保留 016 优先级。

## 独立的 114 换边挑战

114 使用 061 基础策略、113 收官网络和 114 进攻排序，关闭额外补查。先在独立版本目录构建本版 Rust 扩展，放入本地的 `junqi/web/tactic061.pt`。启动时按 `configs/challenge114.json` 核对三个文件。缺失或不一致会停止启动。每局单独保存计划，策略只接收己方初阵、执方、先手和公开记录。

1. 用 `python -B -m junqi.challenge114` 在回环地址的 18822 端口启动，或配置 `junqi-114.service`。保留原推理进程及其版本目录。
2. 给新版 `deploy/static_site.py` 增加参数 `--challenge-114`，只新增 `POST /junqi/114/api`。先在临时端口测试，确认原入口和新接口均可用后切换静态服务。
3. 将 `junqi/web/index.html` 单独发布到静态站的 `junqi/duel-114.html`。如需在已有首页增加入口，运行 `python deploy/duel_link.py --add-114 "$site/junqi" "$staged"`，核对差异后替换首页。回退时先恢复原首页和静态服务配置。
4. 用“不参加，直接开局”验证线上对局。自动测试参评逻辑时必须指定临时的 `JUNQI_STUDY`。实战资料默认保存在私有目录 `~/.local/state/junqi-ai/volunteers114`。在相同版本目录和环境执行 `python -B -m junqi.challenge114 --summary`，只汇总代码和权重一致的自愿对局。

每局独立选择参评。下一局换执方和先后手，双方重新布阵。匿名浏览器不等于独立棋手，公开入口也无法核实身份。报告同时列出先后手、同浏览器两种先后手成绩与将未完局按 AI 负处理的保守下界。该下界假定不同浏览器组独立，不能仅凭自选样本推断对所有真人的优势。

## 独立的 119 双局挑战

[和 119 换边下两局](http://51.79.229.74:8080/junqi/duel-119.html) · [五盘机器棋复盘](http://51.79.229.74:8080/junqi/119.html) · [119 如何判断地雷](../docs/TACTIC-119.md)

每局由本人选择是否参加评估，选择不参加也能正常下棋和回看。在线页面使用未加密的 HTTP。

保留普通站、061 和 114 的后端、静态页面与统计目录。每次用独立版本目录，在静态站点目录外安装。需要同一版本的 Rust 扩展、Python 源码、`scripts/duel_report.py` 和四份冻结文件。061、113、114 的文件与 114 挑战一致。按 [119 实验说明](../docs/TACTIC-119.md) 下载完整模型到 `experiments/choice119.pt`。服务启动前核对 `configs/challenge119.json` 中的四个摘要，模型缺失或不匹配会终止启动。

1. 在版本目录执行 `python -B -m junqi.challenge119 --summary`，检查配置与权重。用 `deploy/junqi-119.service` 或 `python -B -m junqi.challenge119 --port 18823` 启动独立的回环服务。不要让静态服务器读取版本或记录目录。
2. 备份首页与原静态服务参数。保留已有选项，给新版 `deploy/static_site.py` 增加 `--challenge-119`。仅将 `POST /junqi/119/api` 发往 18823。先用临时端口验证三个后端，再在无进行中请求时切换静态代理。原推理进程继续运行。
3. 将 `junqi/web/index.html` 另存为静态目录下的 `junqi/duel-119.html`。用 `python deploy/duel_link.py --add-119 "$site/junqi" "$staged"` 生成带新入口的首页，检查差异后原子替换。回退时恢复首页，待正在进行的 119 棋局结束后再移除专属页面、路由选项和进程。不要删除评测记录。
4. 公网检查选“不参加，直接开局”。测试报名和计分时，给本地或隔离的测试进程设置临时 `JUNQI_STUDY`。每局需重新选择。正式记录默认写入 `~/.local/state/junqi-ai/volunteers119`，只在服务器本地核对。不要提交棋谱、匿名编号或令牌。

### 对局核验与解读

使用线上相同版本、引擎和记录目录，执行 `python -B -m junqi.challenge119 --summary`。这个离线检查会重新调用策略，可能显著慢于单次走棋。筛选自愿标记、版本、规则和权重一致的记录后，裁判检查每盘走法、战果与终局。策略只收到己方初阵、先手、执方和截至当前的公开历史。两个方向分别保留跨步计划。有一手与实际落子不符就停止报告。换边重放不重复计分，只核对方向一致性。

报告中的胜负均从 AI 视角计算，和棋半分。`audit.verified_games` 与 `audit.verified_ai_moves` 为通过双向核对的盘数和 AI 着数，空样本时计数项可能省略。`matched_score` 比较同一浏览器、同一开局颜色为先手、双方执色均有完局的分组。没有保存配对标识，不能认定为连续的两盘。`balanced_score` 保留未完局和只玩单边的浏览器，未完成和缺失的另一执方均按 AI 零分，先在每组内对两边等权，再对同一浏览器的各先手颜色等权，最后对浏览器等权。

`balanced_lower95` 是固定分析时点、浏览器组独立假设下的单侧下界。反复查看后挑一个有利的时点无法维持同一置信水平。自愿样本无法保证玩家身份、水平或代表性，浏览器数也不等于人数。机器测试、换边重复和其他版本的实战均不能计作 119 的真人胜局。

## 独立的 140 双局挑战

140 和 119 使用相同的四份冻结文件，服务按 `configs/challenge140.json` 重新核验。使用这个版本的 Rust 扩展、Python 源码和脚本。把版本目录和棋谱目录放在静态站点之外，保持 061、114、119 的页面、路由、进程和统计不变。

1. 在独立版本目录运行 `python -B -m junqi.challenge140 --summary`。使用 `deploy/junqi-140.service` 或 `python -B -m junqi.challenge140 --port 18824` 启动回环服务。私有记录默认在 `~/.local/state/junqi-ai/volunteers140`。测试报名时用隔离进程和临时的 `JUNQI_STUDY`。
2. 在暂存目录复制旧首页为 `index.html`，复制 `junqi/web/index.html` 为 `duel-140.html`，按 [140 的复现步骤](../docs/TACTIC-140.md#复现) 生成 `140.html`。执行 `python deploy/duel_link.py --add-140 "$stage" "$newhome"`。它只接受已经有 119 邀请的首页。
3. 备份旧首页和代理配置。在临时端口验证新版 `deploy/static_site.py`，保留已有参数，追加 `--challenge-140`，只转发 `POST /junqi/140/api` 到 18824。空闲时切换 8080 的静态代理，核对原各版本的访客棋局能继续。再将两个新页面放到 `/junqi/` 下，原子替换首页。公网检查只试玩。回退时先恢复原首页，140 在途对局结束后再下线其余页面、路由和服务，保留私有记录。
4. 使用同一版本、权重及记录目录运行 `python -B -m junqi.challenge140 --summary`。统计方法与 119 一致，另行核验 140 的跨步防守计划。仅分享汇总数字。未结束、未配对和空样本的解释见上节。

### 在已有挑战旁开放 180

这部分只改网站，后端使用 [#385](https://github.com/boyi/junqi-ai/issues/385) 的独立发行目录。保留既有主页、旧版对局页和所有旧对局进程。网站分支基于 [#339](https://github.com/boyi/junqi-ai/pull/339)，不要用后端源码里的 HTML 或静态代理覆盖网站。

1. 先核对后端发行目录、冻结权重和引擎，单独启动 180 服务，检查回环端口 18825 仅列出 TACTIC-180。180 的报名和统计使用独立目录。只在隔离测试目录中模拟报名。
2. 在临时目录复制**线上**的 `index.html`，将本分支的 `junqi/web/index.html` 复制为 `duel-180.html`。运行 `python -B deploy/duel_link.py --add-180 "$tmp" "$tmp/home.html"` 生成待发布首页。脚本会拒绝缺少旧邀请或重复添加的页面。
3. 先在回环地址试运行本站代理，保留已有选项并增加 `--challenge-180`。核对主页与各版本挑战的新建、沿用布阵、换边及试玩，不勾选报名。新路由仅接受 `/junqi/180/api`，未开启时返回 404。
4. 切换共享代理前备份原启动参数、文件及摘要。核对其他站点、旧棋局续走与新版本目录后，先发布挑战页，最后原子替换主页。回退时先恢复旧主页，保留在途棋局使用的进程、页面和路由，待对局结束后再撤下。保留所有自愿记录。

### 182 独立双局挑战

[182 引擎](https://github.com/boyi/junqi-ai/pull/392)与网站来自不同版本目录。使用引擎仓库的 `configs/challenge182.json` 及匹配的冻结权重、Python 源码、Rust 源码和编译扩展。网页和代理用本网站版本。不要公开代码、权重或评估数据所在的目录。

1. 在引擎目录中运行 `python -B -m junqi.challenge182 --summary`，核对版本后运行 `python -B -m junqi.challenge182 --port 18827`。只监听回环地址，默认报名目录为 `~/.local/state/junqi-ai/volunteers182`。临时测试使用独立进程和单独的 `JUNQI_STUDY` 临时目录。
2. 在网站目录中运行 `python3 -B -m deploy.private182`，只监听 `127.0.0.1:18828`。用同一台机器上的浏览器打开 [182 双局挑战](http://127.0.0.1:18828/junqi/duel-182.html)。这个入口仅读取网站的 `junqi/web/index.html`，只转发 `POST /junqi/182/api`。普通首页、旧版和共享代理无需切换。
3. 若上述两个进程都在远端，可在个人电脑上运行 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18828:127.0.0.1:18828 HOST`，把 `HOST` 换成有权访问的服务器。保持连接，使用同一地址和端口。切换浏览器、主机或端口会使用不同的浏览器存储，布局和匿名编号不会自动迁移。
4. 两局都应由本人操作。每局都可选择试玩或自愿报名。第一局结束后可用“回看本局”复盘，退出复盘后选择“换边下第二局”。在同一标签页中完成两局，第二局先检查或微调己方布阵。对局令牌保存在页面内存中，刷新会重新开局。远端断线后可先恢复连接，再在页面提示时点击“重新同步”。
5. 在引擎目录和同一报名目录下运行 `python -B -m junqi.challenge182 --summary` 核验完局和换边统计。只分享汇总。独立入口停用时先等在途棋局结束，然后关闭预览和引擎进程，保留自愿记录。

共享站点的 `--challenge-182` 是独立开关，默认关闭。开启时只增加 `POST /junqi/182/api`，对局页需单独发布为 `/junqi/duel-182.html`。本机预览不需要该开关。

### 184 独立双局挑战

在[引擎 184](https://github.com/boyi/junqi-ai/pull/396) 的目录核对 `python -B -m junqi.challenge184 --summary`，再运行 `python -B -m junqi.challenge184`，回环端口 18829。正式自愿记录目录为 `~/.local/state/junqi-ai/volunteers184`，临时报名测试必须指定不同的 `JUNQI_STUDY`。

在网站目录用 `python3 -B -m deploy.private182 --version 184` 提供[本机 184 挑战页](http://127.0.0.1:18830/junqi/duel-184.html)。远端运行时可用 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18830:127.0.0.1:18830 HOST`。每个实例仅提供指定版本的页面和接口。省略版本仍是 182。两者可以同时运行，不会给共享代理或首页增加 184 入口。不同端口使用各自的布局和浏览器编号。请在同一个标签页完成两局，分别选择是否参加评估。

### 188 独立双局挑战

先在[引擎 188](https://github.com/boyi/junqi-ai/pull/407) 目录核对 `python -B -m junqi.challenge188 --summary`，再用 `python -B -m junqi.challenge188` 仅监听本机 18831。自愿评估单独存放在 `~/.local/state/junqi-ai/volunteers188`。自动化对局用独立实例和临时 `JUNQI_STUDY`，不得混入真人样本。

在网站目录运行 `python3 -B -m deploy.private182 --version 188`，打开[本机 188 挑战页](http://127.0.0.1:18832/junqi/duel-188.html)。远端运行时可通过 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18832:127.0.0.1:18832 HOST` 访问。仅提供 188 页面及其同源接口，不修改共享站点和旧挑战。两局请在同一标签页完成，每局均可自行决定是否参加，浏览器会在这个端口单独保存布阵。

### 190 独立双局挑战

[190 的攻旗搜索](https://github.com/boyi/junqi-ai/issues/411)使用己方布阵和公开战果。只有在旗位已确定、所有可能回击都有获胜后续时，才用这项搜索接手。军旗位置有时可以根据另一座本营的交战推出，棋面仍可能显示问号。

在引擎版本目录执行 `python -B -m junqi.challenge190 --summary` 校验权重。运行 `python -B -m junqi.challenge190` 启动本机 18833 端口上的独立棋手。在网站版本目录运行 `python3 -B -m deploy.private182 --version 190`。预览只提供 [190 双局对战](http://127.0.0.1:18834/junqi/duel-190.html) 和该版本的接口。

两个服务都在远端时，在个人电脑运行 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18834:127.0.0.1:18834 HOST` 并保持连接。将 HOST 替换成服务器名。两局使用同一个标签页，第一局结束后可复盘、换边和调整布阵。每局单独选择是否参加评估，试玩不计分。默认报名目录为 `~/.local/state/junqi-ai/volunteers190`。只在服务器端查看汇总，自动测试使用独立进程和临时 `JUNQI_STUDY` 目录。

### 191 独立双局挑战

[191 的防守复查](https://github.com/boyi/junqi-ai/issues/415)针对已确认的工兵拆雷和后续接应。先在引擎目录运行 `python -B -m junqi.challenge191 --summary` 核验权重，再用 `python -B -m junqi.challenge191` 启动本机 18835 端口的棋手。在网页目录运行 `python3 -B -m deploy.private182 --version 191`，只开放本机 18836 上的 [191 换边挑战](http://127.0.0.1:18836/junqi/duel-191.html) 和对应的 `/junqi/191/api`。共享站点默认不转发该接口。

远端部署时在个人电脑运行 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18836:127.0.0.1:18836 HOST`，将 HOST 换成实际服务器名。两局使用同一标签页，每局单独选择是否参加。自愿记录默认保存在服务器的 `~/.local/state/junqi-ai/volunteers191`。自动化测试用另一套实例并指定临时 `JUNQI_STUDY` 目录。正式服务只用访客模式做自动检查。

### 共享站点可选的 191 入口

先准备只监听回环的 191 引擎。用户服务模板 `deploy/junqi-191.service` 中的 `challenge-191` 目录应指向已核验版本。如果预览已经占用同一个棋手端口，直接复用该进程。两个页面使用同一套评估记录。

将当前含 119、140 入口的 `junqi/` 目录复制到非公开临时目录 `site/junqi/`。将本版 `junqi/web/index.html` 复制为其中的 `duel-191.html`，在临时目录运行以下命令。将 WEB 设为网站代码库的绝对路径。

```sh
python3 "$WEB/deploy/duel_link.py" --add-191 site/junqi index.next
mv index.next site/junqi/index.html
python3 -I "$WEB/deploy/static_site.py" 19838 --bind 127.0.0.1 --directory site \
  --challenge-114 --challenge-119 --challenge-140 --challenge-191
```

验证普通对局、旧版和 191 访客入口。启用时备份原先的代理启动配置与页面到站点目录之外，保留已有监听地址、站点根目录和挑战参数，增加 `--challenge-191`。在空闲时切换静态服务，确认新接口就绪后再依次发布挑战页和首页。普通对局仍用原来的引擎。回退时先恢复首页，等已有 191 对局结束后撤下新页面并恢复原代理。切换代理无需重启棋手进程。
