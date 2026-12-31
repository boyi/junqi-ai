# 在 /junqi/ 下提供人机对局

`static_site.py` 在 Python 标准库静态文件服务器上增加了 `POST /junqi/api`，仅转发到本机推理服务。HTTP/1.1 连接空闲超时 60 秒。浏览器可以在连续走棋时复用连接。推理服务仍使用独立的本机短连接。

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
