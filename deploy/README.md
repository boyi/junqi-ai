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
