# ModelView Studio 部署与新环境验收

本文覆盖本地开发、前端构建产物预览、前后端拆分部署，以及在干净数据目录上的端到端验收。
ModelView Studio 面向本机 / 内网评测环境；**不要把它当作面向公网的多租户沙箱**。

## 1. 环境要求

- Python ≥ 3.11 与 [uv](https://docs.astral.sh/uv/)
- Node.js ≥ 22.12 与 pnpm 12
- 浏览器（交互）与 Playwright / Chromium（自动化验收）
- 后端锁定 PyTorch 2.16、Safetensors 0.8；`uv sync` 从 `uv.lock` 安装

## 2. 本地开发

一键启动（推荐本地开发）：

```bash
./start.sh
```

它同时启动后端 `127.0.0.1:8000` 与前端 `127.0.0.1:5173`，打印访问地址，按 Ctrl+C 同时停止。
5173 被占用时会自动改用 5174–5180 的首个空闲端口；也可用
`MODELVIEW_FRONTEND_PORT=5175 ./start.sh` 指定前端端口。

也可以分两个终端手动启动：

```bash
# 仓库根目录
uv sync
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 另一个终端
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 <http://127.0.0.1:5173/library>。Vite 把同源 `/api` 代理到
`http://127.0.0.1:8000`。健康检查是 `GET /api/health`，交互式 OpenAPI 在 `/docs`。

模型库顶部有 **内置示例模型** 区（Transformer Demo、TinyTextModel v1/v2、TinyAttention、
TinyMoE、TinyMultimodal、TinyJEPA World Model 七个）。它们是仓库 `examples/` 下的真实文件，无需网络下载：
点击「载入并查看」后 `POST /api/examples/{slug}/import` 会复制到 `MODELVIEW_DATA_DIR` 并把
状态写进 SQLite，随后走标准解析流程。确定性 id（`example-<slug>`）保证重复点击不重复建档，
删除后可以再次载入。接口 `GET /api/examples` 返回目录与 `imported_model_id`。

## 3. 构建产物预览（本机验证）

```bash
cd frontend
pnpm build
pnpm preview --host 127.0.0.1 --port 4173
```

`vite preview` 同样把 `/api` 代理到 8000。若要把前端交给独立的静态服务器，在构建时设置
`VITE_API_BASE=https://api.example.internal`（留空则使用同源 `/api`）。注意：后端 CORS
默认只允许 `http://localhost` / `http://127.0.0.1` 的任意端口（`allowed_origin_regex`），
跨域域名需要在 `backend/core/config.py` 的 `Settings.allowed_origins` 或
`allowed_origin_regex` 中显式加入白名单；推荐用同源反向代理，避免跨域设置。

## 4. 前后端拆分部署

后端示例（单进程验收 / 小团队内网）：

```bash
export MODELVIEW_DATA_DIR=/srv/modelview/data
export MODELVIEW_PARSE_TIMEOUT_SECONDS=360
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

前端把 `frontend/dist` 作为静态目录，Nginx 示例：

```nginx
server {
  listen 8080;
  root /srv/modelview/frontend/dist;
  index index.html;

  location /api/ {
    proxy_pass http://127.0.0.1:8000;
    proxy_read_timeout 60s;
  }

  location / {
    try_files $uri /index.html;
  }
}
```

注意：

- `MODELVIEW_DATA_DIR` 必须可写，保存 SQLite、上传 artifacts、Model IR 与 Trace JSON。
  备份或迁移时整体复制该目录即可；不要备份到 Web 根目录。
- 上传的 Python 只在独立 worker 子进程中导入，带超时；`.pt` 以
  `torch.load(weights_only=True)` 读取。子进程隔离不是完整安全沙箱；公网 / 多租户必须再加
  容器、无网络、只读文件系统与资源配额。
- 前端 workspace 快照保存在浏览器 `localStorage`（`modelview.workspace.v1:<modelId>`），
  不会随后端数据迁移；SVG / PNG / 结构 JSON 导出在浏览器本地完成。
- 后台解析任务与 in-process worker 面向单机验收；需要 HA / 队列 / 鉴权时请在外层补齐，
  当前项目没有账号系统，不要公开绑定到公网。

可配置环境变量（与 README 一致）：

| 变量                              | 默认                    | 说明                                                  |
| --------------------------------- | ----------------------- | ----------------------------------------------------- |
| `MODELVIEW_DATA_DIR`              | `backend/data`          | 元数据、模型 artifacts、IR、Trace 的根目录            |
| `MODELVIEW_MAX_UPLOAD_BYTES`      | 1073741824              | 单模型上传文件合计上限（1 GiB）                                |
| `MODELVIEW_PARSE_TIMEOUT_SECONDS` | 360                     | 解析 / Trace 子进程超时（秒）                         |
| `MODELVIEW_LOG_LEVEL`             | INFO                    | 后端日志级别                                          |
| `MODELVIEW_HUB_TIMEOUT_SECONDS` | 20 | Hub 仅架构导入的 HTTP 超时（秒） |
| `MODELVIEW_HUB_MAX_METADATA_BYTES` | 33554432 | config / index 元数据读取上限 |
| `MODELVIEW_HUB_HF_ENDPOINTS` | huggingface.co,hf-mirror.com | Hugging Face 端点（失败自动尝试下一个） |
| `MODELVIEW_HUB_MODELSCOPE_ENDPOINT` | https://www.modelscope.cn | ModelScope 端点 |
| `VITE_API_BASE`                   | 空                      | 构建时 API 基础 URL；空则同源 `/api`                  |
| `MODELVIEW_BACKEND_URL`           | `http://127.0.0.1:8000` | Vite dev/preview 的 `/api` 代理目标（启动前端时读取） |

## 5. 干净数据目录上的完整验收

以下流程从空的数据目录与空浏览器状态开始。需要先准备本地 Playwright / Chromium；
现有脚本在无头 Chromium 的 SwiftShader WebGL 下也验证了 Three.js 场景。

```bash
# 1) 干净后端数据目录
export MODELVIEW_DATA_DIR="$(mktemp -d /tmp/modelview-e2e.XXXXXX)"
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 2) 另一个终端：前端（dev 或先 pnpm build 再 pnpm preview）
cd frontend
pnpm dev -- --port 5174

# 3) 第三个终端：从导入一直跑到分析、对比与导出
cd ..
export MODELVIEW_BASE_URL=http://127.0.0.1:5174
export MODELVIEW_API_URL=http://127.0.0.1:8000
export PLAYWRIGHT_PATH="$HOME/.npm-global/lib/node_modules/playwright"
for name in smoke pytorch three architectures trace analysis compare examples scene3d-explorer; do
  node "tests/e2e/$name.cjs" || exit 1
done
```

顺序说明：

| 脚本                   | 覆盖路径                                                            |
| ---------------------- | ------------------------------------------------------------------- |
| `smoke.cjs`            | ONNX 上传 → 解析 → 深浅主题与持久化 → 3D/2D → 删除与失败重试        |
| `pytorch.cjs`          | PyTorch 代码 / 配置 / 权重导入 → 源码映射 → 版本切换 → 3D 交互      |
| `three.cjs`            | 3D 阶段体积、图层、外观、阶段双击拆解、2D ↔ 3D、相机操作            |
| `architectures.cjs`    | MoE 与多模态两个架构样例的 UI 导入与 3D 渲染                        |
| `trace.cjs`            | 真实 Forward Hooks Trace → GSAP 播放 → 刷新后离线回放               |
| `analysis.cjs`         | 参数核对 / Shape / 激活 / Embedding / Attention 热力图 / 报告下载   |
| `compare.cjs`          | 同模型 v1/v2 对比、2D/3D 差异、SVG/PNG/JSON 导出、工作区恢复        |
| `examples.cjs`         | 七个内置示例卡片、一键载入解析、工作区打开、已载入状态与幂等        |
| `scene3d-explorer.cjs` | 3D 五模式控制栏、显示开关、拆解递进、Tensor 统计、分支与 Trace 步进 |

`compare.cjs` 上传的是仓库自带的
`examples/pytorch_demo` 与 `examples/compare_demo_v2`，所以不需要额外训练数据。
2026-12-25 在空 `MODELVIEW_DATA_DIR`、空浏览器存储下按此顺序运行，九套脚本全部通过；
另以 `pnpm build` 的 static `dist` + `vite preview` 对新构建做本机冷启动检查。

### 可选真实架构验收

`tests/test_real_models.py` 使用官方 `transformers` 的 BERT（12 层）/ T5（6+6 层）与
官方 `torchvision` 的 ResNet-50 类；未安装依赖时自动 skip。它不是默认运行依赖，需要时：

```bash
uv pip install transformers torchvision
.venv/bin/python -m pytest tests/test_real_models.py
```

截至 V1.0 RC：ResNet-50 是完整 FX 图验收；BERT / T5 触发 `FX_TRACE_FAILED` 并显式回退
模块树（0 edges），所以只验收模块层级 / 参数 / Trace。真实 ReactionT5、Uni-Mol 权重仍未
验收；这些边界见 [rc-acceptance.md](rc-acceptance.md)。

## 6. 快速故障排查

- 前端请求 `/api` 得到 404 / 连接拒绝：确认后端在 `127.0.0.1:8000`，或把 Nginx 的
  `/api/` 代理到实际后端；拆分部署时正确设置 `VITE_API_BASE` 后需要重新构建。
- 上传 ONNX 后解析失败：看返回的 `error.code/message`，页面的「重新解析」可重试；
  解析超时由 `MODELVIEW_PARSE_TIMEOUT_SECONDS` 控制。
- 无 WebGL：3D 会回退到 CSS 结构概览；自动化的 Three.js 用例请使用带 SwiftShader 的 Chromium。
- 对比页提示需要 Trace / 计算量为「—」：到「动态演示」分别运行一次前向 Trace。
- 工作区「恢复」不可用：只有当前浏览器里存过这份模型的快照；换浏览器 / 清 site data 后需要
  重新保存。版本不匹配或已被删除的节点会有提示或被过滤。
