# ModelView Studio

**AI 模型结构可视化与交互分析平台 · V0.1**

把一次真实的 ONNX 解析变成可查询、可拆解、可定位的霓虹结构工作台：从输入张量到预测头，
每一层都来自文件里的节点与连接，而不是手绘的示意图。界面按提供的
「霓虹模型可视化工作台」参考图重做。

![模型工作区：Transformer 结构概览](docs/model-workspace.png)

> 当前版本聚焦 [todo.md](todo.md) 的 **V0.1**：ONNX → Model IR → 可交互 2D 图。
> 「3D 结构」是结构驱动的霓虹空间概览；Three.js 独立 3D 布局、真实前向回放、模型对比与
> 分析报告仍属于后续版本。界面中标注「示例」「结构演示」的模块不冒充真实计算结果。

## 已实现的能力

- **模型库**：拖拽或选择 `.onnx` 文件，填写名称和版本；实时展示上传、解析、成功、失败状态。
- **霓虹工作台**：参考图式的顶部导航、模型库 / 模型信息 / 结构树三栏、3D 结构舞台、
  模块详情、执行流程动画与参数分布统计。
- **3D 结构概览**：从 IR 的 Transformer Block、Attention 与 FFN 层级绘制青/紫霓虹叠层，
  点击可查看模块，支持切换视角、重置与全屏；它不是 V0.3 的 Three.js 真实空间探索。
- **可信的解析链路**：ONNX 在独立子进程中解析，带超时、节点数上限与统一的错误码。
- **统一 Model IR**：节点、边、嵌套模块、张量签名、参数列表与静态属性分开建模；输入输出 ID 可追溯到 ONNX 原图。
- **2D 结构探索**：React Flow 画布、按类别着色、缩放平移、MiniMap、自动 DAG 布局和节点拖动。
- **模块拆解**：从 `MatMul → Softmax → MatMul` 结构推断 Attention，从 `Linear → Activation → Linear`
  推断 FFN，再归组为 Transformer Block；展开后看到的是实际存在的算子。
- **节点检查器**：点击节点查看 op 类型、属性、输入输出 Shape / dtype / 形状来源、参数量与权重名。
- **搜索定位**：搜索节点名称或算子类型，自动展开祖先模块并居中高亮。
- **模块详情**：概览 / 参数 / 源码 / 可视化页签；注意力权重热力图与计算量明确标注
  「示例」或「—」，不伪造未采集的数据。
- **执行流程与模型统计**：底部流程卡片与时间轴按 IR 结构推导（标注「结构演示」），
  参数分布按顶层使用者的权重归属计算。
- **可回退的管理操作**：删除前确认，删除模型目录与结构缓存；解析失败可重试。

![节点检查器：搜索 Softmax，自动展开所在模块并查看真实维度](docs/softmax-inspector.png)

![2D 结构图：触发搜索后聚焦 Attention 内部 Softmax](docs/model-workspace-2d.png)

## 快速开始

要求：Python ≥ 3.11、[uv](https://docs.astral.sh/uv/)、Node.js ≥ 22.12（Vitest 5 的要求）、pnpm 12。

### 1. 启动后端

```bash
uv sync
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

健康检查：<http://127.0.0.1:8000/api/health>，交互式 API 文档：<http://127.0.0.1:8000/docs>。

### 2. 启动前端

```bash
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

打开 <http://127.0.0.1:5173/library>。Vite 会把 `/api` 代理到 `127.0.0.1:8000`。

如果 5173 已被其他项目占用，可换一个端口：

```bash
cd frontend
pnpm exec vite --host 127.0.0.1 --port 5174 --strictPort
```

### 3. 用示例模型验证

在模型库页面选择或拖入 [transformer_demo.onnx](examples/transformer/transformer_demo.onnx)，
名称可填 `Transformer Demo`，然后点击「上传并开始解析」。解析完成后点击「打开结构」：

1. 默认进入霓虹 **3D 结构**：输入、2 个 Transformer block 的叠层、输出，右侧自动选中
   Attention 并展示模块详情，底部是「结构演示」流程与参数分布。
2. 点击上方 **2D 结构图**：会聚焦当前选中的 Attention（可见 17 个节点）；
   点击右上角「折叠全部模块」恢复 6 个顶层节点的全局概览。
3. 点击左侧结构树中 Block 的展开箭头，可看到 Attention / FFN 与真实算子；
   在结构树搜索 `Softmax`，会自动展开祖先模块、切到 2D 并居中高亮目标节点。
4. 右侧详情中切换「可视化」查看 `float32 [batch, 8, 8]`，切换「参数」查看 `axis = -1`、
   权重名与算子属性。热力图标注为示例，不是实际前向权重。
5. 双击 Attention 模块或点击节点右上角箭头可继续拆解；在左侧模块树中可折叠。

示例模型由 [generate_demo.py](examples/transformer/generate_demo.py) 生成：两层 pre-norm
Transformer，包含 36 个 ONNX 算子、45 条边、6 个推断模块（其中 2 个 Attention、
2 个 FFN、2 个 Transformer block）以及 40,514 个权重参数。它是结构样例，不是训练过的模型。

## 工程结构

```text
.
├── backend/
│   ├── api/routes.py          # /api/models、/parse、/ir、删除
│   ├── core/                  # 配置、错误协议、日志
│   ├── schemas/model_ir.py    # 前后端共用的 Model IR
│   ├── parsers/
│   │   ├── onnx_parser.py     # ONNX → IR；Attention / FFN / Block 结构推断
│   │   ├── onnx_worker.py     # 子进程入口
│   │   └── runner.py          # 超时与子进程管理
│   ├── repository.py          # SQLite 元数据与解析状态
│   ├── service.py             # 上传存储、解析状态机、清理
│   └── main.py                # FastAPI 应用工厂
├── frontend/
│   ├── src/components/        # 模型库、画布、详情、模块树、3D 舞台、流程、统计
│   ├── src/pages/             # 模型库 / 模型工作区
│   ├── src/lib/graph.ts       # 可见节点、边重映射、搜索的纯函数
│   ├── src/lib/modelInsight.ts # 结构流程、参数分布、排序的结构推导
│   ├── src/visualization/     # 布局
│   ├── src/stores/            # Zustand 工作区状态
│   └── src/types/model.ts     # Model IR 的 TypeScript 映射
├── examples/transformer/      # 可复现的示例 ONNX 与生成脚本
├── tests/                     # API 与解析器测试
├── docs/                      # 架构、依赖许可证、截图
└── todo.md                    # 开发清单与当前完成百分比
```

## API 一览

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查 |
| `GET` | `/api/models` | 模型记录列表 |
| `POST` | `/api/models` | `multipart/form-data` 上传 `.onnx`（`file`、可选 `name`、`version`） |
| `GET` | `/api/models/{id}` | 单条记录与解析状态 |
| `POST` | `/api/models/{id}/parse` | 排队解析（`202`，后台执行） |
| `GET` | `/api/models/{id}/ir` | 获取 Model IR；未就绪/失败时返回 `409` 和稳定错误码 |
| `DELETE` | `/api/models/{id}` | 删除记录、模型文件与 IR 缓存 |

错误统一为 `{"error": {"code": "...", "message": "..."}, "request_id": "..."}`；
响应带 `X-Request-ID`，服务日志用同一 request id 与 `model_id` 定位任务。

## 验证

```bash
# 后端：解析器、IR 不变量、上传/解析/IR/删除/失败重试/上传上限
.venv/bin/python -m pytest

# 前端：嵌套展开的可见性与边映射、搜索、布局无重叠与性能、Zustand
cd frontend
pnpm test
pnpm typecheck
pnpm lint
pnpm format:check
pnpm build
```

浏览器端到端冒烟脚本位于 [tests/e2e/smoke.cjs](tests/e2e/smoke.cjs)。它需要本机已安装
Playwright 和 Chromium；例如：

```bash
MODELVIEW_BASE_URL=http://127.0.0.1:5173 \
MODELVIEW_API_URL=http://127.0.0.1:8000 \
PLAYWRIGHT_PATH="$HOME/.npm-global/lib/node_modules/playwright" \
node tests/e2e/smoke.cjs
```

## 配置

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `MODELVIEW_DATA_DIR` | `backend/data` | SQLite、模型文件与 IR 的存储目录 |
| `MODELVIEW_MAX_UPLOAD_BYTES` | `134217728`（128 MB） | 单文件上传上限 |
| `MODELVIEW_PARSE_TIMEOUT_SECONDS` | `30` | 解析子进程超时时间（秒） |
| `MODELVIEW_LOG_LEVEL` | `INFO` | 后端日志级别 |
| `VITE_API_BASE` | 空（使用同源 `/api`） | 前后端分开部署时的 API 基础 URL |

## 设计与边界

- 详细架构见 [docs/architecture.md](docs/architecture.md)：Model IR、解析状态机、模块推断、
  嵌套展开的可见图算法和安全边界。
- 版本、许可证与商用限制见 [docs/dependencies.md](docs/dependencies.md)。
- V0.1 **不执行**上传的模型或 Python 代码，也不做 PyTorch/TorchScript 反序列化。
  ONNX 解析在独立子进程中完成，但这只是进程隔离与超时的第一层防护，**不是**面向公网服务的安全沙箱；
  公网部署应放入容器/无网络、只读文件系统的操作系统沙箱。
- 子图识别是结构推断，会明确标记 `inferred`，不声称能还原训练时的 Python 源码语义。
  `trainable` 在 ONNX 中无法可靠判断，检查器如实显示不可用。
- 真实前向 Trace、真实 Attention 权重热力图、Three.js 3D 空间布局、模型对比与导出尚未实现，见
  [todo.md](todo.md) 的 V0.2+ 任务。界面中的「注意力权重（示例）」是固定的示例数据，
  「执行流程动画」是标注了「结构演示」的结构序列，二者都不是真实推理结果。
- 视觉装饰全部由 CSS 与内联 SVG 绘制，未引入额外图片素材或图像生成产物；参考图只用于版式还原。

## 第三方与许可证提示

React Flow（`@xyflow/react`，MIT）的署名保留在画布右下角；若移除署名，需要按它的条款订阅
React Flow Pro。字体内嵌使用 SIL OFL-1.1。未把 Netron、Torchview 或 Model Explorer 的代码
作为依赖打包，只作为产品与交互设计的参考。
