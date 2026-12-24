# ModelView Studio 架构（V0.1）

## 1. 一图看懂数据链路

```text
浏览器（React + TypeScript + Zustand）
   │ multipart/form-data：file + name + version
   ▼
FastAPI routes（/api/models）
   │ 写 model.onnx，记录 parse_status=uploaded
   ▼
POST /api/models/{id}/parse（202） ──► 后台任务 ModelService.parse_model
                                             │
                                             ▼
                              独立子进程：backend.parsers.onnx_worker
                              ONNX load → checker → OnnxGraphParser
                                             │
                                             ▼
                        ModelIR + validate_model_ir（ID / 边 / 父子层级 / 统计）
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
             model_dir/ir.json                             SQLite parse_status
                                                       uploaded → parsing → parsed
                                                                      └→ failed(error)
                                             │
                                             ▼
                         GET /api/models/{id}/ir → React Flow 可见图
```

关键决定：**解析器只产出统一 Model IR，不直接生成 React Flow 节点**。2D 视图是对 IR 的投影。
这样后续 3D、前向 Trace、模型对比都可以复用同一份结构数据。

## 2. 统一 Model IR

定义在 [backend/schemas/model_ir.py](../backend/schemas/model_ir.py)，前端镜像在
[frontend/src/types/model.ts](../frontend/src/types/model.ts)。

| 字段 | 含义 |
| --- | --- |
| `model_id` / `name` / `framework` / `version` | 模型身份与版本 |
| `nodes[]` | `op`（真实 ONNX 节点）、`module`（结构推断出的语义模块）、`io`（图边界） |
| `nodes[].parent_id` / `children` | 嵌套模块层级；每个子节点的 `parent_id` 与父节点的 `children` 双向一致 |
| `edges[]` | 叶级有向数据依赖，保留 `tensor` 名和端口号；模块折叠时由前端做可见端点重映射 |
| `inputs` / `outputs` | 模型边界张量签名（排除作为权重的 initializer 输入） |
| `nodes[].inputs` / `outputs` | 带 `dtype`、`shape`、`shape_source`、`role` 的张量签名；`role=parameter` 区分权重 |
| `nodes[].attributes` | ONNX 算子属性（例如 `axis`、`perm`、`epsilon`） |
| `nodes[].parameters` | 直接消费的权重总数与权重名；`trainable` 在 ONNX 中为 `null` |
| `parameters[]` | 全局 initializer 列表：名称、dtype、shape、元素数、消费节点 |
| `summary` | 节点/模块/边数量、参数量、输入输出数量 |
| `source` / `layout` | 每个节点的预留扩展点（V0.1 为空）：原始源码位置、布局提示 |
| `execution` | IR 上预留的运行记录槽位（V0.4 前为空），不会与静态属性混写 |
| `metadata` | 解析器版本、opset、形状推断 warnings 等 |

**三种数据分开**：结构（节点/边/父子）、静态信息（shape/dtype/属性/参数量）、运行信息
（`execution`，V0.1 不生成）。静态 Shape 优先采用文件 `value_info`，缺失时才使用 ONNX
`shape_inference`，没有推断结果就保留 `shape=null` / `dtype=unknown`，不猜值。

### 参数与维度约定

- `shape: null` 表示 rank 未知；`shape: [..., null, ...]` 表示该维未知。符号维度（如 `"batch"`）原样保留。
- `shape_source`：`declared`（模型文件声明）> `inferred`（静态推断）> `unknown`。
- 权重由 initializer 提供，计入 `node.inputs` 但 `role=parameter`；跨节点共享权重按全局 initializer 去重统计。
- ONNX 没有可移植的“是否可训练”信息，因此 `trainable = null`，界面显示「ONNX 未声明」。

## 3. ONNX 解析与模块推断

解析入口：[backend/parsers/onnx_parser.py](../backend/parsers/onnx_parser.py)。

1. 校验 protobuf、节点数上限；收集 initializer、图输入输出与 `value_info`。
2. 尝试 `onnx.shape_inference.infer_shapes(strict_mode=False)`；失败仅记 warning，不阻断解析。
3. 为每个 ONNX 节点生成 `op:<index>`；用输出张量表建立 producer → consumer 的叶级边。
4. 识别常见类别（linear、activation、normalization、embedding、shape、elementwise…）。
5. 做**保守的结构推断**并写入 `metadata.inferred = true` 与 `metadata.evidence`：
   - **Attention**：`(可选 Mul/Div/Cast) → MatMul(Q,Kᵀ) → Softmax → MatMul(·,V)` 核心；
   - **FFN**：`Linear → Activation(Relu/Gelu/…) → Linear`；
   - **Transformer block**：一个 Attention 段与随后的 FFN 段，包含其前后的
     normalization / residual 算子；边界由顶层节点顺序和结构决定，不依赖层名。
6. 模块只聚合已存在的子节点；如果模型里是融合的 `Attention`/`QuantizedLinear` 等单算子，
   保留为一个 `op`，不会伪造内部结构。含子图的 `If/Loop/Scan` 给出
   `CONTROL_FLOW_NOT_EXPANDED` warning 并保留外层节点。
7. 产出的 IR 必须通过 [validation.py](../backend/schemas/validation.py)：节点 ID 唯一、
   边端点存在、无自环、父子关系双向一致、无层级循环、summary 与节点/边/参数一致。

本轮的关键取舍：**先确定简单、可验证的模式，再扩大格式支持**。推理模式有误判风险，
所以 `metadata.evidence` 会保留识别依据，UI 将模块标为「结构推断」。

## 4. 解析隔离与状态机

- `ModelService` 使用 SQLite 维护 `uploaded → parsing → parsed | failed`。
  后台任务失败时写稳定的 `ParseError{code,message}`，前端展示并允许 `POST /parse` 重试。
- ONNX 在 `backend.parsers.runner.parse_onnx_isolated` 启动的**新 Python 子进程**中解析：
  干净的最小环境变量、30 秒默认超时、20,000 节点上限、独立结果文件。
  worker 崩溃/超时/无效 ONNX 会变成结构化错误，不会拖垮 API 进程。
- 上传先写临时文件再原子改名；删除先删记录再删模型目录；解析结果先写临时文件再 `os.replace`。
- **安全边界（必须如实说明）**：子进程 + 超时并不是完整的系统级沙箱。V0.1 只面向本机可信开发环境；
  不要直接暴露公网。公网部署应额外使用容器隔离、无网络、只读文件系统、seccomp/最小权限。
  V0.1 绝不执行上传的 Python 代码，也不接收 PyTorch 序列化对象。

## 5. 前端可见图算法

实现：[frontend/src/lib/graph.ts](../frontend/src/lib/graph.ts)，
布局：[frontend/src/visualization/layouts/dagreLayout.ts](../frontend/src/visualization/layouts/dagreLayout.ts)。

- **规则 1（折叠）**：一个未展开的模块替代它的全部后代。
- **规则 2（展开）**：已展开的模块本身隐藏，显示其直接子节点；嵌套子模块仍按自己的状态折叠/展开。
- 边始终在叶级 IR 上计算，再用 `visibleRepresentative` 把两个端点替换为可见代表。
  从最外层祖先向内检查，**第一个折叠的祖先**即端点代表；即使内层曾被展开，外层折叠时也不会漏掉边。
  相同可见端点的多条张量边合并为一根，`data.tensors` 保留所有张量名。
- Dagre 自动 DAG 布局（TB）按节点 kind 分配固定尺寸；展开/折叠后重算布局；
  单测保证不同展开状态都没有节点重叠。
- 搜索 `/`：在 IR 的全部节点（包括折叠模块内部）中按名称、`op_type`、`category` 检索；
  点击结果调用 `getExpansionToReveal` 展开祖先链、选中节点并 `fitView` 聚焦。
- 工作区交互状态（选中节点、展开模块集合）在 Zustand store 中；加载新模型时重置。

## 6. HTTP API 与持久化

- 元数据：`data/modelview.sqlite3`（WAL，表 `models`）。
- 每个模型：`data/models/<model_id>/model.onnx` 与 `ir.json`。
- 错误响应固定为 `{error: {code, message}, request_id}`；`X-Request-ID` 透传或生成，
  请求日志以同一 rid 记录状态、耗时和路径。
- 上传验证文件名后缀、空文件、最大字节数；worker 对无效 ONNX、超时、过大模型返回明确错误码。

## 7. 扩展点

- **PyTorch（V0.2）**：新增 `pytorch_fx_parser.py` 产出同一个 `ModelIR`；`source` 记录模块路径与源码位置，
  FX 失败时 fallback 到模块树，不要改 2D 渲染器。
- **3D（V0.3）**：只替换投影层，仍消费同一 IR 的 `nodes/edges`；采用独立空间布局。
- **Trace（V0.4）**：写 `execution` 字段而不是覆盖静态 Shape。
- **对比（V0.7）**：在 IR 上做节点匹配与差异，2D/3D 共用差异集合。
