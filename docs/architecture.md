# ModelView Studio 架构（V0.1–V1.0）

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

| 字段                                          | 含义                                                                                |
| --------------------------------------------- | ----------------------------------------------------------------------------------- |
| `model_id` / `name` / `framework` / `version` | 模型身份与版本                                                                      |
| `nodes[]`                                     | `op`（真实 ONNX 节点）、`module`（结构推断出的语义模块）、`io`（图边界）            |
| `nodes[].parent_id` / `children`              | 嵌套模块层级；每个子节点的 `parent_id` 与父节点的 `children` 双向一致               |
| `edges[]`                                     | 叶级有向数据依赖，保留 `tensor` 名和端口号；模块折叠时由前端做可见端点重映射        |
| `inputs` / `outputs`                          | 模型边界张量签名（排除作为权重的 initializer 输入）                                 |
| `nodes[].inputs` / `outputs`                  | 带 `dtype`、`shape`、`shape_source`、`role` 的张量签名；`role=parameter` 区分权重   |
| `nodes[].attributes`                          | ONNX 算子属性（例如 `axis`、`perm`、`epsilon`）                                     |
| `nodes[].parameters`                          | 直接消费的权重总数与权重名；`trainable` 在 ONNX 中为 `null`                         |
| `parameters[]`                                | 全局 initializer 列表：名称、dtype、shape、元素数、消费节点                         |
| `summary`                                     | 节点/模块/边数量、参数量、输入输出数量                                              |
| `source` / `layout`                           | 每个节点的预留扩展点（V0.1 为空）：原始源码位置、布局提示                           |
| `execution`                                   | IR 上的预留运行记录槽位；当前 Trace 单独存为 `traces/<id>.json`，不会与静态属性混写 |
| `metadata`                                    | 解析器版本、opset、形状推断 warnings 等                                             |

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

### 3.1 PyTorch FX 与模块树（V0.2）

上传入口 `POST /api/models/pytorch` 接收 `code`（`.py`，必需）与可选的 `config`（`.json`）、
`weights`（`.safetensors` 或 weights-only `.pt`）。三者分别写入 `model_dir/model.py`、
`config.json` 与 `weights.safetensors` / `weights.pt`；`ModelRecord.artifacts`（SQLite
`artifacts_json`，旧数据目录会在初始化时补列迁移）保存角色、原始文件名与大小。

`backend/parsers/pytorch_worker.py` 在独立子进程中导入上传代码（API 进程从不 import）；
它读取 JSON 配置、用 `build_model(config)`（或唯一 `nn.Module` 子类）创建模型，并按需调用
`example_inputs()` 做 `ShapeProp`。权重路径只接受
`torch.load(..., weights_only=True)` 或 `safetensors.torch.load_file`，不接受任意 pickle 对象。

`backend/parsers/pytorch_parser.py` 的流程：

1. `torch.fx.Tracer(record_stack_traces=True).trace(model)` 得到真实计算图。
   默认 Tracer 会内联自定义 `nn.Module`，因此 `nn_module_stack` 能把每个 FX 算子归到所属模块；
   `named_modules()` 同时提供用户自定义容器（如 `EncoderBlock → MiniAttention`）的完整层级。
2. 自定义 / 容器模块成为 `kind=module` 节点；被 FX 叶子化调用的 `torch.nn` 层是 `kind=op` 节点；
   placeholder / output 成为 `io` 节点；`call_function` / `call_method` 成为独立 op 节点，
   parent 由 `nn_module_stack` 决定。每个节点带 `metadata.order_index`，排序与 ONNX 的
   `onnx_index` 共用同一排序入口。
3. FX 节点的 `stack_trace` 取**最内层**属于上传文件的帧，生成
   `node.source = {file, line, symbol, kind}`。容器类节点则回退到类定义的行号。
   `GET /api/models/{id}/source` 只在点击「源码」页签时读取 `model.py`，界面高亮该行。
4. 节点输入输出 Shape / dtype 来自 `ShapeProp(example_inputs)` 的 `tensor_meta`，
   标为 `inferred`；没给 `example_inputs` 时保持 unknown。参数按 `named_parameters()` 归属，
   模块参数聚合所有后代且使用 `requires_grad` 计算可训练数（不重复统计）。
5. 动态控制流使 FX 符号化失败时，`trace_status` 变为 `tree_fallback`，仍返回 `named_modules()`
   的模块树、参数与输入签名，不伪造边，并写入 `DYNAMIC_CONTROL_FLOW` / `FX_TRACE_FAILED`。
   未能分类的 FX 算子保留原始节点、标 `category=other`，写 `UNSUPPORTED_FX_OP` warning。
   两类 warning 都在 `ModelIR.metadata.warnings` 与界面中可见。

## 4. 解析隔离与状态机

- `ModelService` 使用 SQLite 维护 `uploaded → parsing → parsed | failed`。
  后台任务失败时写稳定的 `ParseError{code,message}`，前端展示并允许 `POST /parse` 重试。
- `ModelService.begin_parse` 用状态锁原子 claim 解析任务，同一模型不会被并发请求启动两份
  worker。FastAPI lifespan 启动时把上次进程遗留的 `parsing` 记录转为 failed
  `PARSE_INTERRUPTED`，使模型可重试而不是永久轮询。Hub 配置导入的持久化也在同一状态锁内，
  并会回收没有数据库记录的确定性 id 孤儿目录。
- ONNX 在 `backend.parsers.runner.parse_onnx_isolated` 启动的**新 Python 子进程**中解析：
  干净的最小环境变量、6 分钟默认超时、20,000 节点上限、独立结果文件。
  worker 崩溃/超时/无效 ONNX 会变成结构化错误，不会拖垮 API 进程。
- 上传先写临时文件再原子改名；删除先删记录再删模型目录；解析结果先写临时文件再 `os.replace`。
- PyTorch 代码由 `backend.parsers.pytorch_runner.parse_pytorch_isolated` 在新的
  `pytorch_worker` 子进程中导入执行：干净环境、单线程、隐藏 CUDA、独立结果文件、超时。
  **API 进程从不 import 上传代码或反序列化它**；`.pt` 仅 `weights_only=True`，
  Safetensors 只读张量；只上传权重时 API 返回 `422 ARCHITECTURE_REQUIRED`。
- **安全边界（必须如实说明）**：子进程 + 超时并不是完整的系统级沙箱。PyTorch 模型代码本身
  仍是在子进程里执行的不可信 Python；项目只面向本机可信开发环境，不要直接暴露公网。
  公网部署应额外使用容器隔离、无网络、只读文件系统、seccomp/最小权限与资源配额。
  ONNX 仍是数据文件路径，不会执行上传的 Python 代码。

### 4.1 隔离前向执行与 Trace（V0.4 / V0.5）

`POST /api/models/{id}/trace` 在 `backend.parsers.pytorch_trace_runner` 的独立
`pytorch_trace_worker` 子进程中执行 PyTorch 的一次 `inference` 前向（timeout、干净环境、
无 CUDA）。它只有在模型已 `parsed` 且 `format=pytorch` 时可用；ONNX 返回 422
`TRACE_UNSUPPORTED_FORMAT`。worker 仍从 `model.py` + `config.json` + 权重重建模型，调用
`example_inputs()`，再 `torch.inference_mode()` 跑前向；API 进程从不 import 上传代码。

**钩子与清理**：`backend/parsers/pytorch_trace.py:collect_forward_trace` 对除 root 外每个
`named_module` 同时注册 `forward_pre_hook(..., with_kwargs=True)` 与
`forward_hook(..., with_kwargs=True)`。pre-hook 分配 `event_id=e0000`、全局 `sequence`、
每模块 `call_index`（1、2、...）与 `call_key`，父事件取当前调用栈顶；post-hook 写入
`duration_ms` 和输出观测并从调用栈移除。异常时相关事件的 `duration_ms` 可为 `null`，
整个 Trace 标 `status=failed` 并写 `error`。**`finally` 中对所有 handle 调用 `.remove()`**，
成功与异常路径都保证 hooks 表恢复为空（单测直接检查 `_forward_hooks` / `_forward_pre_hooks`）。

**Trace 格式**（[backend/schemas/trace.py](../backend/schemas/trace.py)）：

- `TraceRun`：`schema_version=1`、`id`、`model_id/model_name/model_version`、`format`、
  `mode="inference"`、`input_source="example_inputs"`、`status`、`created_at`、`duration_ms`、
  `event_count`、`inputs`（本次输入 `name/shape/dtype/numel`）与 `outputs`、`events`、
  `warnings`、`error`。
- `TraceEvent`：`event_id`、`sequence`、`node_id`（`py:mod:<module path>`，与 Model IR 对齐）、
  `module_path/module_class`、`call_index`、`call_key`（`py:mod:fusion.image_norm#2`）、
  `parent_event_id`、`is_leaf`、`start_ms`、`duration_ms`、`inputs`/`outputs`。
- `TraceTensor`：`tensor_ref`（如 `e0004:in:0` / `e0004:out:0`）、`dtype`、`shape`、`numel`、
  `requires_grad`，以及 V0.6 的 `stats`。**不序列化完整张量**；`stats` 只保存有限元统计与
  前 24 个样本值（详见 §4.2）。因此它是静态 IR 之外的独立运行记录，同时能通过
  node_id / call_key / tensor_ref 关联静态节点。
- 同一模块多次调用（多模态样例的 `fusion.image_norm`）有不同 `call_index` 与 `call_key`；
  `sequence` 按进入顺序，`start_ms` / `duration_ms` 来自 `perf_counter_ns`。

**持久化与回放**：Trace JSON 放 `model_dir/traces/<trace_id>.json`，按 `created_at` 倒序列出
（`GET .../traces`），按 id 读取（`GET .../traces/{id}`）。回放过程只有 GET，不会重新前向。
`trace` 字段不写入 `ir.json`；静态 `shape_source=inferred` 与运行 `TraceTensor.shape/dtype`
各自保留，界面用「STATIC MODEL IR」与「REAL RUN · 本次调用」两列对照。

**前端回放**（[TracePlaybackPanel.tsx](../frontend/src/components/TracePlaybackPanel.tsx)）：
「动态演示」页签仅在 PyTorch 模型启用。`gsap.timeline` 的 onUpdate 把离散步骤的
`Math.round(progress.value)` 写回 `index`（带暂停、播放/继续、seek、速度），同时将
`selectedNodeId` 指向 `event.node_id` 并由 `NodeInspector` 显示静态字段；点击事件会
`timeline.progress(target/(n-1))` 跳到对应 step，右侧显示该次真实输入输出 tensor_ref、
shape、dtype 与耗时。当前显示的 `trace` 是 API 返回的持久 JSON；刷新后从列表再次读取。

### 4.2 模型内部分析（V0.6）

**参数统计与框架核对**：`collect_forward_trace` 在 hook 之前拍一次参数快照：
`named_parameters(remove_duplicate=True)` 的 tensor 数、`numel` 总和与 `requires_grad`
之和写进 `TraceRun.parameter_summary{total,trainable,frozen,unique_tensors,shared_aliases}`。
`shared_aliases` 来自 `named_parameters(remove_duplicate=False)` 与去重列表的差（例如
`self.decoder = self.encoder` 的别名只算一份）；`unique_tensors` 按 `id(parameter)` 去重。
前端 `AnalysisPanel` 把 `parameter_summary.total` 与 `ir.summary.total_parameters` 对比显示
「框架核对 一致/不一致」，并把顶层各层 `parameters.total` 的和与总数对比。
ONNX 没有 Trace 时不伪造可训练参数。

**激活统计与特征向量**：`TraceTensor.stats`（`TraceTensorStats`）包含 `mean/std/min/max/abs_mean`
与最多 24 个有限值样本，仅对浮点 tensor 且 `numel <= 2_000_000` 采集；超过上限或非浮点
则 `stats=null`（前端显示为不可用，不猜值）。Embedding 区取 `module_class == Embedding` 事件
的首个输出，用 `stats.sample` 的前 `shape[-1]` 个值绘制首个样本 / 首个 token 的向量。

**Attention 权重**：`_attention_capture` 只接受已知有概率输出的 Attention 模块（类名包含
`attention` 或 `nn.MultiheadAttention`）。hook 从输出 tuple 的第二项 / 4D 方形张量取
`(batch, heads, queries, keys)`，或从 3D `(batch, queries, keys)` 作为单头；取第一个样本，
每个头存为 `TraceAttention.heads[].values`，序列化前四舍五入 5 位。超过 16 头或 64 token
则跳过。`TraceRun.attention[]` 以 event_id / node_id / call_index 关联事件。
前端候选层来自 IR 的 `category=="attention"` 节点；候选里没有对应 capture 的（如 TinyText
的 `encoder.attention`，未返回 probability tensor）全部列在「无法采集 Attention 权重的层」。
多模态 `CrossModalAttentionFusion` 也按此规则被如实标注。分类器先判断容器 block 后缀再做
attention 名称判断，避免 `SelfAttentionBlock` 被标为 attention 容器。

**FLOPs 估算**：`backend/parsers/pytorch_analysis.py:estimate_flops(trace, ir)` 在 Trace 成功后
（service 层）计算并写入 `trace.flops_estimate`。它只遍历 `is_leaf` 事件避免容器/子模块重复：
Linear `2 × out_numel × in_features`；Conv2d `2 × out_numel × in_channels × kH × kW`
（groups=1 假设）；Normalization `≈5 × out_numel`；逐元素激活 `≈4 × out_numel`；
Embedding/Identity/Dropout 记 0。字段保留真实 `input_shapes`、逐事件 `layers[].formula`、
`covered_events`、`uncovered_fx_ops`（来自 IR `metadata.fx_op` 为 call_function/call_method
的节点及计数）、`uncovered_containers`（如 MultiheadAttention 容器融合）和
`unsupported_leaves`。`notes` 明确 bias 加法、FX 算子和容器未计入，这不是 Profiler /
硬件 benchmark 的实测。用户可下载带 `measured` / `estimated` 两块的 JSON 报告。

**前端分析页**（[AnalysisPanel.tsx](../frontend/src/components/AnalysisPanel.tsx)）：
挂载时 `listModelTraces` 选择最新 completed Trace，按需 `getModelTrace` 读取；无 Trace 时
只显示可用的结构参数并提示去动态演示。依次展示参数统计、计算量估算、执行步骤 shape/dtype、
Attention 层 / 头选择与热力图、真实激活（每个 leaf 输出可展开 mean/std/min/max + 样本条）、
Embedding 向量、报告摘要与下载按钮。`docs/analysis-panel.png` 是 4 头 attention_demo 的
真实采集截图。`examples/attention_demo` 是验证样例（`nn.MultiheadAttention`，4 heads，
8 tokens，3280 params）。

### 4.3 内置示例目录

[backend/example_catalog.py](../backend/example_catalog.py) 是唯一的内置示例白名单：
7 个 `ExampleSpec` 记录 slug、仓库内 `examples/<folder>`、显示名/版本、格式、描述、
高亮标签和期望 `ModelSummary`。对外只暴露 slug，不接受任意路径。`GET /api/examples`
返回目录、summary、`trace_supported`，并从 `ModelRecord` 查 `imported_model_id` /
`imported_parse_status`。

`POST /api/examples/{slug}/import` 走 `ModelService.import_example`: 未知 slug → 404
`EXAMPLE_NOT_FOUND`；已有 `example-<slug>` 记录直接返回（不重复建档）；否则把 examples
里的 model 文件或 PyTorch 的 model.py/config.json/weights.safetensors 复制到数据目录，
计算 sha256、检查 `max_upload_bytes`，创建普通 `uploaded` 状态 `ModelRecord`。之后前端调用
标准 `POST /parse` 并跳转工作区。删除该模型后同一 slug 可重新载入。前端 `ExampleShelf`
（[ExampleShelf.tsx](../frontend/src/components/ExampleShelf.tsx)）显示七张卡片并调用这两
个 API；已解析示例按钮改为「打开示例」。E2E `examples.cjs` 验证一键载入→解析→工作区。

`examples/jepa_demo` 是第七个内置示例：动作条件 JEPA 世界模型，包含 `context_encoder`、
冻结 EMA `target_encoder`（1,152 个参数）和 `JEPAPredictorBlock`。输入
`context_pixels`、`target_pixels`、`actions`，返回预测潜表示与目标潜表示两个
`[2, 4, 16]` 输出；22 个算子、4 个模块、26 条边、3,776 个参数。它是合成观测上的
教学结构，不是预训练的世界模型权重。

### 4.4 Hub 配置推导（Hugging Face / ModelScope）

`backend/hub_architecture.py` 与 `POST /api/architecture/import` 允许不下载权重地查看
Hugging Face / ModelScope 大模型结构。下载器只允许固定站点与 `owner/model` 正则，读取
`config.json` 和可选 `model.safetensors.index.json`，限额/超时由 `Settings.hub_*` 控制。
它从 nested `text_config` / `vision_config` 提取层数、hidden、attention、MoE、vision tower，
生成带 `format="architecture"`、`framework=<provider>`、`metadata.architecture_source="config_derived"`
的 Model IR，并在 `metadata.architecture_import` 保存来源、配置数字、参数估算、权重分片统计
与“未加载权重”标记。模型卡、工作区来源横幅、侧栏与动态演示页签均据此区分配置推导图与真实
权重解析图。详细设计与边界见 [hub-architecture-import.md](hub-architecture-import.md)。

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

### 5.1 霓虹工作台界面（参考图还原）

视觉结构以参考图为准：顶栏（品牌 / 模型探索 / 模型对比 / 分析报告 / 全局搜索），左侧
模型库、模型信息和结构树，中间 3D 结构舞台与 2D 图签，右侧模块详情，底部执行流程与模型统计。
样式集中在 [frontend/src/index.css](../frontend/src/index.css) 与
[frontend/src/workspace.css](../frontend/src/workspace.css)，装饰使用 CSS 与内联 SVG；
V0.3 另行加入 Three.js（`three@0.162`）用于交互式 3D 场景。

- **3D 结构舞台**（`ThreeStructureScene`）：V0.3 的 Three.js 场景，见 §5.2；
  没有 WebGL 时 `StructureScene3D` 的 CSS 霓虹叠层作为降级展示。
- **工作区导航**：`WorkspaceSidebar.tsx` 的模型库从 `GET /api/models` 读取并刷新；
  `ModelOutline` 使用同一 IR 的 `orderedTopLevelNodes` / `orderedChildren` 排序，
  模块子项排序把 Attention / FFN 模块放在前面，保持选中项在默认展开的 Block 中可见。
- **模块详情**（`NodeInspector`）：概览、参数、源码、可视化四个页签；「概览」的字段来自所选
  IR 节点真实的输入输出 shape、参数总数及属性；源码页签说明 ONNX 没有源码位置；
  「注意力权重（示例）」是固定的示例热力图，界面有「示例」标注，不是真实 Attention 输出。
- **节点解释**：概览页按 `node.op_type` 查
  [frontend/src/config/moduleExplanations.json](../frontend/src/config/moduleExplanations.json)
  的 `summary` / `role` / `cues` / `related` 词条。匹配在
  [moduleExplanations.ts](../frontend/src/lib/moduleExplanations.ts) 中做大小写、命名空间和
  下划线归一化，长后缀可兜底到通用词条（如 `LlamaAttention` → `Attention`）；未命中则明确
  显示「暂未收录」，不伪造模型专属语义。词典是静态配置，新增 op_type 不需要改组件代码。
- **执行流程**（`FlowAnimationPanel` + `useFlowPlayback`）：`buildFlowSteps` 按顶层顺序
  生成结构步骤，把连续的同类 Transformer Block 合并为 `Transformer blocks ×N`；
  播放/暂停、上一/下一步、速度与滑杆共享同一状态，顶部 3D 舞台下方的进度条和底部流程面板同步。
  该序列明确标注「结构演示」，不是 V0.4/V0.5 的真实前向 Trace。
- **模型统计**（`ModelStatsPanel`）：`parameterDistribution` 把每个权重归属到第一个 consumer 的
  顶层 Block/算子，再按数量生成环形图。权重只按 global initializer 计一次；不能归属到顶层节点的
  情况不伪造比例。顶部统计卡（模型/层数/计算量等）同样来自 IR 的真实字段，未计算的 FLOPs 显示 `—`。
- **默认选择与视图**：载入模型后自动选中第一个 Attention 模块，展开其祖先 Block，
  让细节面板、模块树高亮和 3D 舞台保持一致；默认展示 3D 结构，点击「2D 结构图」或搜索
  会聚焦选中节点；点击「折叠全部模块」回到 6 个顶层节点的全局 2D 概览。
- **2D 画布工具栏**：右上角依次为展开全部、折叠全部、适应画布、全屏。全屏由
  [useFullscreenElement.ts](../frontend/src/lib/useFullscreenElement.ts) 驱动：优先调用
  元素级 `requestFullscreen`（事件同步 `document.fullscreenElement`），被浏览器拒绝或环境
  不支持时退回 `is-fullscreen` 固定视口层；两种模式都能用按钮或 Esc 退出。状态变化后延迟
  调用 `fitView`，让当前可见节点重新适配放大的视口，退出后恢复原画幅。原先带 `Maximize2`
  图标却只做 `fitView` 的按钮已改为「适应画布」并使用 `Scan` 图标，避免被误认为全屏。

### 5.2 Three.js 3D 探索（阶段体积 / Explode / Tensor / Branch / Trace）

纯函数布局 [frontend/src/lib/modelScene3D.ts](../frontend/src/lib/modelScene3D.ts) 与
[`ThreeStructureScene.tsx`](../frontend/src/components/ThreeStructureScene.tsx) 共用同一份
Model IR。**主视觉是阶段体积块，不再是 17 个小算子节点沿直线摆放**：

- **分层架构（阶段体积）**：`layoutArchitectureScene(ir)` 折叠顶层节点；相邻同 op_type、
  同名去数字后缀的模块合成一阶段（`Transformer block ×2`），显示 `2 层 · 38 内部节点`。
  阶段块大小随 `log2(内部节点数+1)`、重复层数与 `log10(参数+1)` 放大；重复 Block 用内部
  切片线表示；阶段边来自 `buildVisibleEdges(ir, {})` 再映射到阶段。点击阶段会选择主顶层
  节点，**双击模块阶段会进入 `explode`**。HUD / `data-layout-nodes` 用阶段块数（Transformer
  Demo 为 5），`data-depth-count` 仍统计 IR 结构深度（3）。架构视图不依赖 `expandedModules`，
  2D 的展开状态完整保留。
- **模块拆解（列式流程）**：`layoutExplodedModule` 只取选中模块的直接子节点与直接边，
  rank → X 列（columnGap ≈3.7），同层兄弟沿 Y 分开，外圈 3D 边框标出拆解范围；点击
  子模块会继续重定目标（encoder → encoder.attention → 9 子节点）。不再是环形聚拢。
- **Tensor 立体（聚焦一个张量）**：`layoutTensorFocusScene` 只渲染选中节点的一张
  输出张量（无输出时取输入）；后三维映射为宽=序列、高=特征、深=批，对数缩放。三个
  轴标签 + Tensor 卡片显示真实 dtype/shape 和最近 Trace 的 mean/std/min/max 与
  `stats.sample` 色块；无 Trace/ONNX 时只显示静态 shape，不造假数据。
- **分支网络**：`layoutBranchScene3D` 在 ≤500 IR 节点时用全展开 leaves，X=rank，Z=lane×3.4；
  分叉后继取不同 lane，单路径继承、汇合平均；分叉点标签金色标出，`branchPointCount` 和
  `branchLaneCount` 写入 HUD / data 属性。该视图不改共享 `expandedModules`，不伪造路由权重。
- **动态计算**：进入模式列 `GET /traces` 取最新 Trace；以事件的顶层祖先把当前阶段体积块
  高亮，底部 Trace 条提供上一步/下一步/播放/暂停/滑杆，并显示 module_class、sequence、
  call_index、duration、输入→输出 shape。没有 Trace 时显示引导；ONNX 不能执行 Trace。
- **3D 视图控制栏**：五种模式共用「整体布局 / 展开全部 / 折叠全部 / 隐藏连接 /
  显示维度 / 显示参数 / 重置视角」；显示维度/参数把真实 shape、阶段参数合计写进 CSS2D label。
  原图层、外观、全屏工具栏保留。阶段/内部节点/深度、Block 层数、节点自身 shape 与模型
  最终输出的区别见 [scene3d-explorer.md](scene3d-explorer.md)。
- **对比页例外**：`diff` overlay 存在时 `useStageBlocks=false`，继续使用节点级
  `layoutModelScene3D`，所以 `data-node-id` 差异标签集合与 2D 严格相等（E2E 契约）。
- **相机与画幅**：`PerspectiveCamera(42°)` 投八个 AABB 角点迭代居中，NDC 留边；
  `ResizeObserver` 更新 aspect；布局变化或「重置视角」重新 fit，选中/样式变化保留相机。
  `OrbitControls` 旋转缩放平移（maxDistance=170，阻尼开启）。
- **几何与连接**：每个可见块是分类色 MeshStandardMaterial + EdgesGeometry + 选中 halo；
  `CatmullRomCurve3` 曲线与 ConeGeometry 箭头。CSS2D 标签在节点/阶段上方；>12 节点时
  细节算子标签静默，hover 才显示。`display dimensions/params` 写真实字段。
- **图层与外观**：`打开 3D 图层显示` 仍按顶层根 checkbox；`打开 3D 外观设置` 可调层间距
  （影响 stage gap 与 rank 列间距）、透明度、连接线、选中节点颜色；`重置视角` 不动状态。
  超过 500 个可见节点时提示切回 2D，不生成超大 WebGL 树。
- **展开与联动 / 生命周期**：双击阶段进入 explode；其余模式节点 click/raycast 与标签联动。
  `expandedModules` 仍驱动 2D；切换 2D/3D 保留 selection。渲染器、CSS2D、raycast 与 rAF
  在卸载时停止并 dispose geometry/material；StrictMode 二次挂载会重新初始化。
- **生命周期**：渲染器、CSS2D 渲染器、raycast 监听与 `requestAnimationFrame` 在组件卸载时
  停止并 `dispose` geometry/material；StrictMode 二次挂载也会重新初始化相机。

### 5.3 模型对比、差异叠加与导出（V0.7 / V1.0）

**差异引擎**在 [frontend/src/lib/modelDiff.ts](../frontend/src/lib/modelDiff.ts)：

1. 先按 node id 做 exact match。后续在已知节点配对上下文中重算 `textChanges`：除
   `name` / `op_type` / `category` / `kind` / `io_role`、inputs / outputs dtype+shape 签名、
   `parameters.total` / `trainable`、attributes 外，还比较 `parent_id`、`children`（子节点经
   pair map 后排序比较）和 `parameters.details`（每个 weight name 的 dtype / shape / count）。
   一个节点被移动到别的父模块、更换子模块或权重 shape 变化都会是 `modified`，不会漏成相同。
2. 剩余节点按 `kind | op_type | depth` 分组。每个 bucket 预计算一次相似度并缓存到候选列表，
   按全局分数降序扫描；只有 `score≥0.80`、名称相似度≥0.35 且相对左右第二候选都有 0.06
   margin 才接收模糊匹配，否则标 `uncertain` 并记入 `uncertainPairs`，不强行当新增+删除。
   若 bucket 的 `L×R > 12000`，用结构 / 名称子桶并把每节点候选限制到 32 个；`stats`
   返回 `candidateComparisons`、`candidateBuckets`、`truncatedBuckets`、`candidateLimitHit`。
   因此不再有每轮重算的 O(n³)；1000 节点 ≤32k、5000 节点 ≤160k 候选比较的回归测试通过。
3. 连接比较只用**已确认**的节点对做端点映射，uncertain pair 不再进入映射表；任何端点属于
   uncertain 节点的边直接成为 `uncertain` 并带 reason（左右各自保留，不再误报 unchanged /
   modified）。其余边按 `source→target + tensor + ports` 签名匹配；端点相同但 tensor / port
   改的是 `modified`，只在一侧的分别 added / removed。removed / added 的 React key 加
   `left:` / `right:` 前缀，避免两侧相同数字 id 冲突。
4. `buildModelDiff` 输出 `summary.nodes/edges` 计数、`uncertainPairs`、byLeftId/byRightId
   映射和 `stats`。`buildDiffOverlay(left,right,diff)` 以右模型为基准，把左侧 removed 与
   uncertain-left 节点以 ghost 加入联合图并返回 `{nodeStatus, edgeStatus}`。删除 / 未确定的
   左边缘会先用 confirmed pair map 重映射端点再写入（`diff-left:<id>`），并断言全部边两端
   都在 union 节点里，修复模糊匹配后“删除连接挂在旧 id 上”的悬空边问题。可见边由
   `buildVisibleEdges` 聚合成 `ve:<source>→<target>`；`projectVisibleEdgeStatus` 将原边投影到
   当前展开状态的可见边，2D 与 3D 用同一份投影。

**异步入口**：[`modelDiffAsync.ts`](../frontend/src/lib/modelDiffAsync.ts) 在两侧节点合计
≥600 时用 `new Worker(new URL('../workers/modelDiff.worker.ts', import.meta.url))` 把纯计算
放入 `modelDiff.worker.ts`；切换模型用 `AbortController` 终止旧 worker，小于阈值走同步
`Promise.resolve(buildModelDiff(...))`。worker 产物是独立 chunk，不阻塞主线程。

**懒加载与分包**：[App.tsx](../frontend/src/App.tsx) 对三个路由页面使用 `React.lazy`；
[ModelWorkspacePage.tsx](../frontend/src/pages/ModelWorkspacePage.tsx) 对 AnalysisPanel、
TracePlaybackPanel、ThreeStructureScene 使用 `React.lazy` + Suspense；`vite.config.ts`
把 `three` 与 `@xyflow/react` 分别放入 `three-vendor` / `react-flow-vendor`。入口 JS 从
1,293,799 B（gzip 382,505）降到 257,552 B（gzip 82,790），大块只在进入相应视图时加载，
构建不再报 >500kB chunk 警告（依赖的 module directive 提示仍存在但不影响构建）。

**对比页**在 [ModelComparePage.tsx](../frontend/src/pages/ModelComparePage.tsx)：
`/compare?left=ID&right=ID` 同时拉两个 `getModelIR`，并在 `listModelTraces` 后取最新
completed Trace 的 `flops_estimate`。指标表逐项比较：层数（`category=block` 的 module 数，
若为 0 则顶层 module 数）、总参数量、输入/输出 dtype+shape、估算 FLOPs（Δ 标 ESTIMATED）。
2D GraphCanvas 与 3D ThreeStructureScene 均新增可选 `diff` prop：节点 diff 状态注入节点 data
/ 标签 dataset，边按 added/removed/modified/uncertain 变色；3D 在 quiet 模式下仍显示有差异的
detail 标签。默认只展开顶层 module，(`展开全部模块`) 后可核对嵌套差异；2D/3D 使用同一
Zustand expandedModules/selectedNodeId。`projectVisibleEdgeStatus` 同时被 SVG 导出复用。

**导出**在 [modelExport.ts](../frontend/src/lib/modelExport.ts)：`buildStructureSvg` 复用
`layoutFlowGraph` 的当前可见布局生成自包含 SVG（节点、bezier 有向边、title、legend、
optional diff overlay）；`svgToPngBlob` 把 SVG 画到 Canvas 再 `toBlob('image/png')`，输出
1.5× 位图。`validateExportRoundTrip` 做 JSON parse、Node/edge/summary/parameter 数量不变量
检查和逐字段 deep-equality；失败时拒绝下载。**工作区快照**在
[workspacePersistence.ts](../frontend/src/lib/workspacePersistence.ts)：
`{schema_version:1, saved_at, model:{id,name,version,framework}, view, selected_node_id,
layout:{expanded_modules}}` 写入 `localStorage['modelview.workspace.v1:<modelId>']`。
`planWorkspaceRestore` 严格比对 model id+version，过滤已失效的 module id/node id，并拒绝
把 Trace 视图恢复给不支持 Trace 的 ONNX 模型。工具栏
**[WorkspaceToolbar.tsx](../frontend/src/components/WorkspaceToolbar.tsx)** 提供
SVG/PNG/JSON、保存、恢复按钮。
部署与全新数据目录验收步骤见 [deployment.md](deployment.md)。

## 6. HTTP API 与持久化

- 元数据：`data/modelview.sqlite3`（WAL，表 `models`，含 `artifacts_json` 文件清单）。
- 每个模型：`data/models/<model_id>/model.onnx` 或 PyTorch 的 `model.py` + `config.json` +
  `weights.safetensors` / `weights.pt`，以及 `ir.json`。
- 每个成功的 Trace 另有 `data/models/<model_id>/traces/<trace_id>.json`（见 §4.1）。
- 错误响应固定为 `{error: {code, message}, request_id}`；`X-Request-ID` 透传或生成，
  请求日志以同一 rid 记录状态、耗时和路径。
- 上传验证文件名后缀、空文件、最大字节数；worker 对无效 ONNX、超时、过大模型返回明确错误码。

## 7. 扩展点

- **PyTorch（V0.2）**：新增 `pytorch_fx_parser.py` 产出同一个 `ModelIR`；`source` 记录模块路径与源码位置，
  FX 失败时 fallback 到模块树，不要改 2D 渲染器。
- **3D（V0.3，已实现）**：Three.js 场景消费同一 IR 的 `nodes/edges` 并沿用 `expandedModules`；
  后续 3D 效果可替换 `modelScene3D.ts` 的布局或 `ThreeStructureScene` 的渲染层而不改解析器。
- **Trace（V0.4 / V0.5，已实现）**：单独的 `traces/<id>.json` 与 `TraceRun` schema；
  后续可把真实输入值/更丰富执行数据放入独立运行记录，不要把运行 Shape 写回静态 IR。
- **对比（V0.7，已实现）**：`modelDiff.ts` 的节点匹配 / edge 分类 / 不确定对和
  `DiffOverlay`；2D 的 GraphCanvas 与 3D 的 ThreeStructureScene 都只消费这一份 overlay。
- **发布（V1.0，已实现）**：`modelExport.ts` 的 SVG/PNG/IR JSON 校验与
  `workspacePersistence.ts` 的 localStorage 快照；部署边界见 `deployment.md`。
