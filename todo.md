# ModelView Studio 开发清单

依据：[chatgpt.md](./chatgpt.md)。按文末的最小可用产品划分版本，按 Phase 0–7 归类任务。首轮只做标有 **V0.1** 的任务，验收通过后勾选。

## 当前进度

**开发任务：70 / 70（100%） · V1.0 RC 整改完成 · 正式验收：待用户自有真实模型确认**

最后更新：2026-12-24。V0.1 到 V1.0 的 70 项开发任务均已完成自动化验收；根据独立复核意见完成
V1.0 RC 整改（对比性能、层级/参数漏判、未确定连接、联合图端点、真实模型验收、分包），
但**开发任务 70/70 不等于正式产品验收通过**；ReactionT5 / Uni-Mol 等用户自有科研模型仍需单独确认。

| 阶段                         | 已完成 / 总数 | 阶段进度 |
| ---------------------------- | ------------: | -------: |
| Phase 0 · 项目初始化         |         6 / 6 |     100% |
| Phase 1 · 模型导入与管理     |         7 / 7 |     100% |
| Phase 2 · 模型解析与统一表示 |         9 / 9 |     100% |
| Phase 3 · 2D 结构探索        |         9 / 9 |     100% |
| Phase 4 · 3D 结构探索        |       10 / 10 |     100% |
| Phase 5 · 前向执行与回放     |       10 / 10 |     100% |
| Phase 6 · 模型内部分析       |         9 / 9 |     100% |
| Phase 7 · 模型对比与发布     |       10 / 10 |     100% |
| **合计**                     |   **70 / 70** | **100%** |

验收证据：后端 `pytest` 48 项通过（含可选 `transformers`/`torchvision` 真实架构 3 项，缺依赖时 skip；
内置示例目录 / 导入 / 解析 9 项），
前端 `pnpm test` 50 项通过（含 4 项节点解释词典测试、6 项 3D 空间布局测试），`pnpm lint` / `typecheck` / `build` 通过；
`tests/e2e/smoke.cjs`、`pytorch.cjs`、`three.cjs`、`architectures.cjs`、`trace.cjs`、`analysis.cjs`、`compare.cjs`
`examples.cjs` 以及 `scene3d-explorer.cjs` 九套浏览器端到端通过（含同模型双版本对比、
2D/3D 同一差异集、SVG/PNG/JSON 导出、刷新后恢复工作区、内置示例一键载入解析、3D 五模式）。
界面截图见 `README.md` 与 `docs/`。

### 更新记录

- 2026-12-24 · 按参考图重做霓虹工作台界面：顶栏、模型库 / 模型信息 / 结构树侧栏、3D 结构舞台、模块详情、执行流程与模型统计。此次为界面还原，不改变任务完成数，仍为 **24 / 70（34.3%）**、V0.1 **24 / 24（100%）**；新增 `modelInsight` 纯函数 4 项单测并重跑浏览器冒烟。
- 2026-12-24 · 完成 V0.2 的 7 项任务：PyTorch 代码 / 配置 / Safetensors 与 weights-only `.pt` 分开存储；FX 图 + 自定义模块树 + forward 源码行号；动态控制流/未知算子显式警告并回退模块树；模型版本切换与源码查看。**进度 31 / 70（44.3%）**。
- 2026-12-24 · 完成 V0.3 的 10 项 Three.js 3D 结构探索：共享 Model IR 的三维场景、投影适配相机、拓扑层 × 模块分组布局与层间距、模块与有向边、OrbitControls、点选联动、图层显隐、透明度/颜色、双击展开与返回上层、2D↔3D 状态保持。**进度 41 / 70（58.6%）**。
- 2026-12-24 · 用真实 UI 额外导入 `examples/moe_demo`（Top-2 MoE，47 个算子 / 7 个模块 / 66 条边 / 5,408 参数）与 `examples/multimodal_demo`（双输入多模态，24 / 3 / 28 / 3,444）；解析、模块树与 3D 画面均验证通过，无 warning。
- 2026-12-24 · 完成 V0.4 + V0.5 共 10 项前向执行与回放：隔离前向入口、Forward Hooks 清理、真实 Shape/dtype、调用序号与耗时、Trace 格式、GSAP 时间轴回放、调用详情与保存重放。**进度 51 / 70（72.9%）**。
- 2026-12-24 · 完成 V0.6 的 9 项模型内部分析：参数量 / 可训练参数 / 共享权重去重、顶层逐层参数与框架核对、按执行步骤 Shape/dtype、真实激活统计、Embedding 向量、逐层逐头 Attention 热力图、可审计的 FLOPs 估算（含未覆盖算子）以及 measured / estimated 分栏的下载报告。**进度 60 / 70（85.7%）**。
- 2026-12-24 · 完成 V0.7 + V1.0 共 10 项对比与发布：同模型 v1/v2 与两个模型的同屏选择、节点匹配与 1 对未确定关系、节点/边新增删除修改、层数/参数/输入输出维度/计算量对比、2D/3D 共享差异高亮、SVG/PNG/结构 JSON 导出与校验、工作区保存恢复以及新环境部署文档。**进度 70 / 70（100%）**。
- 2026-12-24 · 按独立复核意见完成 V1.0 RC 整改：对比候选分组/缓存/上限（5000 节点测试 ~0.5s，候选 ≤160k）、补父/子层级与 trainable/参数明细差异、uncertain 传播到连接并重映射 union 图删除边、Worker + 路由懒加载（入口 JS 1.29MB→258KB）；真实 BERT/T5 验收明确记录 FX fallback 边界。**开发任务 70/70；正式验收仍待用户自有模型**。
- 2026-12-25 · 模型库新增 6 个内置示例（Transformer Demo、TinyTextModel v1/v2、TinyAttention、TinyMoE、TinyMultimodal）：`GET /api/examples` 目录、`POST /api/examples/{slug}/import` 幂等复制，模型库卡片一键载入→解析→打开工作区；新增 examples e2e，后端 48 / 前端 40 项测试通过。
- 2026-12-25 · 修正 2D 画布显示为 `Maximize2` 的「适应画布」按钮被误认为全屏的问题：新增真实 2D 全屏切换（退出按钮 / Esc、进入退出自动 fitView、浏览器拒绝时 CSS 全屏回退）与独立「适应画布」按钮；smoke e2e 补全回归。
- 2026-12-25 · 节点详情新增可配置的「节点解释」：`frontend/src/config/moduleExplanations.json` 内置 46 条常用算子 / 模块词条（定义、作用、看图提示、相关算子），按 `op_type` 归一化匹配并支持通用后缀兜底；覆盖六个示例全部 49 个不同 op_type，新增 4 项单测与 smoke 断言。
- 2026-12-25 · 按独立 3D 复核意见重构 3D 探索：新控制栏含五模式（分层架构 / 模块拆解 / Tensor 立体 / 分支网络 / 动态计算）、整体布局 / 展开全部 / 折叠全部 / 隐藏连接 / 显示维度 / 显示参数 / 重置视角；架构布局用 Y 表示层级深度、阶段地板与参数量体块，拆解展示直接子节点环，Tensor 以 shape 缩放并显示真实 Trace 激活统计，分支沿 Z 分 lane，动态计算逐步高亮真实 Trace。纠正“Block 层数”口径并在详情说明节点输出与模型最终输出 `[batch, 8, 32]` 的区别。
- 2026-12-25 · 按参考图重做 3D 主视觉：分层架构折叠成 5 个阶段体积块（重复 Block 合成一块、内部切片、参数量体积、真实 shape 标签）；模块拆解改成 rank 列式流程 + 边界框；Tensor 模式只聚焦选中节点的大体积张量、三轴标签、真实统计和 sample 色块；动态计算复用阶段体积并高亮当前阶段。新增 `layoutArchitectureScene` / `layoutTensorFocusScene` 与 2 项单测。

## V0.1 验收路径

用一个保留 Attention 子图的标准 Transformer ONNX 文件，从空工作区完成以下操作：

1. 上传文件，看到上传和解析状态；损坏文件给出明确错误。
2. 自动解析计算图，对照原文件核对输入、输出、节点和连接方向。
3. 打开完整 2D 图，确认分支和残差连接没有丢失。
4. 展开 Attention，核对内部算子；折叠后外部连线仍正确。
5. 点击节点，核对输入输出维度和参数。动态维度保留符号，未知值标为未知。
6. 搜索折叠模块内的节点，确认画布展开对应路径、定位并高亮目标。

## V0.2 验收路径（PyTorch / Safetensors）

1. 模型库切到 **PyTorch / Safetensors**，选择 `examples/pytorch_demo/model.py`、
   `config.json` 和 `weights.safetensors`，上传后得到 19 个算子、3 个模块、24 条边、3,312 参数。
2. 默认选中 `encoder.attention`；「源码」页签展示 `model.py` 的类定义；展开 `encoder.attention`
   后选择 `q_proj`，源码高亮第 19 行的真实 `forward` 调用。
3. 同名模型的两个版本可在「模型信息 → 版本」下拉中互相打开，保留模型 ID 与工作区路由。
4. 只选择 `.safetensors` / `.pt` 权重时，前端提示补充 `.py` 模型代码（可选 JSON 配置），
   API 返回 `ARCHITECTURE_REQUIRED`；`.pt` 只经 `torch.load(weights_only=True)` 读取 state_dict。
5. 含动态控制流的模型会自动降级为模块树并写入 `DYNAMIC_CONTROL_FLOW` 警告，未知 FX 算子保留为
   `other` 并标 `UNSUPPORTED_FX_OP`，不会伪造完整 FX 图。

## V0.3 验收路径（Three.js 3D 结构探索）

1. 打开一个已解析的 ONNX 或 PyTorch 模型：默认 3D 场景由 Three.js 渲染（WebGL 可用时），
   当前 17 个可见节点、15 个拓扑层与 6 个顶层分组自动适配相机。
2. 3D 工具栏的「图层显示」可隐藏/恢复任一顶层分组；「外观设置」可调层间距（3–9）、节点透明度、
   连接线开关、选中节点颜色并恢复分类配色；「重置视角」重新 fit，全屏可放大检查跨层布线。
3. 拖动旋转、滚轮缩放、右键平移均改变相机；点击节点（盒体或标签）选中并高亮，右侧详情同步。
4. 双击 `Transformer block 2` 展开（可见节点 17 → 28），`返回上层` 收起回 17；切到 2D 后
   仍为 28 个节点与同一选中，切回 3D 后展开状态保持。
5. MoE 与多模态样例通过相同 PyTorch 导入链路：`moe_demo` 看到 `router` / `experts` 及 4 个 Expert；
   `multimodal_demo` 保留 `pixel_values` 与 `token_ids` 两个输入并默认选中 `fusion`。

## V0.4 / V0.5 验收路径（真实 Trace 与回放）

1. 打开 PyTorch 模型，切到 **动态演示**，点「运行前向 Trace」：隔离 worker 执行 inference，
   API 记录 model_id / version / mode / example_inputs 和 15 个真实 Forward Hook 调用，
   不把 trace 写入静态 Model IR 字段；钩子在成功或异常后都移除。
2. Trace 事件以 `node_id`（`py:mod:<path>`）、`call_index`、`call_key` 和输入/输出
   `tensor_ref` 关联 Model IR；同一模块多次调用有不同 call_index（多模态 `fusion.image_norm`
   有 #1 / #2）；每条事件保留 sequence、start_ms、duration_ms 和真实输入输出 shape / dtype。
3. 时间轴支持播放、暂停、继续、上/下一步、首尾跳转、slider 与速度；GSAP timeline 驱动
   `data-trace-index` 与进度条，并联动选中 NodeInspector 的静态形状。
4. 点击第 5 次调用 `encoder.attention.q_proj`：右侧显示该次真实调用的输入/输出 shape、dtype
   与 tensor_ref，并与「STATIC MODEL IR」分栏对照。
5. 刷新页面后历史 Trace 自动重新载入，调用顺序与 id 一致，且没有再发送 POST /trace。
   这证明保存的 JSON 可离线回放，无需重新推理。

## V0.6 验收路径（模型内部分析）

1. 先对 TinyTextModel 运行一次前向 Trace，再打开 **计算分析**：总参数 3,312、
   可训练 3,312；`parameter_summary.total` 与 `ir.summary.total_parameters` 对比为「一致」，
   顶层各层合计等于总参数；共享权重测试模型用 alias 验证只计 16 个参数而非 32。
2. 计算量估算显示输入 `[2, 8]`、`module_hooks_v1`、87.8 KFLOPs；明确列出未覆盖的
   `matmul ×2`、`softmax ×1` 等 FX 算子。估算口径在页面与报告中都标记
   **ESTIMATED**，与实测耗时（**MEASURED**）分栏。
3. Shape/dtype 表按执行 step 列 12 个 leaf 调用（如 `int64 [2, 8] → float32 [2, 8, 16]`）；
   激活区展示真实输出的 mean/std/min/max 和 24 个样本条形，Embedding 展示 16 维向量。
4. 导入 `examples/attention_demo`（4 头 `nn.MultiheadAttention`）并运行 Trace：
   Attention 面板可选层与 1–4 号头，8×8 热力图随头切换。没有返回概率张量的模型
   （如 TinyTextModel 的 `encoder.attention`）被明确列在「无法采集」区。
5. 「下载分析报告」导出 JSON，`measured`（Trace id、耗时、参数、框架核对）与
   `estimated`（FLOPs、未覆盖项）是两个独立字段；报告不把估算当实测。

## V0.7 / V1.0 验收路径（对比、导出、恢复、发布）

1. 将 `examples/pytorch_demo` 与 `examples/compare_demo_v2` 以同一名称的两个版本（v1 / v2）
   上传，顶部「模型对比」同时加载两个 Model IR；也可选择任意两个已解析模型。v2 的已知改动：
   hidden_dim 32→48、vocab 32→40、序列 8→10、ReLU→GELU、移除 k_proj、交换 Attention/FFN
   顺序、新增 post_norm、head 改名为 classifier。
2. 差异结果：节点新增 1（`encoder.post_norm`）、删除 1（`encoder.attention.k_proj`）、
   修改 22、未确定 1 对（`head` ↔ `classifier`，相似度 0.54）；普通边新增 7 / 删除 7 / 修改 0，
   另有 4 条连接因端点未确定而标为「未确定连接」（不再错误显示为相同）。
   修改节点精确列出 `op_type`、`inputs`、`outputs`、`parent_id`、`children`、
   `parameters.trainable` 或 `parameters.details` 等变化。
3. 指标对比：参数 3.3K → 3.9K（+552），层数 1 → 1，输入 `token_ids [2,8]` → `[2,10]`，
   输出 `[2,8,32]` → `[2,10,40]`，两个 Trace 的估算 FLOPs 87.8K → 128K（+40.2K）。
4. 2D 与 3D 使用同一 `DiffOverlay`：新增 / 删除 / 修改 / 未确定四色映射到节点与连接；
   展开全部模块后，2D `data-diff-status` 与 3D 标签的 nodeId→status 集合严格相等，
   左模型独有节点以 ghost 形式进入联合图。截图见 [docs/model-compare.png](docs/model-compare.png)。
5. 工作区工具栏可导出 SVG（自包含 `ve:` 可见边布局）、1.5× PNG 与 Model IR JSON。
   JSON 下载前做契约校验与往返 deep-equal；`compare.cjs` 另外将导出的 JSON 与
   `GET /api/models/{id}/ir` 做深比较，确认与 Model IR 一致。
6. 打开 v1 的 2D 视图 → 折叠全部 → 展开 encoder → 选 `encoder.norm2` → 保存工作区；
   快照含模型 id/name/version、视图 2d、expanded_modules 与 selected_node_id。刷新后默认回到
   3D，点击恢复会回到 v1 的 2D 视图、encoder 展开与 `encoder.norm2` 选中；版本不匹配的快照
   会被 `planWorkspaceRestore` 拒绝（单测覆盖）。
7. 新环境步骤见 [docs/deployment.md](docs/deployment.md)；从空 `MODELVIEW_DATA_DIR` 启动后，
   九套 e2e 依序覆盖导入 → 解析 → 分析 → 对比 → 导出 → 保存恢复，并验证六个内置示例与 3D 五模式。

## V1.0 RC 整改记录（独立复核后）

- 对比模糊匹配从每轮 O(n²)+重算改为「kind/op_type/层级分组 → 相似度只计算一次 → 全局排序」；
  超大桶再按结构/名称缩候选到每节点 32 个，`stats.candidateComparisons` 可审计。
  1000 / 5000 节点测试分别 ≤32k / ≤160k 次，5000 节点本机一次运行 ~0.5s。
- 节点差异补齐 `parent_id`、`children`、`parameters.trainable`、`parameters.details`（dtype/shape/count）。
- `uncertain` 节点对不再进入边匹配映射；所有与不确定节点相连的边标 uncertain 并带原因。
- `buildDiffOverlay` 为 removed/uncertain 的左侧边重建端点（经过 confirmed pair 映射）并断言无悬空边。
- 大型对比（两侧合计 ≥600 节点）走 `modelDiff.worker.ts`；切换模型会 `AbortController` 终止旧 worker。
- 路由页 / AnalysisPanel / TracePlaybackPanel / ThreeStructureScene 懒加载；three 与 React Flow 单独
  vendor chunk；入口 JS 1,293,799→257,552 bytes（gzip 382,505→82,790），>500KB 构建警告消失。
- 真实架构验收（可选依赖 `transformers`、`torchvision`）：ResNet-50 143 ops / 24 modules / 160 edges /
  25,557,032 params，FX 无 warning；官方 BERT 12 层、T5 6+6 层模块树与参数数通过，
  但仍触发 `FX_TRACE_FAILED`/`DYNAMIC_CONTROL_FLOW` 并回退模块树（0 edges），这是明确边界。
- **尚未完成**：用户自有 ReactionT5 / Uni-Mol 权重、真实大型训练模型的完整图 / Trace / 数值交叉验证。
  结论：**V1.0 RC**，不是“正式 100% 验收”。

## Phase 0 · P0 · 项目初始化

- [x] V0.1 确认 Git 仓库，建立 frontend、backend、examples、tests 和 docs 目录。
- [x] V0.1 初始化 React、TypeScript、Vite，使用 Zustand 管理工作区状态。
- [x] V0.1 初始化 Python 和 FastAPI，提供健康检查接口。
- [x] V0.1 配置 pnpm、ESLint、Prettier 和类型检查，记录依赖版本、许可证与商用限制。
- [x] V0.1 配置本地开发环境，验证前端可以调用后端接口。
- [x] V0.1 统一配置、日志和错误响应，能从上传错误定位到对应解析任务。

## Phase 1 · P0 · 模型导入与管理

- [x] V0.1 支持上传 ONNX 文件，校验格式，在隔离环境中解析不可信文件。
- [x] V0.1 记录模型名称、格式、文件大小和版本。
- [x] V0.1 实现文件存储和删除，清理关联的解析结果。
- [x] V0.1 展示上传、解析、成功和失败状态，失败时提供原因和重试入口。
- [x] V0.2 建立模型列表和详情页，支持按版本打开模型。
- [x] V0.2 支持 PyTorch 文件及 Python 模型代码导入，分开管理代码、配置和权重；禁止服务进程直接执行上传代码或不可信反序列化内容。
- [x] V0.2 支持 Safetensors 权重；只有权重的文件（含部分 .pt）提示补充架构或配置。

## Phase 2 · P0 · 模型解析与统一表示

- [x] V0.1 定义前后端共用的 Model IR：模型标识、节点 ID、父子层级、边、张量和参数。分开保存结构、静态属性与运行记录，预留源码、布局和元数据字段。
- [x] V0.1 实现 ONNX Graph Parser，输出 Model IR；用标准 Transformer 样例验证解析结果。
- [x] V0.1 提取节点名称、类型、算子属性和有向连接，检查节点 ID 唯一且边的两端存在。
- [x] V0.1 提取模型和节点的输入输出、Shape、dtype，区分文件声明、静态推断与未知值。
- [x] V0.1 提取参数名称、形状与数量，区分权重和普通输入。
- [x] V0.1 根据可验证的层级或子图识别 Encoder、Attention 和 FFN；融合算子缺少内部结构时只展示实际可见信息。
- [x] V0.2 实现 PyTorch FX 计算图解析，关联模块路径和可用的源码位置。
- [x] V0.2 实现 PyTorch 模块树解析，保留自定义模块层级。
- [x] V0.2 遇到不支持的算子或动态控制流时标明缺失信息，FX 失败时回退到模块树，后续用 Hooks 补充运行数据。

## Phase 3 · P0 · 2D 结构探索

- [x] V0.1 集成 React Flow，建立 2D 工作区。
- [x] V0.1 从 Model IR 自动生成节点与边，保持与原图的 ID 映射。
- [x] V0.1 按节点类别设置颜色和文字标识。
- [x] V0.1 点击节点显示名称、算子类型、属性、输入输出维度和参数。
- [x] V0.1 支持画布缩放、平移和 MiniMap 导航。
- [x] V0.1 支持折叠和展开 Attention 等模块，保留跨模块连接。
- [x] V0.1 实现节点搜索、自动展开祖先模块、居中定位和高亮。
- [x] V0.1 实现自动布局，用多分支样例检查节点遮挡和大图交互性能。
- [x] V0.2 实现层级导航，联动模块树、画布和属性面板；有源码映射时可查看对应代码。

## Phase 4 · P1 · V0.3 3D 结构探索

- [x] 集成 Three.js，复用与 2D 相同的 Model IR。
- [x] 创建场景和相机，初始视角能容纳整个模型。
- [x] 按层级和模块分组设计独立空间布局，支持调整层间距。
- [x] 绘制模块和有向连接线，检查跨层布线。
- [x] 支持旋转、缩放和平移。
- [x] 点击节点定位、高亮并联动属性面板。
- [x] 支持按图层或模块显示与隐藏。
- [x] 支持调整透明度和颜色。
- [x] 双击展开模块，支持拆解、收起和返回上层。
- [x] 一键切换 2D / 3D，保留选中节点和展开状态。

## Phase 5 · P1 · 前向执行与回放

- [x] V0.4 提供隔离的前向执行入口，记录模型版本、输入和运行模式。
- [x] V0.4 注册 PyTorch Forward Hooks，执行结束或失败时移除。
- [x] V0.4 采集模块真实输入输出的 Shape 和 dtype，与静态信息分开显示。
- [x] V0.4 记录执行顺序和耗时，区分同一模块的多次调用。
- [x] V0.4 定义 Trace 格式，通过节点 ID、调用序号和张量引用关联 Model IR，核对实际执行顺序。
- [x] V0.5 先实现标为「结构演示」的展开和连线动画，再用真实 Trace 驱动数据流动画。
- [x] V0.5 支持播放、暂停、继续和逐步执行。
- [x] V0.5 使用 GSAP 时间轴显示进度，跳转时同步高亮当前节点。
- [x] V0.5 点击动画节点查看该次调用的真实输入输出信息。
- [x] V0.5 保存和回放执行记录，验证无需重新推理即可复现执行顺序。

## Phase 6 · P2 · V0.6 模型内部分析

- [x] 统计总参数量和可训练参数量，避免重复统计共享权重。
- [x] 展示各层参数量，并与框架统计结果核对。
- [x] 按执行步骤查看张量维度与数据类型的变化。
- [x] 采集可用的 Attention 权重，明确标注无法采集的层。
- [x] 按层和注意力头展示 Attention 热力图。
- [x] 展示真实采集的中间层激活值。
- [x] 展示特征向量和 Embedding。
- [x] 估算计算量，注明输入尺寸、计算口径和未覆盖算子。
- [x] 生成模型结构与性能报告，区分估算指标和实测数据。

## Phase 7 · P2 · 模型对比与发布

- [x] V0.7 同时加载两个模型或同一模型的两个版本。
- [x] V0.7 匹配对应节点，标出无法确定的匹配关系。
- [x] V0.7 识别模块和连接的新增、删除与修改。
- [x] V0.7 对比层数、参数量、输入输出维度和计算量。
- [x] V0.7 在 2D 图中高亮差异，使用已知改动的模型对验证结果。
- [x] V0.7 在 3D 图中高亮同一组差异。
- [x] V1.0 支持导出 SVG 和 PNG。
- [x] V1.0 支持导出模型结构 JSON，并校验与 Model IR 一致。
- [x] V1.0 保存并恢复工作区，核对模型版本、视图、布局和选中状态。
- [x] V1.0 完成端到端回归测试、使用文档和部署说明，在新环境验证从导入到分析、对比和导出。

## 回归样例与排期参考

| 样例                     | 验证重点                                                                 |
| ------------------------ | ------------------------------------------------------------------------ |
| 标准 Transformer（首轮） | 核对 Encoder、Attention、FFN、残差连接和张量维度；后续比对真实前向记录。 |
| GNN                      | 检查多分支、非线性连接和消息传递路径。                                   |
| T5 / ReactionT5          | 检查 Encoder–Decoder 层级、Cross Attention 和复杂模块展开。              |

按一名熟悉 React、Python 和 PyTorch 的开发者估算：第 1 周准备工程、IR 和 ONNX 解析，第 2 周验收 V0.1，第 3–8 周依次验收 V0.2–V0.7。复杂模型兼容、3D 性能优化和 V1.0 发布另行估时。
