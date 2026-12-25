# ModelView Studio

**AI 模型结构可视化与交互分析平台 · V0.1–V1.0**

把一次真实的 ONNX 或 PyTorch 解析变成可查询、可拆解、可定位的霓虹结构工作台：从输入张量到预测头，
每一层都来自文件里的节点与连接，而不是手绘的示意图。界面按提供的
「霓虹模型可视化工作台」参考图重做。

![模型工作区：Transformer 结构概览](docs/model-workspace.png)

> 开发任务完成 [todo.md](todo.md) 的 **V0.1 到 V1.0 共 70 / 70**：真实 Forward Hooks Trace、
> GSAP 回放、模型内部分析、双版本/双模型对比、2D/3D 差异高亮、SVG/PNG/JSON 导出与工作区恢复
> 均已实现。**当前为 V1.0 RC**（独立复核后的性能 / 漏判 / 连接 / 分包整改见
> [docs/rc-acceptance.md](docs/rc-acceptance.md)）；正式验收仍待用户自有 ReactionT5 / Uni-Mol 真实模型。
> 界面中标注「示例」「结构演示」的模块不冒充真实计算结果。

![PyTorch FX 工作区：真实模块树与源码行号](docs/model-workspace-pytorch.png)

## 已实现的能力

- **模型库**：拖拽或选择 `.onnx` 文件，或切到 PyTorch 页签导入 `.py` 代码、`.json` 配置与
  `.safetensors` / weights-only `.pt` 权重；实时展示上传、解析、成功、失败状态。
- **内置示例模型**：模型库顶部内置 6 个可一键载入的示例：Transformer Demo、TinyTextModel
  v1 / v2、4 头 Attention、Top-2 MoE、双输入多模态。每张卡显示格式、算子 / 模块 / 参数规模
  和亮点标签；点击后自动导入、解析并打开工作区，已载入示例直接显示「打开示例」，不会重复建档。
- **霓虹工作台**：参考图式的顶部导航、模型库 / 模型信息 / 结构树三栏、3D 结构舞台、
  模块详情、执行流程动画与参数分布统计。
- **3D 探索工作台**：3D 控制栏可在「分层架构 / 模块拆解 / Tensor 立体 / 分支网络 /
  动态计算」五种空间表达间切换。分层架构把顶层折叠成 Input → Embedding → 重复 Block 堆叠 →
  Head → Output 的 5 个阶段体积块，显示内部节点数、层数与参数量体积，不再把 17 个小节点
  沿直线挤在一起；拆解模式按拓扑列呈现当前模块的直接子节点流；Tensor 模式聚焦当前节点的
  一张张量体积块（三轴 shape、真实 Trace 统计与 sample 色块）；分支模式沿 Z 轴分出 lane、
  金色标出分叉点；动态计算读取真实 Trace 逐步高亮阶段并显示输入输出 shape。支持整体布局 /
  展开全部 / 折叠全部 / 隐藏连接 / 显示维度 / 显示参数 / 重置视角。详见
  [docs/scene3d-explorer.md](docs/scene3d-explorer.md)。
- **可信的解析链路**：ONNX 在独立子进程中解析；上传的 Python 只在专门的 worker 子进程导入，
  API 进程从不执行它，`.pt` 仅经 `torch.load(weights_only=True)` 读取 state_dict。
- **PyTorch FX + 模块树**：从 `named_modules()` 保留自定义模块层级，用 FX 节点连接数据流，
  并附上 `model.py` 的 forward 调用行号；19 算子 / 3 模块 / 24 边 / 3,312 参数的示例可复验。
- **缺失信息显式回退**：FX 遇到动态控制流会写 `DYNAMIC_CONTROL_FLOW` 警告并降级为模块树；
  未识别的 FX 算子保留为 `other` 并标 `UNSUPPORTED_FX_OP`，不伪造完整图。
- **源码联动与版本切换**：模块树 → 画布 → 模块详情保持联动；「源码」页签高亮 `model.py`
  对应行，同名模型的版本下拉可以按版本打开记录；代码 / 配置 / 权重作为独立 artifacts 管理。
- **统一 Model IR**：节点、边、嵌套模块、张量签名、参数列表与静态属性分开建模；输入输出 ID 可追溯到 ONNX 原图。
- **2D 结构探索**：React Flow 画布、按类别着色、缩放平移、MiniMap、自动 DAG 布局和节点拖动。
  右上角「全屏查看 2D 结构」进入浏览器全屏（不支持或被拒时退化为页面全屏），退出按钮或 Esc
  返回，进入 / 退出后自动重新适配；「适应画布」单独保留，用于一键回到全图视野。
- **模块拆解**：从 `MatMul → Softmax → MatMul` 结构推断 Attention，从 `Linear → Activation → Linear`
  推断 FFN，再归组为 Transformer Block；展开后看到的是实际存在的算子。
- **节点检查器**：点击节点查看 op 类型、属性、输入输出 Shape / dtype / 形状来源、参数量与权重名。
- **节点解释**：点击节点后，概览中的「节点解释」会按 `op_type` 匹配内置词典，显示它是什么、
  有什么作用、看图提示和相关算子。词典是可由
  [moduleExplanations.json](frontend/src/config/moduleExplanations.json) 配置的确定性文本，
  当前 46 条、覆盖六个示例的全部算子 / 模块；新增方法见
  [docs/module-explanations.md](docs/module-explanations.md)。
- **搜索定位**：搜索节点名称或算子类型，自动展开祖先模块并居中高亮。
- **模块详情**：概览 / 参数 / 源码 / 可视化页签；注意力权重热力图与计算量明确标注
  「示例」或「—」，不伪造未采集的数据；计算分析页的 Attention 热力图则是真实采集。
- **执行流程与模型统计**：底部流程卡片与时间轴按 IR 结构推导（标注「结构演示」），
  参数分布按顶层使用者的权重归属计算。
- **真实 Forward Trace**：PyTorch 模型可点击「动态演示 → 运行前向 Trace」。隔离 worker 注册
  Forward Hooks 执行一次 inference，记录每次模块调用的 sequence、call_index、耗时、真实输入/
  输出 shape 与 dtype，并用 node_id / call_key / tensor_ref 关联静态 Model IR；成功或异常后
  都移除 hooks。Trace 单独存于 `traces/<id>.json`，不改写静态 IR。
- **GSAP 回放**：时间轴支持播放、暂停、继续、逐步、滑杆与速度；切换步骤会高亮当前节点，
  右侧显示该次调用的真实张量信息并与静态字段分栏对照。刷新页面后可重新载入历史 Trace，
  无需再次推理即可复现调用顺序。
- **模型内部分析（V0.6）**：`计算分析` 页签汇总总参数 / 可训练参数 / 冻结参数 / 共享权重别名，
  与框架 `named_parameters` 核对并展示顶层各层参数量；按执行 step 展示输入输出 shape/dtype；
  展示真实激活统计（mean/std/min/max、前 24 个样本条形）；展示 Embedding 的 16 维特征向量；
  对 `nn.MultiheadAttention` 采集逐层逐头概率权重并绘制可切换头的热力图；没有返回概率张量的
  Attention 层明确标为「无法采集」。
- **FLOPs 估算与报告**：按 `example_inputs` 的真实形状做 `module_hooks_v1` 模块级估算，
  输入尺寸、公式、已覆盖调用与未覆盖 FX 算子（matmul / softmax 等）都显示在页面上；
  「下载分析报告」导出 JSON，`measured` 与 `estimated` 字段严格分开。
- **模型对比（V0.7）**：顶部「模型对比」同时加载两个已解析模型，或同一名称的 v1 / v2；
  逐节点匹配后列出新增、删除、修改及「未确定匹配」的候选对，并识别连接的新增 / 删除 / 修改。
  对比层数、参数量、输入输出维度与最新 Trace 的估算计算量；2D 和 3D 用同一份差异 overlay
  高亮（左模型独有节点以 ghost 加入联合图）。
- **导出与工作区（V1.0）**：工作区工具栏导出当前可见布局的自包含 SVG、1.5× PNG 与结构 JSON；
  JSON 在下载前做契约校验与往返 equal，E2E 再与 `GET /ir` 深比较。可保存/恢复模型版本、
  视图、模块展开布局与选中节点（`localStorage` 快照，刷新后一键恢复）。
- **可回退的管理操作**：删除前确认，删除模型目录与结构缓存；解析失败可重试。

![节点检查器：搜索 Softmax，自动展开所在模块并查看真实维度](docs/softmax-inspector.png)

![节点解释：点击 Softmax 后查看定义、注意力中的作用和看图提示](docs/module-explanation.png)

![2D 结构图：触发搜索后聚焦 Attention 内部 Softmax](docs/model-workspace-2d.png)

![PyTorch 源码映射：encoder.attention.q_proj 对应 model.py 第 19 行](docs/pytorch-source-map.png)

![3D 分层架构：5 个阶段体积块（Input → Embedding → Transformer block ×2 → Head → Output）](docs/model-workspace-3d-threejs.png)

![动态演示：真实 Forward Trace、GSAP 时间轴与本次调用的真实输入输出](docs/trace-playback.png)

![计算分析：4 头 Attention 热力图与按执行步骤的 Shape / dtype 变化](docs/analysis-panel.png)

![模型对比：同一模型 v1 / v2 的指标、2D 差异图与未确定匹配](docs/model-compare.png)

![3D 差异：同一组差异在 Three.js 场景中的四色高亮](docs/model-compare-3d.png)

## 快速开始

要求：Python ≥ 3.11、[uv](https://docs.astral.sh/uv/)、Node.js ≥ 22.12（Vitest 5 的要求）、pnpm 12。

### 一键启动（推荐本地开发）

```bash
./start.sh
```

脚本会同时启动后端（`:8000`）和 Vite 前端（`:5173`），就绪后打印页面、健康检查与 API 文档地址；
按 **Ctrl+C** 会一起停止前后端。如果 5173 已被其他程序占用，会自动使用 5174–5180 的首个空闲端口
并打印实际地址；也可以指定 `MODELVIEW_FRONTEND_PORT=5175 ./start.sh`。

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
新环境、前端静态产物与反向代理的完整步骤见 [docs/deployment.md](docs/deployment.md)。

如果 5173 已被其他项目占用，可换一个端口：

```bash
cd frontend
pnpm exec vite --host 127.0.0.1 --port 5174 --strictPort
```

![内置示例模型：六个一键载入的示例卡片与统计信息](docs/model-library-examples.png)

### 3. 用示例模型验证

最省事的方式是从模型库顶部的「内置示例模型」里点「载入并查看」（Transformer Demo、
TinyTextModel v1/v2、TinyAttention、TinyMoE、TinyMultimodal）；以下手动上传步骤用于逐项检验：

在模型库页面选择或拖入 [transformer_demo.onnx](examples/transformer/transformer_demo.onnx)，
名称可填 `Transformer Demo`，然后点击「上传并开始解析」。解析完成后点击「打开结构」：

1. 默认进入 **3D 分层架构**：画面是 5 个阶段体积块（Input → Embedding →
   Transformer block ×2 → Prediction head → Output），HUD 显示「5 阶段 · 38 内部节点 ·
   3 层结构」，右侧 Attention 详情与底部「结构演示」流程保持同步。「显示维度 / 显示参数」
   会把真实 shape 与阶段参数合计写进标签；图层显示 / 外观设置 / 重置视角 / 全屏仍在。
2. 点击上方 **2D 结构图**：会聚焦当前选中的 Attention（可见 17 个节点）；
   点击右上角「折叠全部模块」恢复 6 个顶层节点的全局概览。
3. 点击左侧结构树中 Block 的展开箭头，可看到 Attention / FFN 与真实算子；
   在结构树搜索 `Softmax`，会自动展开祖先模块、切到 2D 并居中高亮目标节点。
4. 右侧详情中切换「可视化」查看 `float32 [batch, 8, 8]`，切换「参数」查看 `axis = -1`、
   权重名与算子属性。热力图标注为示例，不是实际前向权重。
5. **双击 `Transformer block ×2` 阶段块**会进入「模块拆解」，显示这个 Block 的 12 个直接
   子节点；拆解内点 `Attention` 可继续进入 4 个直接子节点，再点 Softmax 看细节。
6. 「← 返回分层架构」回到阶段总览；切到 2D 时完整的展开模块和选中 Attention 会保留，
   再切回 3D 仍是 5 个阶段块（选中节点保持）。

示例模型由 [generate_demo.py](examples/transformer/generate_demo.py) 生成：两层 pre-norm
Transformer，包含 36 个 ONNX 算子、45 条边、6 个推断模块（其中 2 个 Attention、
2 个 FFN、2 个 Transformer block）以及 40,514 个权重参数。它是结构样例，不是训练过的模型。

### 4. 用 PyTorch 示例验证（V0.2）

模型库切到 **PyTorch / Safetensors**，选择
[examples/pytorch_demo/model.py](examples/pytorch_demo/model.py)、
[config.json](examples/pytorch_demo/config.json) 和
[weights.safetensors](examples/pytorch_demo/weights.safetensors)，名称可填 `TinyTextModel Demo`。
解析完成后点击「打开结构」：

1. 默认选中 `encoder.attention`，左侧模块树保留 `encoder → attention → q_proj` 等别名层级；
   底部流程与统计由同一份 IR 推导。
2. 点「源码」查看 `model.py` 中 `class MiniAttention` 的定义；展开 `encoder.attention`
   并选择 `q_proj`，源码高亮第 19 行的 forward 调用，切到 2D 图仍保持选中。
3. 同一名称的两个版本可通过「模型信息 → 版本」下拉选择；每个版本是独立 model id。
4. 只选择权重时会看到「请补充模型代码 .py（可选 config.json）」的提示；
   直接调用 API 返回 `422 ARCHITECTURE_REQUIRED`。
5. 示例期望 IR：19 个算子、3 个模块、24 条边、3,312 个参数、输入 `[2, 8]`、输出 `[2, 8, 32]`。
   `weights.safetensors` 是随机初始化的权重，用于验证加载链路，不代表训练效果。
   需要重新生成时运行 `python examples/pytorch_demo/make_weights.py`。

`uv sync` 会安装 PyTorch 与 Safetensors（当前锁定 torch 2.16.0 / safetensors 0.8.0）。

### 5. MoE / 多模态架构健壮性样例（V0.2 解析器的额外验证）

- **MoE**：[examples/moe_demo/model.py](examples/moe_demo/model.py) 含 `TopKRouter`、
  `SparseMoEBlock` 与 4 个 `Expert`；`nn.ModuleList` 的层级在 3D/模块树中保留，`topk` /
  `where` 路由算子可被 FX 跟踪。期望 47 个算子、7 个模块、66 条边、5,408 个参数、无 warning。
- **多模态**：[examples/multimodal_demo/model.py](examples/multimodal_demo/model.py) 含
  `VisionEncoder`（Conv2d patch）、`TextEncoder`、`CrossModalAttentionFusion` 与分类头；
  两个输入 `pixel_values [2, 3, 8, 8]` 和 `token_ids [2, 6]` 同时保留，输出 `[2, 4]`。
  期望 24 个算子、3 个模块、28 条边、3,444 个参数、无 warning。

两组样例都通过模型库的 **PyTorch / Safetensors** 页签以真实 UI 导入（`config.json` +
`weights.safetensors` 可选）。截图见 [MoE 工作区](docs/model-workspace-moe.png) 和
[多模态工作区](docs/model-workspace-multimodal.png)。重新生成权重可运行各自的 `make_weights.py`。

### 6. 真实 Trace 回放（V0.4 / V0.5）

打开已解析的 PyTorch 模型，切到 **动态演示**，点击「运行前向 Trace」：

1. 隔离 worker 执行 `example_inputs()` 的一次 `inference` 前向，生成 15 个 TinyTextModel hook 事件；
   页面显示 model 版本、`inference` 模式、输入 `token_ids [2, 8] int64` 与总耗时。
2. 调用列表按真实 sequence 排列并标出 call_index；点击「第 5 次调用 `encoder.attention.q_proj`」
   同步高亮节点，右侧把「STATIC MODEL IR」和「REAL RUN · 本次调用」的 shape/dtype 分开显示，
   并列出本事件输入输出 tensor_ref（例如 `e0004:in:0` / `e0004:out:0`）。
3. 点击播放由 GSAP timeline 推进进度条；可暂停、继续、上一步/下一步、首尾、slider 与 0.5–2× 速度。
4. 已保存的 Trace 在刷新后仍可从「历史 Trace」载入，调用顺序相同且不会重新运行模型。
5. 目前只支持 PyTorch；ONNX 在动态演示页签上禁用并给出明确提示。仅使用 `example_inputs()`，
   不保存完整张量；Trace 文件包含 shape/dtype/order/timing，以及 V0.6 的有上限激活统计、
   前 24 个样本值和可选的 Attention 概率矩阵。

### 7. 模型内部分析与报告（V0.6）

对已运行 Trace 的 TinyTextModel 切到 **计算分析**。

1. **参数**：总参数 / 可训练 / 冻结参数来自 `named_parameters(remove_duplicate=True)` 和
   `requires_grad`；共享权重按 tensor id 只计一次，别名另计。页面的「框架核对」将 IR 的
   3,312 与 framework 统计对比为「一致」，顶层各层合计也等于总参数。
2. **Shape / dtype**：12 个 leaf 调用按 sequence 列出，如 `int64 [2, 8] → float32 [2, 8, 16]`。
3. **激活 / Embedding**：每个 leaf 输出显示真实 mean/std/min/max 与前 24 个样本组成的条形；
   `embedding` 输出展示第一个样本、第一个 token 的 16 维特征向量（真实输出样本，不是权重）。
4. **FLOPs（标记 ESTIMATED）**：输入 `[2, 8]`、`module_hooks_v1`、估算 87.8 KFLOPs / 43.9 KFLOPs
   MACs。未覆盖的 `matmul ×2`、`softmax ×1`、`transpose ×1` 等 FX 函数算子明确列出；
   不计 bias 加法与 Attention 容器融合实现。实测耗时来自 Trace，单独标为 MEASURED。
5. **真实 Attention**：导入 [examples/attention_demo](examples/attention_demo/model.py)（32 词表、
   16 维、4 头的 `nn.MultiheadAttention`；12 节点 / 3 模块 / 17 边 / 3,280 参数）后运行 Trace，
   在计算分析中切换 Attention 层与 1–4 号头，查看 8×8 query × key 热力图。TinyTextModel 的
   `encoder.attention` 没有返回概率张量，页面会把它列在「无法采集 Attention 权重的层」。
6. **报告**：页面右上角「下载分析报告」或报告区的按钮导出 JSON；报告包含结构、measured
   Trace / 参数 / 框架核对，以及独立的 estimated FLOPs 字段，不把估算写成实测。

### 8. 模型对比、导出与工作区恢复（V0.7 / V1.0）

「模型对比」页可从顶部导航进入，也可以用 `/compare?left=ID&right=ID` 直接打开；
选择同一模型的两个版本即可先做同架构演进对比。

1. **已知改动模型对**：把 `examples/pytorch_demo`（v1）与
   [examples/compare_demo_v2/model.py](examples/compare_demo_v2/model.py)（v2）同名上传。
   v2 的改动是 hidden_dim 32→48、vocab 32→40、序列 8→10、ReLU→GELU、移除 `k_proj`、
   交换 Attention / FFN 顺序、新增 `post_norm`、`head` 改名 `classifier`。
2. **确定性差异**：节点新增 1、删除 1、修改 22、未确定 1 对（`head` ↔ `classifier`，相似度
   0.54）；普通边新增 7、删除 7、修改 0，另有 4 条与不确定节点相连的边标为「未确定连接」。
   修改项展开可看到 `op_type`、`inputs`、`outputs`、`parent_id`、`children`、
   `parameters.trainable`、`parameters.details` 等具体字段。未确定的匹配不会被说成已确定的新增/删除。
3. **指标表**：层数 1 → 1、参数 3.3K → 3.9K（+552）、输入 `token_ids int64 [2,8]` →
   `[2,10]`、输出 `[2,8,32]` → `[2,10,40]`、FLOPs 87.8K → 128K（+40.2K，需双方有 Trace）。
4. **2D / 3D 同一差异集**：`modelDiff.ts` 产出 `DiffOverlay`，React Flow 节点/边与 Three.js
   几何、标签、连接线共用；左模型缺失节点以 ghost 并入联合图。e2e 逐 nodeId 对比 2D 与
   3D 的 `data-diff-status` 集合完全一致（顶层默认展开，可「展开全部模块」核对嵌套差异）。
5. **导出**：工作区顶部 `SVG / PNG / JSON`。SVG 自包含可见图，PNG 由 SVG 在 Canvas 生成
   1.5×；JSON 是当前 Model IR 的 pretty 文本，导出前检查 summary 不变量和 JSON 往返相等。
   E2E 还把下载 JSON 与 `/api/models/{id}/ir` 深比较。截图见
   [docs/model-compare.png](docs/model-compare.png) 与 [docs/model-compare-3d.png](docs/model-compare-3d.png)。
6. **工作区保存/恢复**：工具栏「保存」记录模型 id/name/version、视图、expanded_modules 和
   selected_node_id 到 `localStorage['modelview.workspace.v1:<modelId>']`。刷新后点「恢复」，
   会回到保存的 2D/3D/Trace/Analysis 视图、展开布局与选中节点；跨版本快照与失效节点会被
   `planWorkspaceRestore` 拒绝或过滤。e2e 也核对了保存的 v1 版本号。
7. 部署、全新 `MODELVIEW_DATA_DIR` 的冷启动验收以及前后端拆分说明见
   [docs/deployment.md](docs/deployment.md)。

### 9. V1.0 RC 复核整改

- 对比模糊匹配从逐轮 O(n²) 重算改为「kind / op_type / depth 分组 + 单次相似度缓存 +
  全局排序」；超大桶按结构 / 名称缩候选到每节点 32 个，并输出候选数 stats。
  1000 / 5000 节点回归通过，5000×5000 合成本机约 0.5s。
- `parent_id`、`children`、`parameters.trainable`、`parameters.details`（dtype / shape /
  count）现在参与修改判断；uncertain 节点不再进入边匹配映射，相关连接标为「未确定」。
- 联合图会重映射 removed / uncertain-left 边的端点，并断言所有边均有节点目标。
- ≥600 节点对比走 Web Worker；路由与重型面板懒加载；入口 JS 1.29MB→258KB，
  three / React Flow 单独 vendor chunk，>500KB chunk 警告消失。
- 官方 ResNet-50 通过完整 FX 图验收；官方 BERT 12 层 / T5 6+6 层通过模块树与参数验收，
  但明确记录 `FX_TRACE_FAILED` fallback（0 edges）。详情与仍未完成的真实科研模型验收见
  [docs/rc-acceptance.md](docs/rc-acceptance.md)。

## 工程结构

```text
.
├── backend/
│   ├── api/routes.py          # /api/models、/pytorch、/parse、/ir、/source、删除
│   ├── core/                  # 配置、错误协议、日志
│   ├── schemas/model_ir.py    # 前后端共用的 Model IR
│   ├── schemas/trace.py       # TraceRun / TraceEvent / TraceTensor 格式
│   ├── parsers/
│   │   ├── onnx_parser.py     # ONNX → IR；Attention / FFN / Block 结构推断
│   │   ├── pytorch_parser.py  # FX + 模块树 + 源码/参数；失败回退与 warnings
│   │   ├── pytorch_worker.py  # PyTorch 代码只在此子进程导入、运行与加载权重
│   │   ├── pytorch_runner.py  # PyTorch 超时、隔离环境与子进程管理
│   │   ├── pytorch_trace.py   # Forward Hooks 采集 shape/dtype/order/timing
│   │   ├── pytorch_trace_worker.py # 隔离前向执行与最多 30s 超时
│   │   ├── pytorch_trace_runner.py
│   │   ├── pytorch_analysis.py # 参数量 / Attention / FLOPs 估算口径
│   │   ├── onnx_worker.py     # 子进程入口
│   │   └── runner.py          # ONNX 超时与子进程管理
│   ├── repository.py          # SQLite 元数据与解析状态
│   ├── example_catalog.py     # 六个内置示例的 slug / 描述 / 统计 / 确定性 model id
│   ├── service.py             # 上传存储、解析状态机、清理
│   └── main.py                # FastAPI 应用工厂
├── frontend/
│   ├── src/components/        # 模型库、画布、详情、模块树、3D 舞台、流程、统计
│   ├── src/pages/             # 模型库 / 模型工作区
│   ├── src/pages/ModelComparePage.tsx  # 模型对比：选择版本、指标、差异清单与 2D/3D 舞台
│   ├── src/lib/graph.ts       # 可见节点、边重映射、搜索的纯函数
│   ├── src/lib/modelDiff.ts   # 节点匹配、差异分类、不确定匹配、可见边投影
│   ├── src/lib/modelDiffAsync.ts # ≥600 节点时转 Worker，支持 AbortSignal
│   ├── src/workers/modelDiff.worker.ts # 大型模型对比离线计算
│   ├── src/lib/modelExport.ts # SVG/PNG 结构图与 Model IR JSON 导出/校验
│   ├── src/lib/workspacePersistence.ts # v1 工作区快照 schema 与恢复计划
│   ├── src/lib/modelInsight.ts # 结构流程、参数分布、排序的结构推导
│   ├── src/lib/modelScene3D.ts # 3D 拓扑层 × 模块分组的纯函数布局
│   ├── src/components/ThreeStructureScene.tsx # Three.js 场景、相机、OrbitControls、交互
│   ├── src/components/TracePlaybackPanel.tsx  # 动态演示：运行、历史选择、GSAP 回放
│   ├── src/components/AnalysisPanel.tsx      # 计算分析：参数、FLOPs、激活、Attention、报告
│   ├── src/components/WorkspaceToolbar.tsx   # 导出 SVG/PNG/JSON 与保存/恢复工作区
│   ├── src/components/ExampleShelf.tsx        # 模型库顶部内置示例卡片与一键载入
│   ├── src/types/trace.ts      # Trace 的 TypeScript 映射
│   ├── src/visualization/     # 布局
│   ├── src/stores/            # Zustand 工作区状态
│   └── src/types/model.ts     # Model IR 的 TypeScript 映射
├── examples/transformer/      # 可复现的示例 ONNX 与生成脚本
├── examples/pytorch_demo/     # V0.2 示例：model.py、config.json、weights.safetensors
├── examples/moe_demo/         # V0.2 健壮性样例：Top-2 MoE + 4 个 Expert
├── examples/multimodal_demo/  # V0.2 健壮性样例：图像/文本双输入 + 跨模态注意力融合
├── examples/attention_demo/   # V0.6 4 头 Attention 权重采集样例（3280 参数）
├── examples/compare_demo_v2/   # V0.7 已知改动对比样例（v2：19 算子 / 3,864 参数）
├── tests/                     # API 与解析器测试
├── tests/test_real_models.py  # 可选：官方 ResNet-50 / BERT / T5 真实架构验收
├── docs/                      # 架构、依赖许可证、截图
└── todo.md                    # 开发清单与当前完成百分比
```

## API 一览

| 方法     | 路径                                 | 作用                                                                                                    |
| -------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `GET`    | `/api/health`                        | 健康检查                                                                                                |
| `GET`    | `/api/models`                        | 模型记录列表                                                                                            |
| `GET`    | `/api/examples`                      | 内置示例目录、summary 与已载入状态（`imported_model_id`）                                               |
| `POST`   | `/api/examples/{slug}/import`        | 将内置示例复制到数据目录（确定性 id，幂等）；随后调用 `/parse` 即可                                     |
| `POST`   | `/api/models`                        | `multipart/form-data` 上传 `.onnx`（`file`、可选 `name`、`version`）                                    |
| `POST`   | `/api/models/pytorch`                | 上传 `code`（`.py`，必需）+ 可选 `config`（`.json`）与 `weights`（`.safetensors` / weights-only `.pt`） |
| `GET`    | `/api/models/{id}`                   | 单条记录与解析状态                                                                                      |
| `POST`   | `/api/models/{id}/parse`             | 排队解析（`202`，后台执行）                                                                             |
| `GET`    | `/api/models/{id}/ir`                | 获取 Model IR；未就绪/失败时返回 `409` 和稳定错误码                                                     |
| `GET`    | `/api/models/{id}/source`            | 读取上传的 `model.py` 源码；ONNX 返回 404 `SOURCE_NOT_AVAILABLE`                                        |
| `POST`   | `/api/models/{id}/trace`             | 隔离执行一次 PyTorch inference 前向，保存并返回 `TraceRun`                                              |
| `GET`    | `/api/models/{id}/traces`            | 已保存 Trace 的摘要列表                                                                                 |
| `GET`    | `/api/models/{id}/traces/{trace_id}` | 读取已保存 Trace，用于离线回放                                                                          |
| `DELETE` | `/api/models/{id}`                   | 删除记录、模型文件与 IR 缓存                                                                            |

错误统一为 `{"error": {"code": "...", "message": "..."}, "request_id": "..."}`；
响应带 `X-Request-ID`，服务日志用同一 request id 与 `model_id` 定位任务。

## 验证

```bash
# 后端：解析器、IR 不变量、上传/解析/IR/删除/失败重试/上传上限
.venv/bin/python -m pytest

# 前端：嵌套展开、搜索、2D/3D 布局、布局无重叠与性能、Zustand
cd frontend
pnpm test
pnpm typecheck
pnpm lint
pnpm format:check
pnpm build
```

浏览器端到端脚本：[tests/e2e/smoke.cjs](tests/e2e/smoke.cjs)（ONNX 全链路）、
[tests/e2e/pytorch.cjs](tests/e2e/pytorch.cjs)（PyTorch 导入 / 源码行号 / 版本切换）、
[tests/e2e/three.cjs](tests/e2e/three.cjs)（Three.js 图层、外观、3D 选择、双击展开、2D 切换）
、[tests/e2e/architectures.cjs](tests/e2e/architectures.cjs)（MoE / 多模态 UI 导入）与
[tests/e2e/trace.cjs](tests/e2e/trace.cjs)（真实前向 Trace、GSAP 回放、刷新后离线回放）、
[tests/e2e/analysis.cjs](tests/e2e/analysis.cjs)（V0.6 参数 / FLOPs / Attention / 报告下载）与
[tests/e2e/compare.cjs](tests/e2e/compare.cjs)（V0.7/V1.0 版本对比、2D/3D 差异、导出与恢复）、
[tests/e2e/examples.cjs](tests/e2e/examples.cjs)（六个内置示例的一键载入、解析与幂等）与
[tests/e2e/scene3d-explorer.cjs](tests/e2e/scene3d-explorer.cjs)（3D 五模式、显示开关、
拆解、Tensor 激活统计、分支与真实 Trace 步进）。
它们需要本机已安装 Playwright 和 Chromium；无头模式脚本会启用 SwiftShader WebGL：

```bash
MODELVIEW_BASE_URL=http://127.0.0.1:5173 \
MODELVIEW_API_URL=http://127.0.0.1:8000 \
PLAYWRIGHT_PATH="$HOME/.npm-global/lib/node_modules/playwright" \
node tests/e2e/smoke.cjs
node tests/e2e/pytorch.cjs
node tests/e2e/three.cjs
node tests/e2e/architectures.cjs
node tests/e2e/trace.cjs
node tests/e2e/analysis.cjs
node tests/e2e/compare.cjs
node tests/e2e/examples.cjs
node tests/e2e/scene3d-explorer.cjs
```

## 配置

| 变量                              | 默认值                  | 说明                                                           |
| --------------------------------- | ----------------------- | -------------------------------------------------------------- |
| `MODELVIEW_DATA_DIR`              | `backend/data`          | SQLite、模型文件与 IR 的存储目录                               |
| `MODELVIEW_MAX_UPLOAD_BYTES`      | `134217728`（128 MB）   | 单个模型（ONNX 文件或 PyTorch 代码+配置+权重）的总上传上限     |
| `MODELVIEW_PARSE_TIMEOUT_SECONDS` | `30`                    | 解析子进程超时时间（秒）                                       |
| `MODELVIEW_LOG_LEVEL`             | `INFO`                  | 后端日志级别                                                   |
| `VITE_API_BASE`                   | 空（使用同源 `/api`）   | 前后端分开部署时的 API 基础 URL                                |
| `MODELVIEW_BACKEND_URL`           | `http://127.0.0.1:8000` | 启动 Vite dev/preview 时的 `/api` 代理目标（后端端口改变时用） |

## 设计与边界

- 详细架构见 [docs/architecture.md](docs/architecture.md)：Model IR、解析状态机、模块推断、
  嵌套展开的可见图算法和安全边界。
- 版本、许可证与商用限制见 [docs/dependencies.md](docs/dependencies.md)。
- ONNX 是数据文件，只在独立 `onnx_worker` 中解析；PyTorch 的 `.py` 只在独立 `pytorch_worker`
  子进程里导入和执行，API 进程从不 `import` 上传代码。`.pt` 只经 `torch.load(weights_only=True)`
  读取 state_dict，Safetensors 只读张量，不反序列化任意 Python 对象。
  子进程隔离与超时只是第一层防护，**不是**面向公网服务的安全沙箱；公网部署应放入容器/无网络、
  只读文件系统的操作系统沙箱。
- 子图识别是结构推断，会明确标记 `inferred`，不声称能还原训练时的 Python 源码语义。
  `trainable` 在 ONNX 中无法可靠判断，检查器如实显示不可用。
- 模型对比的「未确定」不是「相同」：仅当结构 / 形状证据和名称都支持、且候选唯一时才接受
  模糊匹配；否则保留为不确定或新增 / 删除。连接差异按可见端点与 tensor / port 字段匹配。
  模块详情里的「注意力权重（示例）」是固定的示例数据；底部「执行流程动画」仍是按 IR
  推导的「结构演示」，而「动态演示」的 Trace 与「计算分析」的激活 / Attention 来自真实 Hooks。
- 导出与工作区快照在浏览器本地完成：SVG / PNG 来自当前可见 Model IR 布局，不包含运行
  张量值；JSON 是 Model IR 的逐字段副本而不是模型摘要。工作区快照只写 localStorage，
  不传后端；换浏览器需要重新保存。保存的视图如果因模型版本变化而失效，会被明确拒绝。
- 3D 场景是用 Three.js 0.162 对静态 IR 的独立空间布局与交互（选择 / 展开 / 显隐 / 样式），
  不是执行轨迹的可视化；场景超过 500 个可见节点时会提示折叠模块或切换 2D。
- Trace 目前仅支持 PyTorch 的 `inference` 与 `example_inputs()`（ONNX 返回 422
  `TRACE_UNSUPPORTED_FORMAT`）；默认只保存 shape/dtype、顺序与耗时，V0.6 额外保存有上限的
  激活统计、前 24 个样本值，以及模块需要时返回的 Attention 概率权重，不保存完整张量值。
  每次 Trace 在独立 worker 内重新导入模型代码，成功/异常都在 `finally` 中移除 hooks；
  前向异常会保存为 `status=failed` 的历史记录。没有在 API 进程中执行任何上传代码。
- V0.6 的 FLOPs 是 `module_hooks_v1` 的**估算**而非 Profiler 或硬件实测：Linear/Conv2d 用
  真实输入输出 shape，Normalization 与逐元素激活为近似，bias、FX 函数算子与融合容器
  未计入。报告和页面都把估算（ESTIMATED）与 Trace 真实耗时（MEASURED）分栏。
- PyTorch FX 使用示例输入（`example_inputs()`）时的 Shape 是静态推断出来的，不是 Hooks 采集的
  运行结果；未提供示例输入时维度显示未知。FX 无法跟踪动态控制流时只保留 `named_modules()`
  的模块树，不伪造边。
- 视觉装饰全部由 CSS 与内联 SVG 绘制，未引入额外图片素材或图像生成产物；参考图只用于版式还原。

## 第三方与许可证提示

React Flow（`@xyflow/react`，MIT）的署名保留在画布右下角；若移除署名，需要按它的条款订阅
React Flow Pro。字体内嵌使用 SIL OFL-1.1。未把 Netron、Torchview 或 Model Explorer 的代码
作为依赖打包，只作为产品与交互设计的参考。
