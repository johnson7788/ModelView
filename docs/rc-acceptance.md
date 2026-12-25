# V1.0 RC 复核整改与真实模型验收

## 结论

`2f15aa3` 的 70 / 70 是**开发任务清单完成度**，不是正式产品验收结论。本次按独立复核意见
完成 P0 / P1 / P2 整改后，状态仍为 **V1.0 RC**：工程、示例与自建测试已通过，官方
ResNet-50 与官方 BERT / T5 架构已完成有限验收；用户自有 ReactionT5 / Uni-Mol 权重及其
训练态数值仍需要单独验收。

## 复核问题与整改

| 复核问题               | 整改与证据                                                                                                                                                                                                                                                                                   |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P0 模糊匹配 O(n³) 风险 | `compareNodes` 先用 `kind / op_type / depth` 分组，每组只计算一次相似度并排序扫描。超大桶再按结构 / 名称子桶限制到每节点 32 个候选；`stats.candidateComparisons` 可审计。1000 节点测试 ≤32k 次，5000 节点测试 ≤160k 次；5000×5000 合成本机约 0.45–0.57s（Vitest）。旧算法该规模约 417 亿次。 |
| P0 层级/参数漏判       | `textChanges` 增加 `parent_id`（经 pair map 判断）、`children`（排序后比较）、`parameters.trainable`、`parameters.details`（name + dtype + shape + count）。单测将一个节点从 encoder 移到 decoder，同时改变 requires_grad 和 weight shape，三类字段均被标出。                                |
| P1 uncertain 影响连接  | uncertain pair 从 `leftToRight` 映射表移除；任何端点属于 uncertain 节点的左/右边都直接成为 `uncertain` 并带原因，不再参与精确匹配。真实 fixture 的边结果从旧 `新增8/删除8/修改1` 更新为 `新增7/删除7/修改0/未确定4`。                                                                        |
| P1 union 图删除边端点  | `buildDiffOverlay` 用 confirmed pair map 重映射 `removed` / `uncertain-left` 边端点；左模型独有节点与 uncertain-left ghost 一并加入 union，加入后断言所有边源/目标都在节点集合中。单测覆盖 fuzzy 改 id 后删除边仍可连接到 right id。                                                         |
| P2 首页 JS 体积        | 三个路由改为 `React.lazy`；AnalysisPanel / TracePlaybackPanel / ThreeStructureScene 懒加载；Three 与 React Flow 拆 vendor chunk。入口 JS 1,293,799→257,552 B（gzip 382,505→82,790），单个 three-vendor 499.4KB 低于 Vite 500KB 警告；仍保留依赖 `use no memo` directive 的无害提示。         |
| 大型模型阻塞 UI        | 两侧合计 ≥600 节点时，`buildModelDiffAsync` 使用专有 `modelDiff.worker.ts`；`AbortController` 取消旧 worker，切换版本/模型不会累积后台旧任务。浏览器实测 300+300 节点走 Worker 成功返回（candidateComparisons=9600，27ms）。                                                                 |

## 测试证据

- 后端 `pytest`：**62 passed**（含 3 项可选真实架构测试、11 项内置示例测试、10 项 Hub 配置推导/并发恢复测试；未安装可选依赖时真实架构 3 项 skip）。
- 前端 `pnpm test`：**51 passed**，含 1000 / 5000 节点性能回归、uncertain 传播、union 端点、
  节点解释词典匹配与示例 op_type 全覆盖、阶段体积 / 拆解 / Tensor / 分支布局、
  Worker threshold 与持久化测试。
- `pnpm lint`、`typecheck`、`build` 通过。九套 E2E 与 `vite preview` 构建产物回归通过
  （compare E2E 更新为 18 条差异连接、4 条 uncertain 连接；展开/选中/导出/恢复全部保持）。
- 真实架构测试可在安装可选依赖后复跑：`uv pip install transformers torchvision`
  （本次 `transformers 5.27.1`、`torchvision 0.29.2`、`torch 2.16.0`）。

### ResNet-50（官方 torchvision 类，随机权重）

- `resnet50(weights=None)`：**143 op / 24 modules / 160 edges / 25,557,032 params**。
- `ir.summary.total_parameters == sum(p.numel() for p in model.parameters())` 且与框架
  `named_parameters()` 一致；`warnings == []`；FX 图包含 53 个 `Conv2d`、53 个
  `BatchNorm2d`、16 个 `Bottleneck` 与 16 个残差 `add`。
- 这是结构 / 参数验收；`weights=None`，不做数值正确性验收。

### BERT（官方 transformers `BertModel`，12 层、缩小隐藏维、随机权重）

- 配置 `BertConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=4, ...)`：
  **139 op / 88 modules / 0 edges / 199 parameter tensors / 108,928 params**；参数与
  `model.parameters()` 完全一致；可数出 12 个 `encoder.layer.*`。
- **重要边界**：官方 HF BERT 仍触发 `DYNAMIC_CONTROL_FLOW`（FX 符号化失败：
  `Proxy object does not support item assignment`），按既定策略回退模块树，因此 0 edges；
  `input_count=9` 是签名回退的已知结果。`collect_forward_trace` 成功（214 events，包含
  真实输出统计）。不能把它说成“完整 FX 图验证通过”。

### T5（官方 transformers `T5ForConditionalGeneration`，6+6 层、缩小隐藏维、随机权重）

- 6 encoder blocks + 6 decoder blocks，模块名中同时有 `SelfAttention` 和
  `EncDecAttention`（cross-attention）；**158 op / 121 modules / 0 edges / 127,360 params**；
  参数与框架一致；trace 成功（266 events）。
- 同 BERT：官方 HF T5 走 `FX_TRACE_FAILED` → 模块树 fallback（0 edges）。因此可以验收
  “已发现其层 / 跨注意力模块与参数”，不能验收“完整的 T5 计算图可视化”。
  跨注意力的概率热力图仍受模块返回格式限制，不能宣称全部采集。

### 仍未完成 / 不能宣称

- 未获得用户自有 ReactionT5 / Uni-Mol 模型的有效权重与配置，因此没有做真实科研模型的
  前向、Attention 数值、训练态或架构改进对比验收；本次不把无人值守的合成配置说成它们。
- 官方 BERT 与 T5 的完整 FX 边、全图搜索与对比尚未通过；reaction 模型可能还会触发
  自定义 `transformers` 版本 / 远程代码依赖问题。它们仍是 RC 阶段的待办。
- FLOPs 仍是模块级估算，不是 Profiler / 硬件实测。

## 复跑命令

```bash
uv sync
uv pip install transformers torchvision   # optional real-model acceptance
.venv/bin/python -m pytest
cd frontend && pnpm test && pnpm build
```

九套端到端仍按 [deployment.md](deployment.md) 的顺序执行；真实模型测试在依赖缺失时会
`skip`，不会伪装成通过。
