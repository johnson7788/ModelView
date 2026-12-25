# 3D 探索视图：阶段体积与五种空间表达

3D 视图从一个“节点图换到三维坐标”的细粒度视图，改成以**阶段体积块**为主视觉的探索画面。
所有模式仍消费同一个 ModelIR：分层架构负责整体，模块拆解负责内部，Tensor 模式负责数据体积，
分支网络负责多路结构，动态计算负责真实执行。

![分层架构：Input → Embedding → Transformer block ×2 → Head → Output](model-workspace-3d-threejs.png)

## 分层架构（默认）

`layoutArchitectureScene(ir, {hiddenRootIds})` 把顶层节点折叠成**语义阶段**：

- 顶层相邻、同 op_type、同名去数字后缀的模块合成一块（例如两个 `Transformer block` 成为
  `Transformer block ×2`）。阶段体积显示 `N 层 · M 内部节点`；Transformer Demo 是 5 个阶段、
  38 个内部节点、3 层结构深度。
- 阶段块的体积不是固定的：Block 的边长随 `log2(内部节点数+1)` 增大、随重复层数加宽；所有
  阶段再统一乘 `1 + min(0.35, log10(参数+1)×0.04)` 的参数量因子。右侧模型统计卡依然是原始
  参数数字，体积只是对数示意。
- 多个 Block 的合并阶段沿 X 方向画出内部切片线，外观像一叠层块，而不是一串小方块。
- 阶段连线来自 `buildVisibleEdges(ir, {})`，把顶层边重映射到合并后的阶段；同一块内部的边
  不再画出来。`显示维度` 只显示阶段主节点的真实输出 shape，`显示参数` 显示阶段参数合计。
- 点击阶段会选中它的主顶层节点（Transformer 的 `Transformer block ×2` 映射到第一块）；
  **双击模块阶段进入模块拆解**。HUD 与 `data-layout-nodes` 里的值是阶段块数，不是 IR 节点数。
- 该模式不看 `expandedModules`：展开/折叠状态仍完整保留给 2D 与其它详细模式，分层架构始终是
  干净的整体图。点「整体布局」会折叠、清空选择并回到此模式。
- 对比页在带有 `diff` overlay 时仍保留**节点级** 3D 布局（`useStageBlocks=false`），确保
  `data-node-id` 差异标签和 2D 的 diff 集合严格一致；这是刻意保留的例外。

## 模块拆解

- 目标由 `explodableModuleFor(ir, selectedNodeId)` 决定：选中模块，否则最近的带子节点祖先，
  否则第一个可拆模块。
- 只显示该模块的**直接子节点**与它们之间的直接边。子节点按拓扑 rank 排列成列（columnGap
  `max(2.8, min(4.6, layerSpacing×0.72))`），同层兄弟沿 Y 分开；外圈是包住所有子节点的
  3D 边框。Q/K/V 的列、Softmax、out_proj 等沿执行方向走。
- 点击拆解内的子模块会继续把拆解目标切到该子模块（例如 `encoder` → `encoder.attention`），
  HUD 的 `data-explode-child-count` 同步更新。无子模块的模型会显示提示而不是空场景。

## Tensor 立体

- `layoutTensorFocusScene(ir, selectedNodeId)` 只保留一个选中节点：它的输出张量（无输出时
  取输入）成为画面中央的 3D 体积块。后三维对应：宽 = 序列维、高 = 特征维、深 = 批维；
  数值维直接取对数缩放，命名维有示意值。
- 三个 CSS2D 轴标签标出当前 shape 的各维；Tensor 卡片显示 dtype、shape，以及最近一份
  Trace 对应该节点的真实 `mean / std / min / max` 和 `stats.sample` 色块（真实样本值）。
- 没有 Trace 或 ONNX 只显示静态 shape / dtype，并明确说明不能读真实激活统计；不会伪造
  权重、均值或注意力数值。
- 样本色块（`stats.sample`）与统计数字来自保存的 Trace，不是模型权重的二次加工。

## 分支网络

- 沿用 `layoutBranchScene3D`：最多 500 个 IR 节点时使用完整展开的 leaves；否则使用当前展开。
- X = 拓扑执行级，Z = 分支带。分叉节点的每个后继获得不同 Z lane，单路径继承，汇合取平均；
  `branchPointCount` / `branchLaneCount` 写入 HUD 与 data 属性，分叉点标签用金色标出。
- 该模式只改布局，不改共享的 `expandedModules`。不显示不支持的路由权重；箭头只表示结构。

## 动态计算

- 进入该模式会列 `GET /api/models/{id}/traces` 并加载最新 Trace。`scene` 仍是阶段体积块，
  但按当前 Trace 事件的顶层祖先（例如 `EncoderBlock` → `encoder`）高亮整块阶段；底部
  Trace 条显示当前 `module_class`、sequence、call_index、duration、输入/输出 shape。
- 支持上一步、下一步、播放/暂停、滑杆。每个 step 会选中事件 `node_id` 并驱动右侧详情。
- 没有 Trace 会提示先到「动态演示」页运行一次；ONNX 模型没有 Forward Trace。底部
  「执行流程动画」仍是明确标注的「结构演示」，与真实 Trace 分开。

## 视图控制栏

- 五模式：分层架构 / 模块拆解 / Tensor 立体 / 分支网络 / 动态计算
- 通用操作：整体布局、展开全部、折叠全部、隐藏连接、显示维度、显示参数、重置视角
- 原 3D 浮动工具仍在右上角：图层显示、外观设置、全屏；外观面板中可调层间距、透明度、
  连接线与选中节点颜色
- `data-scene-mode`、`data-layout-nodes`、`data-depth-count`、`data-explode-child-count`、
  `data-visible-tensor-count`、`data-branch-points`、`data-trace-index/total` 暴露给验收脚本

## 深色与浅色主题

- 顶部栏的太阳 / 月亮按钮在深色「霓虹」与浅色「日间」间切换，偏好存入
  `localStorage` 的 `modelview.theme`，并在 `index.html` 首屏前恢复，刷新不闪烁、不丢选择。
- `src/theme-light.css` 在 `html[data-theme='light']` 下覆盖 `--nv-*` 令牌及页面硬编码表面；
  模型库、2D 画布、3D 舞台、详情解释、流程条、统计卡、外观/图层浮层和模型对比页同步适配。
- `GraphCanvas` 的点阵与 minimap 颜色、`ThreeStructureScene` 的灯光、网格线、节点/连线/光晕
  颜色读取 `themeStore`。切换主题会重建主题色板但保留选中节点、展开模块与当前模式。
- 深色仍是默认主题；`data-theme` 同时驱动 CSS `color-scheme`，原生 select/checkbox 等控件
  跟随当前主题。

## 数据口径纠偏

- 「模型信息 → Block 层数」是顶层 `category=block` 的模块数（无 Block 时退到顶层模块数），
  与 HUD 的「阶段 / 内部节点 / 结构深度」不是同一口径。Transformer Demo 的 Block 层数为 2，
  阶段为 5，结构深度为 3。
- 节点详情里的输入输出是**节点自身边界**。Transformer Demo 的 Attention 输出
  `[batch, 8, 48]`，模型最终输出 `[batch, 8, 32]`；概览里的 `data-shape-context` 明确标出
  两者，避免把中间张量当成模型输出。

## 验证

- 单测：`modelScene3D.test.ts` 覆盖阶段合并/标签/内部节点数/stage 边、参数量体积、
  explode 列布局、Tensor focus、branch lane 等。
- E2E：`three.cjs` 验证阶段体积（5 块）、图层显示、外观、双击阶段→模块拆解→返回、
  2D↔3D 选择保持、OrbitControls；`scene3d-explorer.cjs` 用 TinyTextModel 与真实 15 步
  Trace 验证五模式、显示开关、拆解递进、Tensor 统计/轴标签/热图块、分支标记、Trace 步进。
