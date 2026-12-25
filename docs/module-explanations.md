# 常用模块解释词典

在模型工作区点击任意节点后，「模块详情 → 概览」会显示 **节点解释**：这个词条是什么、
在本模型里起什么作用、看图时应该注意什么，以及相关算子。解释按节点的 `op_type` 匹配，
是随项目内置、可离线维护的确定性文本，不是 LLM 自动生成。

当前词典：[frontend/src/config/moduleExplanations.json](../frontend/src/config/moduleExplanations.json)，
共 52 条词条，覆盖七个内置示例和配置推导图中出现的算子与模块类型，并包含 BatchNorm、Sigmoid、
Tanh、Reshape、Cast、Concat 等常用类型。

![点击 Softmax 节点后的节点解释](module-explanation.png)

## 词条格式

```json
{
  "opTypes": ["Softmax", "softmax"],
  "label": "Softmax · 归一化指数",
  "summary": "把一组实数（logits）取指数后除以总和，得到非负、总和为 1 的概率分布。",
  "role": "在注意力里把 QKᵀ 的打分按 key 维归一化为注意力权重；分类模型也常用它把 logits 变成类别概率。",
  "cues": [
    "看 dim / axis 属性：通常作用在最后一维或序列维",
    "归一化后每一行权重之和应为 1"
  ],
  "related": ["MatMul", "Attention"]
}
```

- `opTypes`（必填）：要匹配的节点 `op_type` 列表，可列多个别名。
- `label`（必填）：解释块里加粗显示的标题。
- `summary`（必填）：它是什么，用一两句话说明计算或结构。
- `role`（必填）：有什么作用，结合模型中的典型用途说明。
- `cues`（可选）：看图提示，显示为列表。
- `related`（可选）：相关算子，显示在底部。

## 匹配规则

匹配在 [frontend/src/lib/moduleExplanations.ts](../frontend/src/lib/moduleExplanations.ts) 中实现：

1. 忽略大小写、命名空间前缀和标点 / 下划线：`Softmax`、`softmax`、`onnx::Softmax` 等价，
   `LayerNorm`、`layer_norm` 等价。
2. 未命中精确名称时，允许长度至少 5 的已知后缀兜底：例如 `LlamaAttention` 会落到通用的
   `Attention` 词条；没有合适词条时显示「暂未收录」，不会编造说明。
3. 匹配只看当前节点的 `op_type`，不是根据模型名字猜测语义。若模型自定义算子沿用了标准名称，
   解释可能是一般性的；请结合该节点的输入 / 输出形状、属性和源码页签一起读。

## 添加或修改词条

直接编辑 [moduleExplanations.json](../frontend/src/config/moduleExplanations.json)，追加一条
符合上面结构的对象即可；开发服务会热更新，生产环境需重新执行 `cd frontend && pnpm build`。
改完运行：

```bash
cd frontend
pnpm test                 # 词条字段、别名冲突与示例全覆盖检查
pnpm typecheck
```

`moduleExplanations.test.ts` 会检查：词条必填字段非空、归一化别名不冲突，以及七个内置示例
的全部 op_type 都能找到解释。新增词典条目不需要更新这个测试；只有在示例中新增了新的
op_type 时，才需要在测试的 `EXAMPLE_OP_TYPES` 列表中补上它。
