# Transformer demo model

`transformer_demo.onnx` 是 ModelView Studio V0.1 的最小验收样例：两层小型
pre-norm Transformer，包含 2 个 Attention 模块和 2 个 FFN 模块，Attention 与 FFN
内部算子未融合，便于验证模块展开、节点查询和搜索定位。

它是随机初始化的结构样例，不是训练好的语言模型。

重新生成：

```bash
.venv/bin/python examples/transformer/generate_demo.py
```

可以在模型库页直接上传该文件；也可用 API：

```bash
curl -F file=@examples/transformer/transformer_demo.onnx -F name="Transformer Demo" \
  http://127.0.0.1:8000/api/models
```
