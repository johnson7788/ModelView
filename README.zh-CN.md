<div align="center">

<img src="frontend/public/favicon.svg" width="64" alt="ModelView">

# ModelView Studio

**在本地探索模型，从整体架构深入到单个张量。**

[English](README.md)　·　[简体中文](README.zh-CN.md)　·　[GitHub Issues](https://github.com/johnson7788/ModelView/issues)

`ONNX`　`PyTorch`　`Hugging Face`　`魔塔社区 (ModelScope)`　`React Flow`　`Three.js`　`FastAPI`

![Transformer Demo](docs/scene-architecture.png)

</div>

打开 Transformer，沿着查询和键的投影找到 Softmax，再逐步回放 PyTorch 的前向计算。用 2D 结构图核对连接，用 3D 视图拆解模块，比较版本差异，并将结果导出为 SVG、PNG 或结构化 JSON。也可以直接导入 Hugging Face 或魔塔社区（ModelScope）的模型仓库，不下载权重查看配置推导架构。

## 深色与浅色主题

点击右上角的太阳 / 月亮按钮，可在深色「霓虹」与浅色「日间」主题之间切换。主题偏好保存在浏览器中，刷新或下次打开时自动恢复；模型库、2D/3D 画布、节点标签、流程条和模型对比页都会同步适配。

![ModelView Studio 浅色日间主题](docs/model-workspace-light.png)

## 快速开始

准备 Python 3.11+、[uv](https://docs.astral.sh/uv/)、Node.js 22.12+ 和 pnpm 12。在 macOS 或 Linux 的 Bash 中执行：

```bash
git clone https://github.com/johnson7788/ModelView.git
cd ModelView
uv sync --locked
(cd frontend && pnpm install --frozen-lockfile)
./start.sh
```

打开脚本打印的模型库地址，通常为 http://127.0.0.1:5173/library 。启动后可查看 [本地 API 文档](http://127.0.0.1:8000/docs)。按 **Ctrl+C** 同时停止前后端。

> [!IMPORTANT]
> 仅导入可信模型。PyTorch 模型会在子进程中执行 Python 代码，子进程不提供安全沙箱。请在本机运行，避免将服务开放到公网。上传文件与执行记录默认保存在 `backend/data`。

## Hugging Face 与魔塔社区（ModelScope）导入

ModelView 同时支持 **Hugging Face**（`huggingface.co`，直连失败时自动尝试 `hf-mirror.com`）
和 **魔塔社区（ModelScope）**（`modelscope.cn`）。在模型库的
**ModelScope 或 Hugging Face 导入** 标签页中粘贴模型链接或 `owner/model` repo id 即可。
ModelView 只读取 `config.json` 与可选的 safetensors 索引，生成明确标记为「配置推导 · 未加载权重」
的逻辑模块图，展示层数、隐藏维度、注意力头、MoE 专家数、参数估算与权重文件大小。没有下载或
执行建模代码，也不会启用真实 forward Trace。

可以试用魔塔社区链接 `https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214`，
或 Hugging Face 链接 `https://huggingface.co/deepseek-ai/DeepSeek-V3`。
完整说明见 [Hub 配置推导文档](docs/hub-architecture-import.md)。

![DeepSeek-V4.1-Flash-1214 配置推导架构](docs/hub-architecture-import.png)

## 七个内置示例，无需另行下载

| 示例                   | 推荐操作                                                            |
| ---------------------- | ------------------------------------------------------------------- |
| Transformer Demo       | 点击「载入并查看」，双击堆叠的 Block，进入 Attention 查看节点解释。 |
| TinyTextModel v1 和 v2 | 载入两个版本，打开「模型对比」，核对形状、参数和连接变化。          |
| TinyAttention          | 在「动态演示」运行前向 Trace，再到「计算分析」逐头查看注意力热图。  |
| TinyMoE                | 切到「分支网络」，查看路由器、四个专家与汇合点。                    |
| TinyMultimodal         | 沿图像和文本两条输入路径定位跨模态注意力。                          |
| TinyJEPA World Model   | 查看上下文编码器、EMA 目标编码器与动作条件预测器，运行前向 Trace。  |

JEPA 示例是合成观测上的教学模型，不是预训练世界模型权重。上下文编码器与动作条件预测器可训练，
EMA 目标编码器冻结；模型输出两张潜表示而不是重建像素。详见 [示例说明](examples/jepa_demo/README.md)。

<p align="center"><img src="docs/jepa-world-model.png" alt="TinyJEPA World Model：上下文编码器、动作条件预测器与 EMA 目标编码器" width="100%"></p>

<table>
<tr><td width="50%"><img src="docs/scene-explode.png" alt="Q K V"><br><b>注意力内部结构</b></td><td width="50%"><img src="docs/scene-tensor.png" alt="Tensor"><br><b>张量维度与激活样本</b></td></tr>
<tr><td><img src="docs/scene-branch.png" alt="MoE"><br><b>混合专家路由</b></td><td><img src="docs/scene-execution.png" alt="Trace"><br><b>前向执行回放</b></td></tr>
</table>

体素网格与路由箭头用于说明结构，不代表实测显存或路由概率。激活统计来自保存的前向记录，FLOPs 为估算值。ONNX 仅支持静态分析；PyTorch FX 遇到动态控制流时可能回退到无连接的模块树。

## 开发与验证

```bash
.venv/bin/python -m pytest
cd frontend
pnpm lint
pnpm typecheck
pnpm test
pnpm build
```

[模型定义](examples/pytorch_demo/model.py) · [配置样例](examples/pytorch_demo/config.json) · [算子解释词典](docs/module-explanations.md) · [第三方依赖](docs/dependencies.md)
