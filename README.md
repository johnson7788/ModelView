<div align="center">

<img src="frontend/public/favicon.svg" width="64" alt="ModelView">

# ModelView Studio

**Explore a model locally, from its architecture to a single tensor.**

[English](README.md)　·　[简体中文](README.zh-CN.md)　·　[GitHub Issues](https://github.com/johnson7788/ModelView/issues)

`ONNX`　`PyTorch`　`Hugging Face`　`魔塔社区 (ModelScope)`　`React Flow`　`Three.js`　`FastAPI`

![Transformer Demo](docs/scene-architecture.png)

</div>

Open a Transformer, follow the query and key projections into Softmax, then replay a PyTorch forward pass. Inspect connections in 2D, open modules in 3D, compare versions, and export SVG, PNG or structured JSON. You can also import a Hugging Face or 魔塔社区 (ModelScope) repository and inspect its config-derived architecture without downloading weights. The current UI is in Chinese.

## Dark and light themes

Use the sun/moon button in the top bar to switch between the dark Neon theme and the light Daybreak theme. Your preference is saved in the browser and restored on the next visit. The 2D canvas, 3D scene, node labels, flow strip and compare page all use the selected theme.

![ModelView Studio — light Daybreak theme](docs/model-workspace-light.png)

## Quick start

Python 3.11+ · [uv](https://docs.astral.sh/uv/) · Node.js 22.12+ · pnpm 12 · Bash on macOS or Linux

```bash
git clone https://github.com/johnson7788/ModelView.git
cd ModelView
uv sync --locked
(cd frontend && pnpm install --frozen-lockfile)
./start.sh
```

Open the library URL printed by the script (usually http://127.0.0.1:5173/library). Browse the [local API](http://127.0.0.1:8000/docs) or press **Ctrl+C** to stop both servers.

> [!IMPORTANT]
> Only load trusted models. PyTorch imports run Python in a subprocess, which is not a security sandbox. Keep the service local. Uploads and traces default to `backend/data`.

## Hugging Face and 魔塔社区 (ModelScope) import

ModelView supports both **Hugging Face** (`huggingface.co`, with automatic `hf-mirror.com`
fallback) and **魔塔社区 (ModelScope)** (`modelscope.cn`). Open the library's
**ModelScope 或 Hugging Face 导入** tab and paste either a model URL or an `owner/model` id.
ModelView reads only `config.json` and, when available, the safetensors index to build a labeled
**config-derived** architecture: layer count, hidden size, attention heads, MoE experts,
parameter estimate and checkpoint size. It marks the graph as **CONFIG · no weights** and
disables real Trace — no settings, model code, or weights are downloaded or executed.

Try 魔塔社区: `https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214`, or
Hugging Face: `https://huggingface.co/deepseek-ai/DeepSeek-V3`. See
[how it works](docs/hub-architecture-import.md).

![DeepSeek-V4.1-Flash-1214 config-derived architecture](docs/hub-architecture-import.png)

## Seven examples, no downloads after setup

| Example               | Try this                                                                                |
| --------------------- | --------------------------------------------------------------------------------------- |
| Transformer Demo      | Choose **载入并查看**. Double-click the stacked block and inspect Attention.            |
| TinyTextModel v1 & v2 | Load both versions and open **模型对比** to compare shapes, parameters and connections. |
| TinyAttention         | Run a trace in **动态演示** and inspect individual heads in **计算分析**.               |
| TinyMoE               | Follow the router and four experts in **分支网络**.                                     |
| TinyMultimodal        | Find where image and text inputs meet.                                                  |
| TinyJEPA World Model  | Trace context → action-conditioned predictor → target; compare two latent outputs.      |

The JEPA example is a synthetic teaching model, not a pretrained world-model backbone. Its
context encoder and action-conditioned predictor are trainable, while the EMA target encoder is
frozen. It returns two latent outputs rather than reconstructing pixels: [example notes](examples/jepa_demo/README.md).

<p align="center"><img src="docs/jepa-world-model.png" alt="TinyJEPA World Model: context encoder, action-conditioned predictor and EMA target encoder" width="100%"></p>

<table>
<tr><td width="50%"><img src="docs/scene-explode.png" alt="Q K V"><br><b>Attention projections</b></td><td width="50%"><img src="docs/scene-tensor.png" alt="Tensor"><br><b>Tensor and sampled activations</b></td></tr>
<tr><td><img src="docs/scene-branch.png" alt="MoE"><br><b>Expert routing</b></td><td><img src="docs/scene-execution.png" alt="Trace"><br><b>Forward pass replay</b></td></tr>
</table>

The 3D grid and routing arrows illustrate structure. Trace statistics come from recorded calls; FLOPs are estimates. ONNX inspection is static. If PyTorch FX tracing fails, the module tree may have no edges.

## Development

```bash
.venv/bin/python -m pytest
cd frontend
pnpm lint
pnpm typecheck
pnpm test
pnpm build
```

[PyTorch example](examples/pytorch_demo/model.py) · [Configuration](examples/pytorch_demo/config.json) · [API routes](backend/api/routes.py) · [Dependency notes (Chinese)](docs/dependencies.md)
