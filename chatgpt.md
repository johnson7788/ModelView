想做的是一个**通用 AI 模型结构可视化软件**

你真正想要的是：把一个 AI 模型变成可以交互、可以查询、可以拆解、可以播放动画的三维或二维结构场景。

例如，上传一个 ReactionT5、Uni-Mol、Transformer 或 GNN 模型，就能像你截图中的肺部模型一样，对模型进行探索。

这个方向我觉得很有价值，而且可以做得比传统 Netron 更进一步。

# **一、你要做的软件应该是什么样？**

我建议产品定位为：

**ModelView Studio — AI 模型结构可视化与交互分析平台**

核心不是画一张静态架构图，而是建立一个可以操作的模型数字结构。

[Transformer Explainer](https://images.openai.com/static-rsc-4/0YhDrIimsFnmW9Jm_WbVKvraeIS_x0vdlp01UdJax96uOk3ySUmNRL4PIOFys5_iJiejehNgVSEPAr7GhVRB0kyGywbdKHV8mAipgp24ySucvjxQvRT8iQoYz5pEbUWCX-VHjhW1XsN58m8v7vpdzPcn81sjvivSAijTKUp-xfM?purpose=inline)

[LLM Visualization: A 3D Interactive Walkthrough of GPT-Style Transformers | WebGL / WebGPU Community — Showcase, Tutorials, Examples & More](https://images.openai.com/static-rsc-4/5qfhsbBqsUjnygvOnaDAulROG59Wr3WFSXb5xMSna7MdrA6FtzLa8f-rNBtP3R2QwXRUaacIKcETXIX7MjayxHfz5P2gZkq8_2a9mPUiuC6ctB4k7B_hblPXiPW-t71Ev0Yvz7W7NPx2CeOhJBIgFgd1SQc3iZMmnmvGzl-42Ng?purpose=inline)

[Model Explorer: Graph visualization for large model development](https://images.openai.com/static-rsc-4/98xkh5emZTbCxJndlubXHYUEZJuu-PIwdkD8pxv9Ms0wv9u85bMieghn0ycYjBkOgSnmTxHHGxGGq-XDACVkYbgyEp1wsVlpcTqEav4L5bqkBZnJ_8EEj_QdyWJPruC9kvNVQyUPoPJkdBT_ViA1mBJ4F5ksqLlyr4MsZyNoewU?purpose=inline)

[Deep Neural Network viewer | dnnviewer](https://images.openai.com/static-rsc-4/wQZ-NI17Mch2ypwU3kh_fC6eXVEjoLdkIca922ah-NrKFJzhdYiNEz5OwhrGj3BvxcOoFXHoeDHbsiRaoN2bMyZJ5mGh6ezIZ69tZlzHWTGCE_NzChfHiV05UQkv_MydQ1e8fGBZKERKRymxiIPbH-B9pQD8FpnyQwaXTHfDvxY?purpose=inline)

13

我建议有六大核心能力：

| 功能    | 具体表现                       |
| ----- | -------------------------- |
| 结构可视化 | 模型整体架构、层、模块、连接关系           |
| 多维度展示 | 2D、3D、分层、树状、计算图            |
| 交互式查询 | 点击模块查看参数、输入输出、代码           |
| 结构拆解  | 逐层展开 Encoder、Attention、FFN |
| 动态动画  | 数据流、Tensor 流动、前向传播         |
| 模型分析  | 参数量、计算量、维度、激活值、注意力         |

# **二、我建议设计的六种模型展示模式**

这才是产品的核心竞争力。

## **1. 全局架构模式**

[Transformers Explained: Why Attention Is Truly All You Need | by LM Po | Feb, 2026 | Medium](https://images.openai.com/static-rsc-4/BahVFOtN6ljbrhAUZB4xE5SHaPwfEjNb69pti_9lunLzor5t_-bIh6LnWOX9W68hwMgnAmIG5KxLEzZMRLlE2xZGQTFReCOpOSLJrhyF37j79YBvpiIS-r_A7TTnRIcwBhDZWPnZVEQHPlKixwmXy1FodBUasP4d6J-0WCSKjI8?purpose=inline)

[medium.com](https://medium.com/%40lmpo/transformers-explained-why-attention-is-truly-all-you-need-2e3669242965?utm_source=chatgpt.com)

展示模型整体结构。

例如 Transformer：

- Embedding
- Encoder
- Multi-Head Attention
- Feed Forward
- Decoder
- Prediction Head

可以点击任意模块展开。

## **2. 3D 空间结构模式**

[From Tarot Cards to Algorithms — Three Thousand Years of Trying to Predict the Future — Priime](https://images.openai.com/static-rsc-4/8HhFY-jkpehGg06wc3D44UTG3z5DYCjhzo28tC5-EFyyfXqCS6L2ryxAOwBULolEXY2SJDZCrItxiQ1PxD1oGf0DfJRpT3yvrnv7TrV0ndoWxvU8Ha9ATOXp8nvYZPQuiUyzIYOGRYv9DTWli0wXqKoFCsuOZjMo9u8DR_Cnd2g?purpose=inline)

[priime.com](https://priime.com/blog/from-tarot-cards-to-algorithms-three-thousand-years-of-trying-to-predict-the-future/?utm_source=chatgpt.com)

把模型的层级、模块、连接关系放进三维空间。

交互方式：

- 鼠标拖动旋转。
- 滚轮缩放。
- 点击模块定位。
- 双击模块进入内部。
- 调整层级间距。
- 隐藏指定模块。
- 改变模块透明度。

## **3. 模块拆解模式**

[The Transformer Architecture: A Deep Dive – Imad Dabbura](https://images.openai.com/static-rsc-4/qExSJ7sYdOHFrWi0pOwbuyTsNywxqvvEL1aqKhrJ-gPAMjU6COJ70rFhCY9VA-AkyvEGT4e6d1J6kh1muOwYPkdFkfzwKw0fUDEgHX4e2sigxV9YIDE00aXAY-bnZJQEbUVym46sYrGFg6da6bpD1G7I0a-RTikyi2g7V6OF8E4?purpose=inline)

[imaddabbura.github.io](https://imaddabbura.github.io/posts/nlp/Transformer-Architecture-Explained.html?utm_source=chatgpt.com)

例如点击 Transformer 中的 Attention：

展开为：

```
Multi-Head Attention
    ├── Query
    ├── Key
    ├── Value
    ├── Q × K
    ├── Softmax
    ├── Attention × V
    └── Output Projection
```

还能进一步展开矩阵维度和计算公式。

## **4. 动态数据流模式**

[Online Course: Fine-Tuning Transformers with Hugging Face from Pragmatic AI Labs | Class Central](https://images.openai.com/static-rsc-4/o8nlF03YE87Jxnl3EHc9dlkn-s79XnNYxwpylqkv-YePbn4a6eQpl6WMffUR1R63Fvi9W7MJHDpFcsGjZqJ2DuRj-NpBkvjvP8bZPLjidhKe-rStFb2NcTNbZhT7NPJfyKX1O3LgiIonvGfMtdkrlTpuXxHN06gX4QhMdZ0A6K0?purpose=inline)

[classcentral.com](https://www.classcentral.com/course/coursera-fine-tuning-transformers-with-hugging-face-528336?utm_source=chatgpt.com)

这是我认为非常值得重点开发的功能。

例如用户输入一个 SMILES：

```
CCO
```

系统展示：

1. SMILES Tokenization。
2. Token Embedding。
3. 进入 Transformer Encoder。
4. Attention 计算。
5. FFN 计算。
6. 输出 Hidden States。
7. 进入 Prediction Head。
8. 输出最终预测。

通过动画展示数据如何在模型中流动。

## **5. Tensor 维度分析模式**

[Chainer Hands-on: Introduction To Train Deep Learning Model in Python — Chainer Colab Notebook 0.0 documentation](https://images.openai.com/static-rsc-4/IwUDhg4-zM2Qkngbbmqb1bfggZeIXdoDjTSzUccTQJX9hLrnGyIecqqveCx0q2Ar-fxeiyDgh4T-ozX9kdCwPWJJctb2iKU_RyafJD-QMwLcRXTfC6RByW2jbIoy_VUjJzKfOTIBVesO0kQYwHzJFYbVjt0DIuLUef2WiAw9t_4?purpose=inline)

[chainer-colab-notebook.readthedocs.io](https://chainer-colab-notebook.readthedocs.io/en/latest/notebook/hands_on/chainer/chainer.html?utm_source=chatgpt.com)

点击每个节点，可以看到：

| 节点        | Tensor Shape   |
| --------- | -------------- |
| Input     | [B, L]         |
| Embedding | [B, L, 768]    |
| Q         | [B, 12, L, 64] |
| K         | [B, 12, L, 64] |
| V         | [B, 12, L, 64] |
| Attention | [B, 12, L, L]  |
| Output    | [B, L, 768]    |

这些维度应该从真实模型执行中获取，而不是仅靠模型名称推断。

## **6. 模型对比模式**

[Derf：无需归一化的Transformer新激活层，性能超越LayerNorm - Houdao AI](https://images.openai.com/static-rsc-4/2mtGcRRaD60HWxglZkgu7NSdApdy-pRfO0m7eMzdJo8Dh2g17tMX60j-eVp9bQGPYphyc317vYXxqg7E02S5uzoAnObC8jcR7AwLa3XvbqnvH8lksuEyOpNd-Fmow0PP9MQcLcMhmhG-L_-o5X8CTXJ7VzxpDppuHSmT5y2QYRI?purpose=inline)

[houdao.com](https://www.houdao.com/d/727-Derf-wu-xu-gui-yi-hua-de-Transformer-xin-ji-huo-ceng-xing-neng-chao-yue-LayerNorm?utm_source=chatgpt.com)

例如：

- ReactionT5 vs ReactionT5 + 3D。
- Uni-Mol vs Uni-Mol 改进版本。
- Transformer vs JEPA。

可以对比：

- 网络层数。
- 参数量。
- 模块组成。
- 输入输出维度。
- 计算量。
- 新增模块和连接关系。

# **三、技术上应该使用什么？**

这里我会调整之前的建议，重点放在模型结构，而不是科学数据可视化。

| 技术                                                                                        | 主要用途        | 推荐程度 |
| ----------------------------------------------------------------------------------------- | ----------- | ---- |
| [Netron](https://netron.app/?utm_source=chatgpt.com)                                      | 已有模型结构解析    | 必选参考 |
| [Torchview](https://github.com/mert-kurttutan/torchview?utm_source=chatgpt.com)           | PyTorch 计算图 | 推荐   |
| [Model Explorer](https://github.com/google-ai-edge/model-explorer?utm_source=chatgpt.com) | 大型计算图浏览     | 推荐   |
| [Three.js](https://threejs.org/?utm_source=chatgpt.com)                                   | 3D 交互和动画    | 核心   |
| [React Flow](https://reactflow.dev/?utm_source=chatgpt.com)                               | 2D 节点编辑和交互  | 核心   |
| [ONNX](https://onnx.ai/?utm_source=chatgpt.com)                                           | 统一模型交换格式    | 推荐   |
| [PyTorch](https://pytorch.org/?utm_source=chatgpt.com)                                    | 模型解析和执行     | 核心   |

我建议采用：

- React + TypeScript：前端。
- React Flow：二维模型结构。
- Three.js：三维模型结构。
- PyTorch FX / Hooks：模型结构提取。
- ONNX：跨框架模型解析。
- FastAPI：后端服务。
- Zustand：模型状态和交互管理。

注意：ONNX 和 PyTorch FX 的能力并不完全相同，尤其是自定义算子、动态控制流、训练状态等，需要分别处理。

# **四、整个软件的产品架构**

我会设计成一个工作台，而不是只有一张模型图。

**ModelView Studio**

模型工作台

模型库 · 模型解析 · 结构探索 · 动态仿真 · 模型对比

**模型库**

导入、版本、模型管理

**结构解析**

层、模块、连接关系

**3D 结构**

空间布局、结构拆解

**动态仿真**

前向传播、Tensor 流动

**模型分析**

参数量、计算量、激活值

**模型对比**

版本差异、结构差异

# **五、最重要的一个技术问题：如何让动画真实？**

我特别提醒你：这里有三个不同层次，不要混为一谈。

| 层次     | 展示内容               | 数据来源              |
| ------ | ------------------ | ----------------- |
| 结构动画   | 模块展开、连接线流动         | 模型结构图             |
| 计算动画   | Tensor 在各层之间传递     | 真实前向执行记录          |
| 内部状态动画 | Attention、激活值、特征变化 | 模型内部 Hook / Trace |

例如 Transformer：

- 结构动画：展示 12 层 Encoder 依次点亮。
- 计算动画：展示输入 Tensor 从第 1 层传到第 12 层。
- 内部状态动画：展示每一层 Attention 权重的变化。

只有第三种才真正涉及模型内部计算结果，而不是装饰性的动画。

# **六、我建议你的 V0.1 怎么做？**

不要一开始就支持所有模型。先拿一个标准 Transformer 做样板。

建议 V0.1

1. 上传 PyTorch 模型或 ONNX 文件。
2. 自动提取模型结构。
3. 生成 2D 架构图。
4. 一键切换 3D 架构图。
5. 点击模块显示内部结构。
6. 展示参数量和 Tensor Shape。
7. 播放前向传播动画。
8. 点击节点查看对应代码。

后续再支持 GNN、Diffusion、JEPA、Uni-Mol 等不同模型类型。

**还有一个关键设计：不要只支持从文件导入模型，也要支持直接加载 Python 模型代码。** 因为很多科研模型有自定义模块，单靠 ONNX 可能无法完整还原原始模型的语义结构。

我认为这个产品最值得做的差异化是：

**从「模型结构查看器」升级为「模型可交互数字孪生」——既能看模型长什么样，也能观察它如何计算、数据如何流动、内部状态如何变化。**


# **ModelView Studio：AI 模型结构可视化软件开发计划**



项目规划 V0.1

开源技术优先



我建议把这个项目按照一个真正的软件产品来开发，而不是做成一个简单的模型绘图工具。

**项目目标：输入一个真实的 AI 模型，自动解析其结构，生成可交互的 2D/3D 模型架构图，并支持模块拆解、Tensor 维度查询、前向传播动画、内部计算分析和模型对比。**

核心原则：

1. 尽可能复用成熟的开源项目，不重复造轮子。
2. 优先支持真实模型，不以手工绘制的示意图冒充真实结构。
3. 先完成 2D 结构解析，再实现 3D 展示。
4. 先实现结构动画，再实现真实计算动画。
5. 所有可视化模式共用一套模型数据结构，避免重复开发。

## **一、产品功能范围**

我建议划分成 7 个核心模块。

| 模块       | 主要功能                   | 优先级 |
| -------- | ---------------------- | --- |
| 模型导入与管理  | PyTorch、ONNX、模型文件、版本管理 | P0  |
| 模型结构解析   | 自动识别层、模块、连接关系          | P0  |
| 2D 结构可视化 | 节点图、模块展开、缩放、查询         | P0  |
| 3D 结构可视化 | 空间布局、旋转、拆解、图层          | P1  |
| 动态计算可视化  | 前向传播、Tensor 流动、动画      | P1  |
| 模型内部分析   | Attention、激活值、参数和计算量   | P2  |
| 模型对比与报告  | 架构差异、指标比较、导出           | P2  |

## **二、技术选型：尽量复用开源项目**

我建议使用以下组合，不需要自己从零开发渲染器和模型解析器。

## **三、推荐的技术架构**

先确定一个原则：**建立统一的模型中间表示（Model IR），所有解析器和可视化模式都围绕它工作。**

不要让 PyTorch 解析器直接生成 React Flow 节点，也不要让 ONNX 解析器直接生成 Three.js 对象。

架构应该是：

**模型输入层**

PyTorch · ONNX · Python Model · torch.export

**PyTorch Parser**

FX / Hooks / Export

**ONNX Parser**

Graph / Nodes / Tensors

**Unified Model IR**

统一节点、边、模块层级、Tensor、参数、执行记录

**2D**

React Flow

**3D**

Three.js

**Animation**

GSAP

**交互分析层**

结构查询 · Tensor 查询 · 计算追踪 · 模型对比 · 报告

### **开源项目借鉴清单**

| 开源项目                                                                                      | 借鉴什么             | 处理方式       |
| ----------------------------------------------------------------------------------------- | ---------------- | ---------- |
| [Netron](https://github.com/lutzroeder/netron?utm_source=chatgpt.com)                     | 多格式模型解析、节点属性面板   | 参考解析器和交互设计 |
| [ONNX](https://github.com/onnx/onnx?utm_source=chatgpt.com)                               | 标准计算图、算子定义       | 作为一种输入格式   |
| [React Flow](https://reactflow.dev/?utm_source=chatgpt.com)                               | 2D 节点、边、缩放、拖动    | 直接使用       |
| [Three.js](https://threejs.org/?utm_source=chatgpt.com)                                   | 3D 场景、材质、相机、动画   | 直接使用       |
| [PyTorch FX](https://pytorch.org/docs/stable/fx.html?utm_source=chatgpt.com)              | Python 模型符号化、计算图 | 直接使用       |
| [Model Explorer](https://github.com/google-ai-edge/model-explorer?utm_source=chatgpt.com) | 大型计算图分层、节点检查     | 借鉴交互设计     |
| [Torchview](https://github.com/mert-kurttutan/torchview?utm_source=chatgpt.com)           | PyTorch 模块与计算图展示 | 参考实现       |
| [GSAP](https://gsap.com/?utm_source=chatgpt.com)                                          | 动画时间轴和过渡         | 直接使用       |

Netron 已支持多种模型格式，可以作为模型解析能力的重要参考；ONNX 提供标准计算图表示；React Flow 则已经提供节点拖动、缩放、选择等基础交互。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



**开源复用建议：**

- 第一阶段使用开源库作为依赖，不要直接 Fork 整个 Netron。
- 研究 Netron 的解析器设计，但保留自己的统一 IR。
- 对每个依赖检查许可证、版本、商业使用要求。
- 自己重点开发 3D 表达、模型语义、计算动画和交互体验。

# **四、详细 TODO 开发计划**

我把开发拆成 8 个阶段，建议按顺序执行。每个阶段都有明确的完成标准。

## **Phase 0：项目初始化与基础环境**

P0 · 必须完成

目标：建立前后端工程，确定基础技术架构。

**开发任务清单**

# **0%**

0 / 70 项已完成

**0. 项目初始化**

0/6

创建 Git 仓库和项目目录

初始化 React + TypeScript + Vite

配置 Python + FastAPI 后端

配置 pnpm、ESLint、Prettier、类型检查

配置前后端开发环境和 API 通信

建立统一日志、异常处理和配置管理

**1. 模型导入与管理**

0/7

支持上传 ONNX 文件

支持上传 PyTorch 模型文件

支持上传 Safetensors 权重文件

创建模型列表和模型详情页

保存模型名称、格式、大小、版本

建立模型文件存储和删除机制

实现上传状态、解析状态和错误提示

**2. 模型解析引擎**

0/9

实现 ONNX Graph Parser

实现 PyTorch FX Parser

实现 PyTorch Module Tree Parser

提取节点名称、类型和连接关系

提取模型输入输出信息

提取参数名称、形状和数量

识别常见层和模块

建立统一 Model IR 数据结构

处理不支持算子和动态控制流

**3. 2D 结构可视化**

0/9

集成 React Flow

根据 Model IR 自动生成节点和边

实现节点分类和颜色标识

实现节点选择和属性面板

实现缩放、平移和 MiniMap

实现模块折叠和展开

实现节点搜索和定位

实现模型层级导航

实现图布局和大型图性能优化

**4. 3D 结构可视化**

0/10

集成 Three.js

建立 3D Scene 和 Camera

设计模型节点的空间布局算法

实现模块和连接线的 3D 表达

实现旋转、缩放和平移

实现节点点击和高亮

实现图层显示和隐藏

实现透明度和颜色调整

实现模块展开和结构拆解

实现 2D / 3D 模式切换

**5. 动态计算可视化**

0/10

实现模型前向执行入口

注册 PyTorch Forward Hooks

采集模块输入输出 Tensor Shape

记录节点执行顺序

建立执行 Trace 数据格式

实现数据流动画

实现播放、暂停、继续和逐步执行

实现执行进度时间轴

点击动画节点查看真实执行数据

支持执行记录回放

**6. 模型内部分析**

0/9

统计模型总参数量和可训练参数量

显示各层参数量

显示 Tensor Shape 和数据类型

采集 Attention 权重

展示 Attention Heatmap

展示中间层激活值

展示特征向量和 Embedding

集成计算量估算

实现模型结构和性能分析报告

**7. 模型对比与产品完善**

0/10

支持同时加载两个模型

实现模型节点匹配

识别新增、删除和修改模块

对比模型参数量和层数

实现 2D 结构差异高亮

实现 3D 结构差异高亮

支持导出 SVG / PNG

支持导出模型结构 JSON

支持保存模型可视化工作区

完善测试、文档和部署

重置任务进度

## **Phase 0～7 的关键验收标准**

为了避免开发过程中出现「页面很多，但核心能力没有打通」的问题，我建议设置以下验收节点：

| 版本   | 验收标准                         |
| ---- | ---------------------------- |
| V0.1 | 上传 ONNX，生成正确的 2D 模型结构图       |
| V0.2 | 支持 PyTorch，点击节点查看真实模块信息      |
| V0.3 | 2D 和 3D 结构切换，支持模块展开          |
| V0.4 | 真实前向传播，显示 Tensor Shape 和执行顺序 |
| V0.5 | 动态计算动画，可以逐节点播放和查询            |
| V0.6 | Attention、激活值、模型参数分析         |
| V0.7 | 双模型结构对比和差异分析                 |
| V1.0 | 完整模型可视化工作台                   |

## **五、重点技术任务：统一 Model IR 怎么设计？**

这是整个项目最重要的基础工作，建议在 V0.1 就确定好。

一个模型节点不能只有名称和坐标，还应该包括模型语义和执行信息。

例如：

```
{
  "model_id": "reactiont5_v1",
  "name": "ReactionT5",
  "framework": "pytorch",
  "nodes": [
    {
      "id": "encoder_0",
      "name": "Encoder Layer 0",
      "type": "module",
      "category": "transformer",
      "parent_id": "encoder",
      "inputs": [
        {
          "shape": [1, 128, 768],
          "dtype": "float32"
        }
      ],
      "outputs": [
        {
          "shape": [1, 128, 768],
          "dtype": "float32"
        }
      ],
      "parameters": {
        "total": 7087872,
        "trainable": 7087872
      },
      "children": [
        "attention_0",
        "ffn_0"
      ]
    }
  ],
  "edges": [
    {
      "source": "embedding",
      "target": "encoder_0"
    }
  ]
}
```

后续还要扩展：

- `execution`：实际执行顺序。
- `tensor_refs`：Tensor 数据引用。
- `attributes`：算子属性。
- `source`：原始代码位置。
- `layout`：2D、3D 布局信息。
- `metadata`：模型版本、框架、精度等。

这里要特别区分三种数据：

1. **结构信息**：模型有哪些模块。
2. **静态信息**：参数量、维度、算子属性。
3. **动态信息**：真实输入输出、激活值、Attention、执行时间。

三者不能混为一谈。

另外，Safetensors 主要保存权重，不包含完整的模型计算结构；普通 PyTorch `.pt` 文件也不一定能直接恢复完整架构。建议把模型代码、模型配置和权重作为不同的数据来源处理。对于用户上传的不可信文件，必须采用安全隔离的解析环境，不能随意执行其中的 Python 反序列化代码。

## **六、V0.1 应该选什么模型作为测试对象？**

我建议准备三个测试模型，分别覆盖不同的复杂程度。

[Decoder vs Encoder in Transformer Models | AI Tutorial | Next Electronics](https://images.openai.com/static-rsc-4/FpIvTbX1WQyHbDQRSRMN7SNzQrJA8Og55BuJ00gMY9fG0neiT3NS9a8YcnYBzpl74wS_MPZoLySCBVknd9OTej8vlcH0Vh-opxF-wr2GKDeMmGWehuXQFG0P77WEizEJhaKbKM1S_Od6PV_4Pv1ro1fKmOms-HuJoRp8mW8uCHM?purpose=inline)

**测试模型 A：标准 Transformer**

首选

- 验证 Encoder、Attention、FFN。
- 验证模块层级和节点连接。
- 验证 Tensor Shape。

[Schematic of a message passing neural network (MPNN), the main class of... | Download Scientific Diagram](https://images.openai.com/static-rsc-4/EuKniEqsfSA_N3uew5kGkKqYV17VlRGTRB7akfWtPZ8tFVYnez9A_3p_OW6fFX5u_5xLfNXN59TQ9ECA-5UGs-__x4hpFdF1gKa0f2nPDkbMEJxI3dFLp0quZzw435xr4xsMmIwmBJC5_0LmHW_OUSxcseRuFXSICZfVmmFpxhM?purpose=inline)

**测试模型 B：GNN**

- 验证图结构和多分支连接。
- 验证 Message Passing。
- 验证非线性网络结构。

[Medium](https://images.openai.com/static-rsc-4/RusMgpyFJEmw3En3RPLJgnlugNLGUc4p_yXf_HUneZvM_i3pC6I8aSBBhjGMCZ35UTElFEnaZ8nRb8HuYnQuQ3mrsTkhNsCnDfH8Gj3nEbOzrOjKXgywSoqu94dSati96rHY-9cUSjERvaJqM0DbQwShWVvFM9Uo44MmjcGfX7Y?purpose=inline)

**测试模型 C：T5 / ReactionT5**

- 验证 Encoder-Decoder。
- 验证 Cross Attention。
- 验证复杂模型的层级展开。

这样可以避免 V0.1 只支持简单的线性网络，到了 ReactionT5 才发现架构设计不够用。

## **七、开发顺序和时间安排**

如果由一个熟悉 React、Python、PyTorch 的开发者负责，可以先按下面的节奏规划：

| 时间    | 开发内容                   | 交付物  |
| ----- | ---------------------- | ---- |
| 第 1 周 | 项目初始化、Model IR、ONNX 解析 | 基础工程 |
| 第 2 周 | PyTorch 解析、2D 结构图      | V0.1 |
| 第 3 周 | 节点查询、模块展开、参数面板         | V0.2 |
| 第 4 周 | Three.js、3D 模型结构       | V0.3 |
| 第 5 周 | Hooks、Tensor 数据采集      | V0.4 |
| 第 6 周 | 数据流动画、播放控制             | V0.5 |
| 第 7 周 | Attention、激活值和分析       | V0.6 |
| 第 8 周 | 模型对比、测试、优化             | V0.7 |

这是一个初步估算，复杂模型兼容性和 3D 性能优化可能需要额外时间。

## **八、建议的项目目录**

```
modelview-studio/
│
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   │   ├── ModelLibrary/
│   │   │   ├── ModelWorkspace/
│   │   │   ├── ModelCompare/
│   │   │   └── ModelAnalysis/
│   │   │
│   │   ├── components/
│   │   │   ├── ModelCanvas2D/
│   │   │   ├── ModelCanvas3D/
│   │   │   ├── NodeInspector/
│   │   │   ├── TensorInspector/
│   │   │   ├── LayerPanel/
│   │   │   └── Timeline/
│   │   │
│   │   ├── visualization/
│   │   │   ├── renderers/
│   │   │   ├── layouts/
│   │   │   ├── animations/
│   │   │   └── interactions/
│   │   │
│   │   ├── stores/
│   │   └── types/
│   │
│   └── package.json
│
├── backend/
│   ├── parsers/
│   │   ├── onnx_parser.py
│   │   ├── pytorch_fx_parser.py
│   │   └── module_parser.py
│   │
│   ├── execution/
│   │   ├── model_runner.py
│   │   ├── hooks.py
│   │   └── trace_collector.py
│   │
│   ├── analysis/
│   │   ├── parameter_analysis.py
│   │   ├── tensor_analysis.py
│   │   └── attention_analysis.py
│   │
│   ├── schemas/
│   │   └── model_ir.py
│   │
│   ├── api/
│   └── main.py
│
├── examples/
│   ├── transformer/
│   ├── gnn/
│   └── reactiont5/
│
├── tests/
├── docs/
└── README.md
```

## **九、我认为必须注意的三个问题**

**1. 不要过早追求所有模型兼容。**

先做好 PyTorch 和 ONNX。PyTorch FX 遇到动态控制流、自定义算子时可能无法完整符号化，需要提供模块树、Hooks 等回退方案。

**2. 不要把 3D 当成简单的 2D 图形立体化。**

3D 必须有独立布局算法，例如按层级排列、按模块分组、连接关系空间布线，否则大型模型会变成一团线。

**3. 动画必须与真实计算记录对应。**

不能只是让节点依次闪烁。要记录输入输出、执行顺序、Tensor 形状，才能真正实现逐层追踪和计算过程回放。

## **十、最终建议：先把 V0.1 做出来**

我建议你现在先不要同时开发八个阶段。

第一轮只做下面这条完整链路：

## **V0.1 最小可用产品**

1. 上传一个 ONNX 模型。
2. 自动解析模型计算图。
3. 生成完整的 2D 架构图。
4. 点击 Attention 模块，展开内部节点。
5. 点击节点，查看输入输出维度和参数。
6. 支持搜索节点和定位。

完成后就有一个可用的模型结构查看器

完成后，再逐步加入 3D 和动态计算。

**最后还有一个产品方向上的建议：不要把自己定位成 Netron 的另一个版本。**

Netron 解决的是「模型文件里面有什么节点」，而你的产品应该解决三个问题：

- 模型是如何组成的？
- 模型内部是如何计算的？
- 数据是如何在模型中流动和变化的？

这三个问题才是 ModelView Studio 真正值得投入的地方。
