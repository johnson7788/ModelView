# 从 Hugging Face / ModelScope 仅导入架构

模型库导入区的 **ModelScope 或 Hugging Face 导入** 标签页可以从仓库链接或 `owner/model` repo id 生成一张
**配置推导的 Model IR**。适合先了解大模型的层数、隐藏维度、注意力头、MoE 专家规模和参数
估算，不需要下载几百 GB 权重。

![DeepSeek-V4.1-Flash-1214 配置推导图](hub-architecture-import.png)

## 使用

1. 打开模型库，点击首屏标题下的 **ModelScope 或 Hugging Face 导入** 按钮（会自动展开并滚到输入区），
   或在下方的「模型导入」区块中切换到 **ModelScope 或 Hugging Face 导入** 标签。
2. 粘贴模型页链接，例如
   `https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214`，
   或 Hugging Face 的 `https://huggingface.co/owner/model`、`owner/model`。
3. 「仓库来源」可保持「自动识别」，也可明确选 Hugging Face 或 ModelScope。
4. 点击「生成配置推导图」，成功后直接进入模型工作区。

支持 Hugging Face 官方域名与 `hf-mirror.com` 镜像；Hugging Face 直连失败时会自动尝试
镜像。ModelScope 链接使用与 `modelscope.cn` 相同的仓库路径。

模型库从上到下依次是等宽的「模型导入」「内置示例模型」「已导入的模型」三块卡片，每块
右上角都有「展开 / 收起」；内置示例默认收起，导入区折叠后点击首屏按钮会自动展开并定位。

同一 `provider + repo_id + config` 的并发导入会在服务锁内只落一份记录；若上次进程在
创建目录后、写数据库前中断，下一次导入会清理这个确定性 id 的孤儿目录并重建。

## 会读取什么

- 必须：仓库根目录 `config.json`。
- 可选：`model.safetensors.index.json`（读取张量名、权重文件分片数、总字节数）。
- 不下载：`.safetensors`、`.bin`、`.pt` 等权重文件。
- 不执行：远程 Python 代码、自定义算子或 `trust_remote_code`。文件列表中的 `.py` 仅作为
  候选名称记录，不会运行。

服务端只构造受信任的 Hub 下载 URL（严格的 `owner/model` 正则 + 固定站点），并在读取元数据
时使用 socket 超时与单响应大小上限。`MODELVIEW_HUB_MAX_METADATA_BYTES` 是文件列表、
`config.json`、权重索引各自的响应上限，不是累计下载预算。

## 页面上的口径区分

配置推导记录有明确的来源标记：

- 模型卡显示 **CONFIG · 无权重 / CONFIG → GRAPH**，状态为「配置已推导」；
- 工作区顶部横幅显示「配置推导 · 未加载权重」、来源链接、配置数字与估算；
- 侧栏的字段改为「模型层数」「参数估算」，文件类型为「配置 · 索引」；
- 动态演示页签被禁用，计算分析页明确提示没有真实 Forward Trace；
- 不会生成真实 Attention 权重、激活统计或 FLOPs。

## 推导出的逻辑图

以 `deepseek-ai/DeepSeek-V4.1-Flash-1214` 为例，配置读取结果：

- `text_config.num_hidden_layers = 40`
- `hidden_size = 5120`，64 个注意力头，KV 头数为 1，head_dim 512
- `n_routed_experts = 384`，`num_experts_per_tok = 6`，1 个共享专家
- `vocab_size = 129280`，视觉塔 32 层，存在 DSpark / Engram / next-N 等配置字段
- 48 个权重分片、合计约 510.3 GB 权重（**仅从文件列表读取大小，没有下载**）
- 参数估算合计约 555.6B，每 token 激活约 20.5B（按配置公式估算，不是权重张量求和）

图的结构是**逻辑模块图**：

```
input_ids ─┐
pixel_values → Vision encoder ─┤
input_ids → Token embedding ──→ Decoder stack ×40 → Final norm → LM head → logits
                                 ├─ RMSNorm → Attention → Add
                                 └─ RMSNorm → MoE(Router → Routed experts → weighted sum) → Add
```

`Decoder stack ×40` 是**单层模板 + 重复次数**，不是复制 40 份独立节点。展开它能看到
`input_norm → attention → attention_add → ffn_norm → ffn → ffn_add`；MoE 的
384 个专家合并为一个 `routed_experts ×384` 逻辑节点，显示 router / shared expert / merge。
这些节点 `kind` 是模块或逻辑算子，`metadata.architecture_source = "config_derived"`。

## 支持的配置类型

当前推导器面向 decoder-only Transformer，识别常见字段：

- DeepSeek（包括带 `text_config` / `vision_config` 的多模态配置）
- LLaMA / Qwen / Mixtral 以及通用 MoE
- 注意力类型提示：GQA、普通 MHA、带 low-rank / latent 投影的注意力
- 参数估算基于 `hidden_size`、`num_hidden_layers`、`num_attention_heads`、
  `num_key_value_heads`、`intermediate_size`、`moe_intermediate_size`、专家配置、
  `vocab_size`、`tie_word_embeddings` 和可选 vision config 的通用公式

这只是配置推导，不是模型特定实现的完整复刻。量化精度、Norm 小数、bias、Engram、
DSpark、next-N heads 和实现专有结构可能未计入参数估算；页面会显示对应说明。

## API 与设置

```http
POST /api/architecture/import
Content-Type: application/json

{"reference":"https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214","provider":"auto"}
```

`provider` 可为 `auto`、`huggingface`、`modelscope`。成功返回 `ModelRecord`
（`format: "architecture"`, `parse_status: "parsed"`），随后按正常模型 id 打开
`GET /api/models/{id}/ir`。重复导入同一 repo 与同一配置会返回已有记录。

相关环境变量：

- `MODELVIEW_HUB_TIMEOUT_SECONDS`（默认 20）
- `MODELVIEW_HUB_MAX_METADATA_BYTES`（默认 32 MiB）
- `MODELVIEW_HUB_HF_ENDPOINTS`（逗号分隔；默认 huggingface.co 后自动回退 hf-mirror.com）
- `MODELVIEW_HUB_MODELSCOPE_ENDPOINT`（默认 https://www.modelscope.cn）

## 可复现验证

`tests/test_hub_architecture.py` 覆盖 URL / repo id / provider 校验、DeepSeek V4.1 配置
的层数 / 专家数 / 参数估算、Llama GQA 回退、只抓取 config/index 的抓取白名单，以及
`POST /api/architecture/import` 持久化后双输出摘要与禁用真实 Trace 的行为。
