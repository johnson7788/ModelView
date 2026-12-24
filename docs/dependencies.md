# 依赖版本、许可证与商用提示

快照日期：2026-12-24。版本来自当前 `uv.lock` / `frontend/pnpm-lock.yaml` 的安装结果。
许可证信息取自各包元数据（`importlib.metadata` 与 `package.json`），仅作工程记录，不替代法律审查。

## 后端运行时（Python）

| 包 | 版本 | 许可证 | 商用提示 |
| --- | --- | --- | --- |
| fastapi | 0.168.4 | MIT | 保留版权与许可声明即可商用 |
| uvicorn | 0.58.0 | BSD-3-Clause | 保留声明；不得用作者名义背书 |
| pydantic | 2.14.4 | MIT | 保留声明 |
| python-multipart | 0.0.37 | Apache-2.0 | 保留 LICENSE/NOTICE，修改文件需说明 |
| onnx | 1.24.0 | Apache-2.0 | 保留 LICENSE/NOTICE，修改文件需说明 |
| onnxruntime | 1.32.0 | MIT | 保留声明 |
| numpy | 2.5.5 | BSD-3-Clause（并含 0BSD/MIT/Zlib/CC0 组件） | 保留声明，注意捆绑组件 |
| torch | 2.16.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | 保留全部第三方许可文本；会带入 CUDA / NVIDIA 等传递依赖 |
| safetensors | 0.8.0 | Apache-2.0 | 保留 LICENSE/NOTICE |

开发/测试：`pytest 8.4.2`（MIT）、`httpx 0.29.0`（BSD-3-Clause）。
`uv.lock` 锁定 68 个包（含 torch 的 CUDA / NVIDIA 传递依赖；macOS 不会安装 GPU 轮子）。
PyTorch 的上游 wheel 内含多个第三方组件，许可表达见上表；公网部署前请复核实际安装轮子的
`dist-info`，以及 Intel MKL / NVIDIA cuDNN 等传递组件的单独许可证是否适合使用场景。

## 前端运行时（Node）

| 包 | 版本 | 许可证 | 商用提示 |
| --- | --- | --- | --- |
| react / react-dom | 19.3.1 | MIT | 保留声明 |
| react-router-dom | 7.18.8 | MIT | 保留声明 |
| @xyflow/react（React Flow） | 13.1.0 | MIT | 保留其画布署名；若移除署名需按项目条款订阅 Pro |
| zustand | 5.1.1 | MIT | 保留声明 |
| @dagrejs/dagre | 3.1.5 | MIT | 保留声明 |
| lucide-react | 1.95.0 | ISC | 保留声明 |
| three | 0.162.0 | MIT | 保留 LICENSE；选用 0.162 以保留 WebGL1 兼容与无 WebGL2 环境回退 |
| gsap | 3.15.1 | GreenSock Standard “no charge” license | 用于 Trace 回放时间轴；保留许可信息，商用/再分发前核对 https://gsap.com/standard-license |
| @fontsource-variable/instrument-sans | 5.3.1 | OFL-1.1 | 可嵌入商用；不可单独售卖字体；保留 OFL 文本 |
| @fontsource/instrument-serif | 5.3.1 | OFL-1.1 | 同上 |
| @fontsource/jetbrains-mono | 5.3.1 | OFL-1.1 | 同上 |

## 前端开发工具

| 包 | 版本 | 许可证 |
| --- | --- | --- |
| typescript | 5.9.3 | Apache-2.0 |
| vite / @vitejs/plugin-react | 8.4.5 / 6.4.0 | MIT |
| vitest | 5.1.2 | MIT |
| eslint / @eslint/js | 10.17.0 / 10.0.1 | MIT |
| typescript-eslint | 8.77.0 | MIT |
| eslint-plugin-react-hooks / react-refresh | 7.1.1 / 0.5.8 | MIT |
| prettier | 3.10.3 | MIT |
| @types/node / react / react-dom / three | 26.6.12 / 19.3.4 / 19.3.0 / 0.162.0 | MIT |
| globals | 17.15.1 | MIT |

### 传递依赖提示（`pnpm licenses list` 全量，2026-12-24）

全量依赖共覆盖：MIT 161、Apache-2.0 15、ISC 18、BSD-2-Clause 5、BSD-3-Clause 3、
OFL-1.1 3、BlueOak-1.0.0 2、MPL-2.0 2、CC-BY-4.0 1、GSAP Standard “no charge” 1。

- 生产依赖（`--prod`）只有 MIT / ISC / BSD-3-Clause / OFL-1.1，**没有** GPL/AGPL/MPL。
- `lightningcss` 与 `lightningcss-darwin-arm64`（MPL-2.0）只出现在开发/构建工具链；
  MPL 是文件级弱 copyleft，若修改这些文件需公开修改，未修改的使用不要求开源本项目。
- `caniuse-lite` 为 CC-BY-4.0（开发工具数据），再分发时注意署名；
  `minimatch` 一带有 BlueOak-1.0.0，同样是宽松许可。上线前请用锁定版本重新生成清单复核。
- 没有任何运行时依赖使用 GPL/AGPL。MIT/ISC/BSD 类共同要求：保留 copyright 与许可文本。

## 设计参考，不是捆绑依赖

[Netron](https://github.com/lutzroeder/netron)、
[Torchview](https://github.com/mert-kurttutan/torchview)、
[Model Explorer](https://github.com/google-ai-edge/model-explorer) 只用于交互/产品研究；
本项目没有复制其源码到仓库。Three.js 0.162.0 已在 V0.3 安装用于 3D 结构场景；
GSAP 仍属于 V0.5 的候选，当前未安装。

## 复核命令

```bash
uv lock --check
cd frontend && pnpm licenses list --prod --json > /tmp/modelview-prod-licenses.json
cd frontend && pnpm licenses list --json > /tmp/modelview-all-licenses.json
```
