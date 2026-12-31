[English](README.md) · 简体中文

<p align="center">
  <img src="docs/assets/readme/proofline-mark.svg" alt="Proofline" width="84">
</p>

<h1 align="center">Proofline</h1>

<p align="center"><strong>零 GPU 屋顶线分析、C++23 源码编译器与跨厂商微核规划器——专为 PyTorch、大模型与 Coding Agent 打造。</strong></p>

<p align="center">
  在纯 CPU 上描述一次模型或算子、绑定任意显卡或万卡集群，上卡前直接产出可编辑 PyTorch 补丁、训练态 Autograd Triton/CUDA 核与跨厂商微核方案。
</p>

<p align="center">
  <a href="#直接交给-ai-agent-使用"><b>交给 AI Agent</b></a> ·
  <a href="#安装与-60-秒上手"><b>安装上手</b></a> ·
  <a href="#实卡验证结果"><b>实测基准</b></a> ·
  <a href="docs/commands.md"><b>命令文档</b></a> ·
  <a href="proofline/skills/proofline/SKILL.md"><b>Skill 手册</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/Proof-Line/proofline/actions/workflows/ci.yml"><img src="https://github.com/Proof-Line/proofline/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-3.0.0-0f766e.svg" alt="v3.0.0"></a>
</p>

## 直接交给 AI Agent 使用

大多数人不会通读 500 行性能工具手册——把下面这段话直接贴给 **Claude Code、Codex、Cursor 或 Antigravity** 即可开工：

```text
帮我安装 Proofline，先运行 `proofline skill`，在 CPU 上分析我的模型瓶颈，
再输出经过校验的 PyTorch 源码补丁或优化 kernel，确认无误后再上 GPU 实测。
```

- **按需加载的内置 Skill（`proofline skill`）**：随包附带 33 篇按任务拆分的 Markdown 手册（`proofline skill --list`）。Agent 只需按需拉取当前任务页（如 `compile`、`verify`、`fit`、`paired`、`forge`、`microkernel`、`locate-error`），不把大段文档塞爆上下文。
- **原生 MCP 服务（`proofline mcp`）**：通过 stdio 暴露 **22 个 JSON-RPC 工具**，与 CLI、Python SDK 共享同一套 C++23 引擎与双 IR 契约（[MCP 说明](docs/mcp.md)）。
- **机器友好契约**：请通过各命令的 `--help` 查看 JSON 支持情况，修订标识视查询而定。`diff`、`bench` 支持回归门禁，`mcp` 通过标准输入输出使用 JSON-RPC。

## 核心能力

<table>
  <tr>
    <td width="33%" valign="top">
      <a href="docs/source-deployment.md"><img src="docs/assets/readme/card-01-compiler.svg" alt="源码到补丁编译器" width="100%"></a><br>
      <b>01 · 源码直出可编辑补丁</b><br>
      静态解析 Python AST → C++23 IR → 直接写出可编辑 <code>.py</code> 与 <code>git apply</code> 补丁；Cora 比 <code>torch.compile</code> 快 <b>6.8×</b>（峰值中间显存 <b>−97.8%</b>），静态编译时不导入模型。
    </td>
    <td width="33%" valign="top">
      <a href="docs/dual-ir.md"><img src="docs/assets/readme/card-02-dual-ir.svg" alt="双 IR 一体化引擎" width="100%"></a><br>
      <b>02 · 双 IR 一体化（A = Q(S, Φ)）</b><br>
      模型（<code>Semantic IR</code>）与硬件（<code>Constraint IR</code>）各自编译一次，离线复用到 <code>check</code>、<code>fit</code>、<code>solve</code>、<code>schedule</code>、<code>compile</code> 与 <code>forge</code>，覆盖 38+ 硬件预设。
    </td>
    <td width="33%" valign="top">
      <a href="docs/serving.md"><img src="docs/assets/readme/card-03-sizing.svg" alt="零权重 LLM 与万卡集群选型" width="100%"></a><br>
      <b>03 · 零权重 LLM 与万卡选型</b><br>
      零权重读取 HF <code>config.json</code>、<code>.safetensors</code>、<code>.gguf</code> 与 <code>.onnx</code> → 输出显存、<code>$/1M tok</code>、万卡 ETTR 与现成 <code>vLLM</code> / <code>SGLang</code> 启动命令。
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <a href="docs/compare-training.md"><img src="docs/assets/readme/card-04-training.svg" alt="训练态 Autograd 与显存前沿" width="100%"></a><br>
      <b>04 · 训练态 Autograd 与显存前沿</b><br>
      导出融合 <code>torch.autograd.Function</code> Triton 前反向核（RMSNorm、LayerNorm、Softmax、RoPE，兼容高阶导）与重计算方案（训练峰值显存最高 <b>−64.9%</b>）。
    </td>
    <td width="33%" valign="top">
      <a href="docs/forge.md"><img src="docs/assets/readme/card-05-microkernel.svg" alt="跨厂商微核压榨与审计" width="100%"></a><br>
      <b>05 · 跨厂商微核压榨与审计</b><br>
      按硬件代推导 fragment 归属与多级异步环，静态审计 <code>.cu/.hip/.metal/.py</code>，并在 CPU 网格上检验 Estrin FMA 候选。规划覆盖 TPU 和昇腾，代码生成面向 CUDA/HIP/Metal/Triton。
    </td>
    <td width="33%" valign="top">
      <a href="docs/evidence.md"><img src="docs/assets/readme/card-06-verify.svg" alt="PTX 审计、误差定位与配对实测" width="100%"></a><br>
      <b>06 · PTX 审计、误差定位与实测</b><br>
      上卡前静态 PTX/Triton 竞争与 Z3 反例检索、因果 FP32 逐层替换排错（<code>locate-error</code>），以及 L2 清缓存交替 A/B-B/A 95% CI 实测（<code>bench</code>）。
    </td>
  </tr>
</table>

## 实卡验证结果

下表全部数据均来自本仓库可复现配对基准或公开上游 PR（各报告均记录完整硬件、驱动与 PyTorch 版本）：

| 实测对象 / 基准 | 硬件 | 对照基线 | Proofline 实测结果 | 证据来源 |
| --- | --- | --- | --- | --- |
| **CleanJepa** I-JEPA 预测器（PR #258，BF16 AMP） | RTX 5090 | 原版 Eager | 前反向配对提速 **4.61%**（95% CI 2.69–6.60%），整步峰值显存 **−309.4 MiB** | [CleanJepa #258](https://github.com/HappyFox001/CleanJepa/pull/258) |
| **Cora** GNN 投影（`(A@X)@W → A@(X@W)`） | RTX 3070 Ti | `torch.compile`（`2,491 µs`，15.4 MiB 中间显存） | **`367 µs`（快 6.8×）**，中间显存压至 **339 KiB（−97.8%）** | [compare-forward](docs/compare-forward.md) |
| **7 个开源模型（13 组 shape）** 配对几何均值 | RTX 3070 Ti | 默认 `torch.compile` | 单独导出 **1.177×**（`P`），联合编译 **1.210×**（`P+C`），CUDA Graph 回放 **1.472×** | [compare-forward](docs/compare-forward.md) |
| **8,192 行 MLP 训练** 重计算前沿 | RTX 3070 Ti | 默认 `torch.compile`（738.3 MiB） | 峰值显存压至 **259.3 MiB（−64.9%）**，步时仅增 16.2%（`P+C`） | [compare-training](docs/compare-training.md) |
| **规格书 vs. 实测校准记分卡**（7 组负载） | RTX 5090 / M4 Pro / M3 | 规格书理论下界 | 平均达成率 **85.1%**；15 秒 `proofline calibrate --measure` 消除其余偏差 | [硬件预设](#内置硬件预设与模型边界) |

> **能力与边界声明**：所有解析下界均建立在显式理想化屋顶线与调度模型内（依赖追踪到的计算图、强制工作量/访存量与硬件常数）；静态 PTX/源码审计校验既定规则与 Z3 约束，不等同于全芯片仿真。Proofline 不会宣称自动发明新的反向数学恒等式——遇到非常规扫描算子（如 Stick-Breaking Attention、GLA），用 `proofline forge microkernel` + `audit-kernel` 搭配 `proofline skill microkernel` 与 Agent 协同攻关，并用 `proofline bench` 实卡把关。

<a id="native-engine-and-editable-workloads"></a>
## 安装与 60 秒上手

直接从 [GitHub Releases](https://github.com/Proof-Line/proofline/releases) 安装预编译 wheel，或在 Python 3.10+ 与 C++23 编译器环境下从源码构建（纯 CPU 环境可先装对应 PyTorch CPU 包）：

```bash
python -m pip install -e .                 # 核心 C++23 引擎 + CLI + 21 MCP 工具 + 32 篇 Skill
python -m pip install ".[formal]"          # 可选：Z3 SMT 反例检索 + SymPy 符号公式
```

**1. 零权重算完大模型集群与启动命令：**

```bash
proofline fit deepseek-v3 --gpu 8xb200 --quant fp8 --compare-gpus 8xh200,8xb200,8xmi355x
```

```text
[Fit] DeepSeek-V3-671B on 8xB200 (FP8/KV-FP8, L0=4096, gen=512, SLO: TTFT<=1000ms, TPOT<=50ms)
  VRAM weights=624.94 GiB | KV/seq=154.41 MiB | TP=8 DP=1 | fits=True | mode=colocated
  ...
```

以上为模型估算节选，不是真机基准。加 `--json` 可读取完整的 `launch_configs.vllm` 模板，使用前请替换为实际模型路径或 ID。

**2. 静态改写 Python 工程并输出 `git apply` 补丁：**

请在包含 `examples/` 的仓库根目录运行。标准安装依赖 PyTorch；静态源码编译不导入模型，也不需要 GPU。

```bash
proofline source optimize examples/source_ir --entry Projection --input x=256,16:fp32 \
  --semantics algebraic --project-root examples --emit-source build/opt --emit-patch build/opt.patch
git apply --check --directory=examples build/opt.patch
```

**3. 跨厂商微核压榨与核函数源码静态体检：**

```bash
proofline forge microkernel stick_breaking \
  --compare-gpus a100,rtx5090_measured,h100,b200,mi300x,mi355x,apple_m4_pro_measured --dtype bf16
mkdir -p build
proofline forge scaffold gemm --backend cuda --gpu rtx5090_measured --dtype bf16 \
  --m 256 --n 64 --k 1024 --out build/kernel.cu
proofline forge audit-kernel build/kernel.cu --gpu rtx5090_measured --dtype bf16 \
  --family gemm --batch 1 --heads 1 --q-len 256 --kv-len 64 --head-dim 1024
proofline skill microkernel
```

这里仅生成并静态审计 CUDA 源码，不执行它。

**4. 用 Python SDK 复用同一组双 IR（`Semantic IR` + `Constraint IR`）：**

先生成两个文件。这里是双输入的 `Projection(x, weight)`，不是第 2 步的单输入模型。

```bash
mkdir -p build
proofline source compile examples/physical/model.py -o build/projection.json
proofline constraints --gpu h100 -o build/target.json
```

```python
from pathlib import Path
import proofline as pl

engine = pl.Engine(Path("build/target.json"), dtype="bf16")
model = pl.SemanticInput(Path("build/projection.json"), entry="Projection",
                         inputs=["x=256,1024:bf16", "weight=1024,64:bf16"])
check = engine.check(model).payload()
tile = engine.schedule(model, family="gemm", region=0)
squeeze = engine.forge(model, action="microkernel", region=0)
assert check["semantic_revision"] == tile["semantic_revision"] == squeeze["semantic_revision"]
print(tile["region"]["dimensions"])
```

## 命令、Skill 与 MCP 路由表

26 个 CLI 子命令（`proofline <verb>` 或 `python -m proofline <verb>`）与 21 个 MCP 工具（`proofline mcp`）共用同一套底层引擎（[完整命令参考](docs/commands.md)）：

| 任务流 | CLI 子命令 | 核心能力与文档入口 |
| --- | --- | --- |
| **Agent 与配置底座** | `skill`, `config`, `constraints`, `solve`, `mcp` | 33 篇内置 Skill、TOML/JSON 覆盖配置（[config](docs/configuration.md)）、自定义成本程序（[program](docs/program.md)）、[约束 IR](docs/constraint-ir.md)、[22 个 MCP 工具](docs/mcp.md) |
| **源码编译与补丁导出** | `source`, `compile`, `pareto` | 静态 Python AST → 张量 SSA → 可编辑工程与 `git apply` 补丁（[source-ir](docs/source-ir.md)、[deployment](docs/source-deployment.md)），带守卫的 Triton/CUDA Autograd 与重计算导出（[source-export](docs/source-export.md)），[双 IR 复用](docs/dual-ir.md) |
| **单卡与万卡集群规划** | `check`, `fit`, `diff`, `plan`, `cluster` | PyTorch / HF `config.json` / `.safetensors` / `.gguf` / `.onnx`、MLA/MoE/VLM、LoRA/GRPO/扩散模型、1k–10k 卡 NVL72/Clos ETTR 与 PD 分离推理、离线 `--html` 报告、[免费 CPU CI 门禁](.github/actions/proofline-gate/action.yml) |
| **算法发现与底层调度** | `discover`, `blueprint`, `optimize`, `schedule` | [E-Graph 有界联合搜索](docs/discovery.md)、[有限概率协议与回滚验证](docs/protocols.md)、精确 Shearer/HBL 多级 I/O 下界、半环/Blelloch/SSD 对偶、前反向联合融合与重计算、32-bank SMEM CuTe XOR Swizzle、[GEMM/Attention/MoE/归约调度](docs/scheduling.md) |
| **微核锻造与自动闭环** | `forge`, `autoopt`, `autoloop` | 6 档启动开销计价、AST 校验 Triton/CUDA 骨架、FX 降级、跨厂商 `microkernel` 压榨 + 0-SFU Estrin FMA 卸载、静态 `audit-kernel`（[forge 文档](docs/forge.md)）、LOO 在线校准优化闭环 |
| **验证、排错与实机标定** | `verify`, `verify-ptx`, `lint-triton`, `locate-error`, `gap`, `bench`, `calibrate` | 统一模型/FX/算子/`pcc-v1` 差分验证预言机（数值、反向梯度、stride、别名与多调用状态）、PTX/Triton HB 屏障与 Z3 `int32`/TMA 审计、因果 FP32 逐层误差定位、Chrome Trace/NCU/SASS/Inductor 对账、L2 刷新交替 95% CI 实测、15 秒实机硬件标定 |

## 内置硬件预设与模型边界

[可编辑设备目录](proofline/config/data/devices.json) 内置 **38 项跨厂商硬件预设**（集群命令支持 `8xb200` 写法，也可直接传入实机标定 JSON）：

| 硬件系列 | 代表预设 | 关键微架构与实测备注 |
| --- | --- | --- |
| **NVIDIA**（`sm70..sm120`） | `rtx5090_measured`, `rtx5090`, `rtx_pro_6000`, `rtx5080`, `b300`, `gb200`, `b200`, `h200`, `h100`, `l40s`, `a100`, `l4`, `t4`, `v100` | `rtx5090`（`sm120`，170 SM，32 GiB，1,792 GB/s GDDR7）：FP32 累加下稠密 BF16/FP16 为 **209.5 TF**（`rtx5090_measured` 实测 195.7 TF / 1,508 GB/s），FP16 累加或稠密 FP8 为 **419.0 TF**（NVFP4 为 `838.0 TF`） |
| **AMD**（`cdna3/4`） | `mi355x`, `mi325x`, `mi300x` | Wavefront=64 MFMA、64–160 KiB LDS，区分 FNUZ（`cdna3`）与 OCP（`cdna4`）FP8/MXFP4 |
| **Apple Silicon**（`metal`） | `apple_m4_pro_measured`, `apple_m3_measured`, `m4_ultra`, `m4_max`, `m3_ultra`, `apple_m4` | 实测档案见 [`profiles/apple-m4-pro.json`](profiles/apple-m4-pro.json)（213.5 GB/s、5.99 TF BF16）与 [`profiles/apple-m3.json`](profiles/apple-m3.json)（85.8 GB/s、2.53 TF BF16），统一内存 0 PCIe 拷贝 |
| **TPU / NPU / Intel / CPU** | `tpu_v6e`, `tpu_v5p`, `ascend_910c`, `ascend_910b`, `gaudi3`, `xe_hpc`, `cpu_epyc_9654`, `cpu_xeon_8592` | 128×128 MXU、华为达芬奇 Cube+Vector UB、SIMD16 Xe-HPC、AVX-512/AMX |

两行命令贡献 15 秒实机硬件档案：`proofline calibrate --measure --out profiles/my-gpu.json && proofline calibrate --submit profiles/my-gpu.json`。独立的 Lean 4 模型代数参考见 [`proofs/OperationalBounds.lean`](proofs/OperationalBounds.lean)（运行期无需安装）；C++ 库嵌入与发版说明见 [docs/architecture.md](docs/architecture.md) 与 [docs/release.md](docs/release.md)。

## 参与贡献与开源协议

欢迎提交 Issue、PR、实机硬件标定档案与可复现基准，详见 [CONTRIBUTING.md](CONTRIBUTING.md)、[CHANGELOG.md](CHANGELOG.md) 与 [benchmarks/community/README.md](benchmarks/community/README.md)。
本项目基于 [Apache License 2.0](LICENSE)（`Apache-2.0`，署名声明见 [NOTICE](NOTICE)）开源协议发布。

### 贡献者

- **[@UmocxZzZ](https://github.com/UmocxZzZ)** — Tesla V100（`sm70`）预设、FP16 回退修复、PCIe 3.0 / NVLink 2.0 预设、`2× V100-SXM2-16GB` 实测标定与 `1CatRT` 参考基准（[#4](https://github.com/Proof-Line/proofline/pull/4)、[#5](https://github.com/Proof-Line/proofline/issues/5)、[#6](https://github.com/Proof-Line/proofline/issues/6)、[#7](https://github.com/Proof-Line/proofline/issues/7)）。
- **[@konradha](https://github.com/konradha)** — Apple M3（[#1](https://github.com/Proof-Line/proofline/pull/1)）、RTX PRO 6000 Blackwell Server Edition、B300、B200 与 L40S 实测标定档案。
