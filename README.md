# BitGS Simulator

BitGS 提供三个共享同一逐视角工作量的执行层：PyTorch 数值模型验证分层高斯表示、Blending 舍入特征加载和对角部分积的数值契约；CUDA trace replay 测量软件数据流的访存与部分积服务率；RTL-oriented 周期模型以 PPU、QISU、DBLU 和 CBRU 四个独立模块计算稳态吞吐及单帧延迟。GPU 与 ASIC 后端使用同一组技术开关，因此完整 BitGS 是两个单技术路径的直接组合。

## 消融矩阵

| ID | 后端 | 动态高斯量化加载 | 跨通道比特级渲染 |
| --- | --- | --- | --- |
| `gpu_base` | CUDA | 关闭 | 关闭 |
| `gpu_dynamic_loading` | CUDA | 开启 | 关闭 |
| `gpu_bit_rendering` | CUDA | 关闭 | 开启 |
| `gpu_bitgs` | CUDA | 开启 | 开启 |
| `asic_base` | ASIC | 关闭 | 关闭 |
| `asic_dynamic_loading` | ASIC | 开启 | 关闭 |
| `asic_bit_rendering` | ASIC | 关闭 | 开启 |
| `asic_bitgs` | ASIC | 开启 | 开启 |

`evaluation/ablations.json` 是消融关系的唯一配置源。评估器逐视角检查每条包含关系，GPU 检查帧时间，ASIC 同时检查稳态服务周期和单帧延迟；任一叠加版本发生倒退时运行直接失败。

## 工件运行

仓库以自身根目录为唯一的路径基准，不依赖上级 QuantGS 工作区、绝对路径或外部 DeGS 源码。项目要求 Python 3.12 和 PyTorch，GPU trace replay 与渲染质量评估还需要 CUDA。首先创建本地环境并检查冻结输入：

```bash
./tools/setup_env.sh
source .venv/bin/activate
make verify
make smoke
```

安装后可使用命令行入口：

```bash
python3.12 -m pip install -e .
bitgs-validate --device cuda
bitgs-quality --output results/runs/quality.json
bitgs-evaluate --output results/runs/evaluation.json
```

也可直接从源码运行：

```bash
PYTHONPATH=src python3.12 -c 'from sim.evaluate import evaluate; print(evaluate()["summaries"])'
```

正式入口为 `bitgs-validate`、`bitgs-quality` 和 `bitgs-evaluate`。质量评估在官方 138 个测试视图上重建完整分层高斯并实际渲染 PSNR、SSIM 和 LPIPS；性能评估可使用 `--scene`、`--view-index` 或 `--asic-only`。CUDA 扩展按源码指纹编译至 PyTorch 用户缓存，不在工件目录生成构建产物。完整 AE 步骤、运行时间语义和数据准备方法见 `ARTIFACT_EVALUATION.md`。

## 数据与基线

性能评估使用 `data/` 中校验和固定的逐视角 trace、质量参考和 DeGS 论文结果，因此克隆仓库后即可运行 ASIC 消融。完整质量评估所需的模型和 GT 图像不进入 Git，由以下命令按 ZIP 成员范围下载至忽略的 `datasets/cache/`：

```bash
make prepare-data
make verify-data
```

DeGS 仅作为论文报告基线。仓库不包含 DeGS RTL、源码入口或执行路径，评估器只读取 `data/baselines/degs/` 中固定的逐场景吞吐和物理实现数据。

## 输出定义

评估输出包含代码与输入指纹、解析后的全部配置、CUDA 服务率、逐视角计数器、逐场景汇总和完整结果。GPU 帧时间由 CUDA 实测服务率重放逐视角逻辑访存与部分积任务，并加上实测固定阶段时间。ASIC 输出同时给出：

- `throughput_cycles`：四个流式模块服务周期的最大值，对应稳态帧间隔。
- `latency_cycles`：四个模块服务周期之和，对应单帧端到端延迟。
- `*_cycles`：PPU、QISU、DBLU 和 CBRU 的独立模块周期，用于识别瓶颈遮蔽。

Stage 1 的属性转化仅在场景装入或模型更新时执行一次，不摊入逐帧指标。逐帧计时从分层属性加载与在线展开开始，到像素写回结束。逐场景结果同时报告中位稳态 FPS、P95 稳态帧间隔和模型已装入后的 P95 单帧端到端延迟。P95 在同一场景的官方测试视图之间计算，表示相机视角引起的工作量尾部，不表示重复运行抖动。

`evaluation/targets.json` 直接引用冻结的 Orin 和 DeGS 逐场景结果，将完整 BitGS 的目标固定为每个场景达到 `1.8× DeGS`。目标比较采用与基线一致的逐场景中位帧间隔和跨场景几何平均，不通过消融结果反向调整硬件资源。

正式 138 视角运行保存在 `results/bitgs_simulator/evaluation.json`，数值验证和质量结果分别保存在 `results/bitgs_simulator/validation.json` 与 `results/bitgs_simulator/quality.json`。当前完整 BitGS 的跨场景结果为 `2.474× DeGS` 和 `7.009× Orin`，六个场景均达到 `1.8× DeGS` 目标。以六场景等权口径计算，完整设计相对仅启用动态加载的版本获得 `1.843×` 中位稳态加速和 `1.829×` P95 稳态帧间隔加速。单独开启跨通道比特级渲染时，中位稳态吞吐受其他流水阶段限制；其 P95 单帧端到端延迟相对基线提升 `1.240×`。

AGX Orin 上的软件数据流结果由 `baselines/orin_bitgs/runner.py` 生成。该路径将逐视角 BitGS 协同读取比例和贡献跳过比例作用于同视角的 Orin 分阶段实测时间，并使用 NCU memory-dependency stall share 区分访存与计算分量，最终归一化到权威 CUDA Event 端到端延迟。全部 138 个视角的冻结结果位于 `results/orin_bitgs_dataflow/`，六场景吞吐加速几何平均为 `1.300×`。

完整分层表示相对同次原生 FP32 渲染的六场景等权平均为 `94.786 dB` PSNR、`0.999999847` SSIM 和 `4.78e-7` LPIPS-VGG。最差测试视图仍达到 `77.133 dB` PSNR 和 `0.9999945` SSIM，全部 138 个视图满足 `evaluation/quality.json` 中的近乎无损约束。成对渲染相对 GT 的等场景平均变化为 `+9.13e-8 dB` PSNR、`-3.90e-8` SSIM 和 `+8.53e-7` LPIPS-VGG；冻结 FP32 指标只用于记录评估环境的协议漂移。

## 数值与工作量契约

- 分层表示按 16 个 Morton 相邻高斯共享基准值，使用 8-bit 初始修正和四层 4-bit 修正。
- Stage 4 的 RF-CAM 功能模型只预测首次加载范围，最终修正层数由 Stage 5 的输出舍入判定确定。
- Stage 5 将 binary32 的 24-bit 有效数划分为六个 4-bit 段，并逐对角线联合传播未读取属性与未生成部分积的范围。数值验证允许首批预测不足时继续请求修正，并要求最终结果与完整有效数乘积逐比特一致。
- CPC 对每个 Gaussian–tile 比较原对角早停工作量与完整部分积复用工作量。复用路径使用真实渲染采样得到的逐 digit 唯一值比例，并在全部有效对角线完成后执行一次精确舍入检查；工作量较高时回退原对角路径。
- 聚合性能重放使用质量曲线确定的首批精度预算，并依据实测颜色与可见性块宽统计该预算内取消的修正层和部分积。功能验证使用全部四层修正检查最坏情况下的精确回退路径。
- Challenge 2 探针同时保存最小矩形的两个操作数块宽。性能模型按照实测宽度重放到达该矩形边界所需的完整 MSB-first 对角线，不把矩形面积直接当作对角工作量，也不因丢失长宽信息引入额外的最坏形状膨胀。
- RGB 联合块宽 trace 保留同一次 Blending 更新内三个颜色通道的六个操作数前缀，可直接计算统一位宽、固定通道槽位利用率与三通道收敛差，不使用独立边缘分布的随机配对。
- CBRU 周期模型同时检查 DPPA、舍入比较和 GCU 吞吐。GCU 标量发射宽度由每个像素状态存储体的通道数与存储体数量共同派生。
- 聚合工作量从真实质量曲线中选择首个达到原生 FP32 渲染质量的修正层数，再按 Stage 1 的共享基准值、共享指数和分层修正位宽计算属性流量。Stage 2/3 的融合模型显式移除独立 validity mask、count/scan、intersection prefix 和多遍 radix 流量，并加入 QISU 的 96-bit heap record 与 64-bit ordered record。
- 138 个原生分辨率视角、逻辑流量和部分积直方图均由 `configs/simulator.json` 绑定。硬件位宽、容量、周期和阵列规模均来自 `configs/hardware/bitgs_asic.json`，派生关系在加载配置时验证。

本仓库仅保存正式实现、配置、评估清单和可复现结果。临时分析、局部微基准输出和开发笔记不得写入版本控制。
