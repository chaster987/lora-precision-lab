[English](../README.md) · [六组成图对照](pairs.md) · [算法与数据](method.md) · [前期实验](earlier.md) · [Intel 推理后端](https://github.com/chaster987/xpu-fast-ops)

# LoRA Precision Lab

**只观察第一步，能决定后五步哪些 LoRA 投影可以用 INT8 吗？**

在这组四挂实验里，每类投影从 28 层中选择 14 层。按首步真实激活选，平均命中后五步写回误差最小的 **12.50 层**。只看权重大小命中 8.50 层，按同一组 LoRA 的历史校准结果选能命中 13.58 层。历史校准是一个很强的对照。

| BF16 海港人像 2753 | 首步自适应，同一初始噪声 |
|:---:|:---:|
| ![BF16 海港人像](../assets/harbor_2753_bf16.png) | ![混合精度海港人像](../assets/harbor_2753_adaptive.png) |

再看[雪山村庄右侧的黄车](pairs.md#alpine-9103)。整图语义余弦高达 0.9959，但车身变大、位置改变。局部写回误差、整图一致性和人对画面的偏好是三个问题。

## 在自己的电脑上复核

安装 Python 3.10 或更高版本后，在终端运行以下命令。克隆后基础复核完全离线。

```sh
git clone https://github.com/chaster987/lora-precision-lab.git
cd lora-precision-lab
python -S -m lora_precision
python -S -m lora_precision --sweep
python -S -m lora_precision.earlier
python -S -m unittest discover -s tests
```

- 默认命令从真实首步评分重新分配精度，核对六组主实验与三次追加实验的执行记录，重算耗时和误差统计。`--json` 输出机器可读报告。
- `--sweep` 在相同输入下改变每类投影的 INT8 配额，只估算局部写回误差。`earlier` 重算 MOSS、多挂、前缀计时和提示词定位的早期结果。
- 装有 PyTorch 时，可用 `python -m lora_precision.reference` 在 CPU 上创建四组新因子，实际执行量化、打分、动态选择和下一次前向。这个小实验使用合成张量。
- 用 `python -m pip install -r requirements-pixels.txt` 安装像素检查依赖，再运行 `python -m lora_precision.pixels`。它直接读取 12 张原始 PNG，重新计算全图及 36 个物体框的 RGB 误差和亮度结构相似度。装全依赖后运行 `python -m unittest discover -s tests -v` 可覆盖全部测试。

## 结果怎么读

Intel Arc B390 核显，Krea 2 Turbo 12B INT8 ConvRot，1024 × 768，Euler 六步，单路正条件。四个适配器总 rank 144。首步采样 96 个图像位置，112 组中选 56 组，只在第 2–6 步切换 LoRA 降维投影。升维和写回始终保留 BF16。

| 方案 | 平均去噪 | 同输入分块耗时 | 写回相对误差 | 全图 RGB 平均绝对差 | 全图 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 基准 | 28.68 秒 | 10.657 秒 | 0 | 0 | 1 |
| BF16 重跑 | 29.16 秒 | 10.627 秒 | 0 | 0.633 | 0.9943 |
| 权重大小 | 27.84 秒 | 10.326 秒 | 1.596% | 4.311 | 0.9378 |
| 历史校准 | 28.09 秒 | 10.357 秒 | 0.226% | 4.407 | 0.9356 |
| **首步自适应** | **27.83 秒** | **10.340 秒** | **0.243%** | **4.028** | **0.9438** |
| 降维全切 INT8 | 27.77 秒 | 10.056 秒 | 2.190% | 4.122 | 0.9397 |

同输入的分块计算节省了 2.98% 时间。六步去噪包含权重预取等待，不含启动、文本编码、解码和保存。逐图节省中位数是 0.242 秒，而两次 BF16 的耗时绝对差中位数达 1.140 秒。当前证据不足以声称稳定提速。

三条提示词各两个种子，六组中有五组的全图两项指标比其他三种切换方案更接近 BF16。框内平均 SSIM 略逊于降维全切 INT8。分块、写回和相关性只测了每个场景的首个种子。所有结论都限于这一套适配器和强度。

**复现范围**　公开仓支持独立重算统计、核验选层、运行合成实验与复算六对图像。原始 GPU 运行使用 Studio 05、模型和四个 LoRA，完整出图还需要这些外部条件。[xpu-fast-ops](https://github.com/chaster987/xpu-fast-ops#convrot-online-lora--lokr-on-intel-xpu) 提供相关的 Intel 算子和推理实现。两个仓库都没有随附模型权重。

[Windows 中文快速上手](https://github.com/chaster987/xpu-fast-ops/blob/main/docs/zh.md) · [MOSS LoKr 训练与推理](https://github.com/chaster987/xpu-fast-ops/blob/main/docs/convrot_lokr.md)
