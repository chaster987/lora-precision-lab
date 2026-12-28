# LoRA Precision Lab

**Which LoRA projections can run in INT8 after the first denoising step?**

[中文](docs/zh.md) · [Method](docs/method.md) · [Six image pairs](docs/pairs.md) · [Earlier studies](docs/earlier.md) · [Intel XPU backend](https://github.com/chaster987/xpu-fast-ops#convrot-online-lora--lokr-on-intel-xpu) · [Windows setup](https://github.com/chaster987/xpu-fast-ops#quick-start)

We measured four simultaneous LoRAs on Krea 2 Turbo 12B. Using 96 image tokens from step one, a simple rule chose 56 of 112 projection groups for INT8. It recovered **12.5 of the 14 lowest-error groups** on average per projection family over the next five steps. A weight-only rule recovered 8.5. A prior calibration with the same adapters recovered **13.58**.

| BF16 LoRA · seed 9103 | First-step allocation · same initial noise |
|:---:|:---:|
| [![Village, railway bridge and a small yellow car](assets/alpine_9103_bf16.png)](assets/alpine_9103_bf16.png) | [![Similar village with a larger yellow car near the right edge](assets/alpine_9103_adaptive.png)](assets/alpine_9103_adaptive.png) |

**Look at the car.** Whole-image embedding cosine is 0.9959, yet the car changes size and position. Its box has an RGB mean absolute error of 50.55 on a 0–255 scale. The image average is 6.97. [Inspect the other five pairs](docs/pairs.md).

## Reproduce the tables

Clone and run with Python 3.10 or later. The first three commands after changing directory work offline with the standard library. No weights, accelerator, access tokens or engine checkout are required.

```sh
git clone https://github.com/chaster987/lora-precision-lab.git
cd lora-precision-lab
python -S -m lora_precision
python -S -m lora_precision --sweep
python -S -m unittest discover -s tests
```

The replay rebuilds the decisions from [scores](data/b390/scores.csv), checks the executed masks and computes the tables from per-run, per-block and per-site measurements. `--sweep` varies the quota on fixed inputs. `--json` prints machine-readable results. For the earlier MOSS, packing, prefix and localization experiments, run `python -S -m lora_precision.earlier`.

| Independent check | What runs on your machine |
| --- | --- |
| [CPU reference](lora_precision/reference.py) | With PyTorch installed, run `python -m lora_precision.reference` to quantize fresh synthetic inputs, check the Gram identity and switch precision on a second pass. |
| [Pixel audit](lora_precision/pixels.py) | `python -m pip install -r requirements-pixels.txt` followed by `python -m lora_precision.pixels` recomputes MAE and SSIM from 12 original PNGs, including 36 object boxes. |
| [Full tests](tests) | With both optional dependencies installed, run `python -m unittest discover -s tests -v`. [CI runs the offline and CPU paths](https://github.com/chaster987/lora-precision-lab/actions/workflows/replay.yml). |

The original GPU timings and step-one scores come from a Windows Studio 05 research harness. Replaying them does **not** regenerate Krea images or measure your GPU. [Inputs, checksums and reproduction boundaries](docs/method.md#reproduction-boundary) explain exactly what is included.

## What changed on Arc B390?

Krea 2 Turbo 12B INT8 ConvRot · 1024 × 768 · Euler 6 · one positive pass · rank 144 across four adapters. All policies start at BF16 for the LoRA branch. Only the **down-projection** can switch to W8A8 in steps 2–6. The up-projection and writeback stay BF16.

| Policy | Denoise ↓ | Matched blocks ↓ | Local write error ↓ | RGB MAE ↓ | SSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 reference | 28.68 s | 10.657 s | 0 | 0 | 1 |
| BF16 repeat | 29.16 s | 10.627 s | 0 | 0.633 | 0.9943 |
| Weight magnitude | 27.84 s | 10.326 s | 1.596% | 4.311 | 0.9378 |
| Prior calibration | 28.09 s | 10.357 s | **0.226%** | 4.407 | 0.9356 |
| **First-step scores** | **27.83 s** | **10.340 s** | **0.243%** | **4.028** | **0.9438** |
| All 112 groups | 27.77 s | 10.056 s | 2.190% | 4.122 | 0.9397 |

- **Speed.** Matched block time fell 2.98% versus BF16. The median paired denoising saving was 242 ms, smaller than the 1,140 ms median absolute gap between BF16 repeats. Weight waits averaged 16.16 s for the adaptive policy. A reliable end-to-end speedup remains unproven.
- **Fidelity.** First-step scores beat all three switching alternatives on both whole-image metrics for five of six pairs. [Café 6419](docs/pairs.md#cafe-6419) is the exception. Mean object-box SSIM was slightly lower than switching all groups (0.8914 vs 0.8950).
- **Scope.** Denoising and image means use three prompts × two seeds. Matched block times, local write errors and ranking use the first seed of each prompt with identical incoming states. Times exclude startup, text encoding and VAE. There was no human quality rating.

## Use the allocator

```python
from lora_precision import choose

scores = {(1, "qkv"): 0.8, (2, "qkv"): 0.2, (1, "out"): 0.4, (2, "out"): 1.2}
low_precision = choose(scores, per_site=1, blocks=2, sites=("qkv", "out"))
assert low_precision == {(2, "qkv"), (1, "out")}
```

Use [`gram` and `energy`](lora_precision/reference.py) to score sampled projections. The [method](docs/method.md) explains why summing each adapter’s error separately can give a different answer.

For native ConvRot, SYCL kernels and ComfyUI integration, see [**xpu-fast-ops**](https://github.com/chaster987/xpu-fast-ops). This repository keeps the research policy independent of its execution backend.

[Apache-2.0](LICENSE) applies to the code. No model or LoRA weights are distributed.
