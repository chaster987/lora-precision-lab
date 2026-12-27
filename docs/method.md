[Overview](../README.md) · [Paired renders](pairs.md) · [Earlier studies](earlier.md) · [Backend](https://github.com/chaster987/xpu-fast-ops)

# First-step allocation of LoRA precision

## Reproduction boundary

This study separates **replay of recorded evidence** from **running new operations**. Each layer of the experiment is useful on its own.

| Command from the checkout | Recomputed | Input or limit |
| --- | --- | --- |
| `python -S -m lora_precision` | 39 executed masks, six-policy aggregates, future rankings and write errors, relative accuracy of the Gram approximation | Scalar measurements recorded on Arc B390 |
| `python -S -m lora_precision --sweep` | Write error for five per-family quotas | Same sampled inputs for every quota. New quotas have no image or time measurement |
| `python -m lora_precision.reference` | Fresh CPU W8A8 projections, Gram versus direct errors, allocation and a second pass | Optional PyTorch. Four small synthetic adapters, common basis, simulated BF16 rounding |
| `python -m lora_precision.pixels` | RGB MAE and luminance SSIM for all six BF16/adaptive pairs and 36 boxes | [Pixel dependencies](../requirements-pixels.txt) and 12 unchanged PNGs |
| `python -S -m lora_precision.earlier` | Companion tables | Selected records from four separate studies |

The captured model inputs, prompts, seeds, four file digests, execution order, software versions, native extension digest and Studio module digests are in [protocol.json](../data/b390/protocol.json). The original run used Studio 05 on Windows. Recreating it requires that harness, the corresponding Krea 2 Turbo INT8 ConvRot checkpoint, its Qwen3-VL 4B INT8 text stack, VAE, LoRAs and XPU runtime. Those files, embeddings and latent tensors are outside this checkout. The [public operator reference at the time](https://github.com/chaster987/xpu-fast-ops/tree/52a2737a05907b047f296e258256498c7af113c4) is a related implementation. Its stock generation commands do not implement this experiment.

The recorded scores allow replay from the decision point. A separate direct readout checks the Gram estimate in three cases. Recomputing step-one scores **from the original activations**, re-embedding the images or remeasuring the historical wall times requires external inputs. For the other policies the repository includes scalar image metrics and PNG digests only. [Manifest](../data/SHA256SUMS) covers all CSV and JSON inputs. PNG checksums live in [runs.csv](../data/b390/runs.csv).

## Experimental protocol

Intel Arc B390 integrated GPU, 32 GB UMA, PyTorch 2.16.0+xpu. Krea 2 Turbo 12B, INT8 ConvRot backbone, 1024 × 768, Euler six steps with shift 1.15, one positive prediction without a second CFG pass. The four adapters are listed in concatenation order.

| Adapter | Gain | Rank |
| --- | ---: | ---: |
| Lumen | 0.70 | 32 |
| Meion | 0.48 | 64 |
| Retro Anime | 0.28 | 32 |
| Flat Illustration | 0.18 | 16 |

For each of three prompts and two seeds, each policy starts from the same initial noise. The original CPU generator used `torch.randn(1, 16, 96, 128, generator=torch.Generator().manual_seed(seed))`. Every policy runs a separate trajectory. Six balanced orderings cover every run position and all 30 directed adjacencies. A second BF16 pass measures run-to-run drift. The short probe was a separate follow-up on the second seed of each prompt.

### What changes

Each of 28 blocks has eight trunk projections grouped into four families. `attn` groups Q, K, V and attention gate. `wo` is the attention output. `mlp` groups gate and up. `down` is the MLP output. All file labels use **one-based** blocks. A group is one block at one family. The LoRA A path is eligible for a switch even when its host projection is an MLP up-projection.

Step one runs BF16 LoRA throughout. At each group a shadow projection samples the same 96 unpadded image rows from 3,072 positions, after the text prefix. The positions came from `torch.randperm(3072, generator=torch.Generator().manual_seed(92))[:96]`. The shadow result is discarded after scoring. At the end of the step, choose the 14 smallest scores in **each** family. Ties go to lower block numbers. Keep the mask for steps 2–6, giving 280 low-precision group calls per mixed run. Counts constrain the budget, while different matrix sizes still have different costs.

| Arm | Decision for steps 2–6 |
| --- | --- |
| `bf16`, `repeat` | Keep all LoRA projections BF16 |
| `weight` | Rank by the sum of squared Frobenius norms of merged adapter updates in each group |
| `prior` | Rank by summed squared writeback error over six steps of a previous seaside calibration with this same adapter stack |
| `adaptive` | Rank by step-one error energy for this input |
| `int8` | Switch all 112 groups |
| `short` | Freeze the unanimous decisions of the first three cases and rescore only ten disputed groups |

The quantized path shares the backbone's rotated INT8 activation codes and row scales. A uses the same normalized 256-wide Hadamard groups, then symmetric row quantization. The oneDNN W8A8 product returns BF16. The B projection and writeback remain BF16. No base weight is merged or modified by this selection.

## Why score after B?

For each output projection let $H_{16}$ and $H_8$ be the reference and dequantized candidate low-rank results at the same sampled positions. Pack the four adapters along the rank dimension. $B$ includes their gains and, for output projections, the first-step residual gate. Write $D=H_8-H_{16}$ and precompute $G=B^\top B$.

$$
E=\lVert D B^\top\rVert_F^2
 = \operatorname{tr}(D G D^\top)
 = \sum_{i,j} (D G)_{ij} D_{ij}.
$$

Sum these energies over the distinct output matrices in a group. Concatenating before forming $G$ retains off-diagonal terms between adapters writing to the same output. Two opposite updates can cancel. Adding two independent squared errors misses that cancellation. Refresh $G$ when the adapters, gains, basis or first-step gates change.

```python
import torch
from lora_precision.reference import gram, energy

# Two adapters contribute opposite signs to the same output.
b = torch.tensor([[1., -1.]])
h16, h8 = torch.zeros(2, 2), torch.ones(2, 2)
assert energy(h16, h8, gram(b)).item() == 0
assert energy(h16, h8, gram(b.abs())).item() == 8
```

For a backend integration, concatenate each adapter's A result in the same order as B columns. Compute `energy(h16, h8, gram(b))` per output, sum within each group, collect the device scalars together, then pass the grid to [`choose`](../lora_precision/policy.py). Cache the per-output Gram matrices outside the timed denoising loop.

### Independent checks

- [Controls](../data/b390/controls.csv) cover blocks 1, 7, 14, 20 and 28. Eight projections in two modes give 80 nonzero updates. Comparing the isolated LoRA delta to a direct calculation required relative error below 0.00001. A deliberately disabled adapter had to fail that check. Twenty samples also compare the shadow GEMM with full-row output.
- [Audit](../data/b390/audit.csv) has 2,016 rows. For the first three cases, the direct step-one product and the Gram shortcut choose identical masks across 336 scores. Maximum relative discrepancy is below 0.0000024. These scores estimate error **before** the final BF16 add.
- For steps 2–6 only, `error_write` measures squared differences between actual candidate and reference writes on matched rows. `delta16` measures squared BF16 LoRA update energy. For each case sum `error_write` over switched groups, divide by the sum of `delta16` over **all** groups, take the square root and multiply by 100. Report the mean of three percentages. This local quantity cannot bound the final latent or a perceived quality loss.
- For each case and family, rank 28 blocks by future summed `error_write`. Compare these ranks against the step-one or static scores using Spearman correlation and overlap with the 14 lowest-error blocks. Each of 3 × 4 lists contributes equally. All recorded lists are tie-free.

## Timing and fidelity

[Six-step timing](../data/b390/steps.csv) starts at the image projection and ends after the synchronized final Euler update. It includes the probe, route choice and visible prefetch waits. Five blocks stay resident and 23 are prefetched. Warmup used a probed BF16 step and an INT8 path at two context lengths. Setup, text encoding, initial noise, VAE and image writes are outside the interval. Wait time is already included. The `decision_ms` column covers collection and sorting only.

[Matched time](../data/b390/matched.csv) uses 3 × 6 × 28 × 6 = 3,024 block calls. All arms receive the same incoming state, only BF16 output propagates, run order rotates, and calls are synchronized. This includes the adaptive probe, excludes loading, cloning inputs, the external audit, endpoint projections and Euler updates. Average extra cost at step one was 11.0 ms and steps 2–6 saved 328.1 ms, a net saving of 317.1 ms across the blocks. The 2.98% figure averages the three paired percentages.

The [short probe](../data/b390/probe_times.csv) reused 51 always-low and 51 always-high groups from the first seed per prompt. The remaining ten decisions recovered 54, 54 and 55 of 56 choices on the second seeds. Matched first-step savings were +2.01, −14.16 and +19.44 ms. Prompt identities were shared. Large apparent serial improvements coincided with lower weight waits.

RGB MAE averages absolute channel differences at native resolution. SSIM uses luma weights (0.299, 0.587, 0.114), valid 11 × 11 Gaussian windows with sigma 1.5, and constants (0.01 × 255)² and (0.03 × 255)². The six [boxes per image](../data/b390/boxes.json) came from an earlier same-prompt and seed study. Coordinates are half-open `[x0,y0,x1,y1]`. They can overlap. No alignment or resizing is performed. Whole-image cosine was recorded with EmbeddingGemma 2, BF16, 768 dimensions. The [region measurements](../data/b390/regions.csv) show why high cosine can coexist with a visibly changed object.

The sample covers one adapter mix and one machine. The first seed per prompt supplies the matched audit. Additional seeds are correlated observations on the same prompts. The high calibration correlation makes cross-stack testing an important next experiment.
