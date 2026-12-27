[Overview](../README.md) · [Method](method.md) · [Measurements](../data/b390/regions.csv) · [Prompts and seeds](../data/b390/protocol.json)

# Six paired renders

Click any image for the original 1024 × 768 PNG. Each row starts from identical noise, with the same four LoRAs and six Euler steps. Values are RGB MAE in 0–255 units and luminance SSIM relative to the first BF16 run. The local values refer to [fixed boxes](../data/b390/boxes.json) and include any movement.

## Harbor 2753

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![harbor 2753 reference](../assets/harbor_2753_bf16.png)](../assets/harbor_2753_bf16.png) | [![harbor 2753 adaptive](../assets/harbor_2753_adaptive.png)](../assets/harbor_2753_adaptive.png) |

**MAE 2.5890 · SSIM 0.96496**

Eyes 3.82, hat 2.82. The highest image cosine in these six pairs is 0.9990.

## Harbor 8209

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![harbor 8209 reference](../assets/harbor_8209_bf16.png)](../assets/harbor_8209_bf16.png) | [![harbor 8209 adaptive](../assets/harbor_8209_adaptive.png)](../assets/harbor_8209_adaptive.png) |

**MAE 2.9404 · SSIM 0.96046**

Coat 4.41, umbrella 1.34. Compare the highlights with the first harbor seed.

## Cafe 3721

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![cafe 3721 reference](../assets/cafe_3721_bf16.png)](../assets/cafe_3721_bf16.png) | [![cafe 3721 adaptive](../assets/cafe_3721_adaptive.png)](../assets/cafe_3721_adaptive.png) |

**MAE 2.5308 · SSIM 0.97255**

Cat 6.95, fruit 1.45. This pair has the smallest full-image error.

## Cafe 6419

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![cafe 6419 reference](../assets/cafe_6419_bf16.png)](../assets/cafe_6419_bf16.png) | [![cafe 6419 adaptive](../assets/cafe_6419_adaptive.png)](../assets/cafe_6419_adaptive.png) |

**MAE 5.0141 · SSIM 0.93159**

Cat 18.27, cup 6.34. This is the one case where adaptive routing fails to outperform all three switching alternatives on both full-image metrics.

## Alpine 4931

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![alpine 4931 reference](../assets/alpine_4931_bf16.png)](../assets/alpine_4931_bf16.png) | [![alpine 4931 adaptive](../assets/alpine_4931_adaptive.png)](../assets/alpine_4931_adaptive.png) |

**MAE 4.1216 · SSIM 0.94039**

Train 7.09, car 5.16. Compare the car with the next seed.

## Alpine 9103

| BF16 LoRA | First-step allocation |
|:---:|:---:|
| [![alpine 9103 reference](../assets/alpine_9103_bf16.png)](../assets/alpine_9103_bf16.png) | [![alpine 9103 adaptive](../assets/alpine_9103_adaptive.png)](../assets/alpine_9103_adaptive.png) |

**MAE 6.9748 · SSIM 0.89276**

Car 50.55, rabbit 21.27. The car box has SSIM 0.1811 despite a full-image cosine of 0.9959.

Run `python -m lora_precision.pixels` with the [pixel dependencies](../requirements-pixels.txt) to recalculate every pair.
