[Overview](../README.md) · [Main study](method.md) · [Recorded observations](../data/earlier)

# How the experiment evolved

Run `python -S -m lora_precision.earlier` from the repository root to recompute the numbers below from the selected per-case observations. These are separate experiments, with different controls and measurement boundaries. They share an Intel Arc B390 workstation.

## 1. MOSS showed why a BF16 control matters

The [MOSS pilot](../data/earlier/moss_rollouts.csv) used MOSS-Image 5B SFT INT8 ConvRot with a rank-128 DMD adapter at 0.7, 1024 × 1024, eight steps, shift 5, CFG 1. The A projection stayed fixed. The candidate quantized the low-rank activation and **B** together. A sticky-note prompt supplied calibration. A poster and an illustration were held out.

| Relative final latent difference | Poster | Illustration |
| --- | ---: | ---: |
| Original operation repeated | 0% | 0% |
| BF16 multiplication and addition split | 32.99% | 45.48% |
| Half of each projection family switched using calibration | 34.05% | 44.24% |
| All candidate B projections switched | 34.17% | 45.65% |

[Splitting the BF16 operation](../data/earlier/moss_controls.csv) alone caused substantial divergence. That observation motivated keeping the B projection and writeback path fixed in the later Krea study. This pilot measured latent trajectories only. It did not measure visual quality or speed.

## 2. Four adapters can share work

On Krea 2, four adapters with ranks 32 + 64 + 32 + 16 were packed for a single writeback. The [microbenchmark](../data/earlier/branches.csv) uses step three of a seaside example, block index 13 (zero-based), 3,149 tokens. Activations and weights were ready. After warmup we timed the projection, gating and update at each of four sites, summed the four times within a round and took the median across 12 rounds.

| Adapters | Separate BF16 | Packed BF16 | Packed, sharing INT8 input |
| ---: | ---: | ---: | ---: |
| 1 | 10.45 ms | 10.54 ms | 9.20 ms |
| 2 | 19.58 ms | 10.41 ms | 9.30 ms |
| 4 | 38.27 ms | 12.07 ms | 9.81 ms |

[Four-adapter tensor storage](../data/earlier/storage.csv) was 2,279.77 MiB in Studio, 998.14 MiB in a fixed compact layout and 1,507.21 MiB in an editable layout including its CPU cache. The median Lumen strength edit fell from 47.45 to 19.37 ms across the last six of eight toggles between 0.70 and 0.85. These are adapter-only measurements. They exclude base weights and file replacement.

## 3. An early decision can miss late evidence

On four fixed inputs, each measured three times, a [12-block prefix with six blocks resident](../data/earlier/prefix.csv) took a median 903.94 ms. It agreed with a 14-block decision in 6 of 12 runs. The 14-block prefix took 1,082.94 ms with seven resident blocks and 1,159.21 ms with five. This includes visible prefetch waits, synchronization and selection, excluding setup, text encoding, remaining blocks, later denoising and decoding. The main study observes all 28 blocks on step one.

## 4. Locating a word and predicting an edit are different tasks

The [localization observations](../data/earlier/objects.csv) use three prompts, two seeds each, six manually marked object boxes per image. For each target, rank six boxes by mean response percentile within the box. A separate reverse lookup chooses among eight edits for a fixed box. Subtracting the common log response of the other edits reduces the influence of regions that change for many words.

| Signal | Correct box / 36 | Correct reverse lookup / 36 |
| --- | ---: | ---: |
| Final RGB difference, raw | 16 | 22 |
| Final RGB difference, adjusted | 20 | 21 |
| Step 1 change, adjusted | 29 | 28 |
| Step 3 with image state held fixed, adjusted | 35 | 36 |
| Original step 3 attention, adjusted | 36 | 35 |
| Original step 3 gated output projection, adjusted | 36 | 36 |

For the last row we sampled one query in each of 16 × 12 cells at blocks 1, 4, …, 28. For token probability $p$, value $V$ and attention output $O$, removing the token and renormalizing gives a local difference $p(V-O)/(1-p)$. We propagated this through the sigmoid gate, the actual output projection including the LoRA increment and the residual gate with a fixed linear approximation. This estimates sensitivity at that readout. It cannot capture later image re-composition.

The [edit test](../data/earlier/scores.csv) compares the top 24 of 192 cells against the final change. The predictor and target use disjoint control edits. Across 48 edits, the original step-three projected signal shared 6.14 cells with the matched edit and 2.21 with a mismatched edit. The first-step edited prediction shared 7.73 versus 2.50. The latter requires the alternative prompt.

All 36 boxes belong to just six images, and each scene has a familiar layout. Choosing among predefined boxes is easier than finding a new object in arbitrary images. The main precision policy uses no text localization or pixel labels. Testing whether these signals can protect specific objects remains open.
