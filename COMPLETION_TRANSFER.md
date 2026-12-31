# Can the network follow real damage from a correct starting region?

This [diagnostic](completion_transfer.py) deliberately reveals part of the annotation. It isolates the ability to complete an outline from the ability to detect a defect. Its scores cannot be used to claim a localization target. We repeat the [normal-only training procedure](COMPLETION_NET.md) before loading any real annotations.

For each of 432 damaged photographs we supply four starting masks.

- **Core** keeps half of the pixels furthest from the boundary. A fixed shuffle breaks distance ties.
- **First** keeps the first half of the annotated pixels along the longer axis of the bounding box.
- **Last** keeps the complementary half.
- **Intact** supplies the complete annotation to measure unnecessary expansion.

Each mask stays fixed while we compare the original photo with a healthy validation photo of the same product at the same coordinates. The healthy image provides a control for growth driven by the prompt and surrounding normal structure. A difference between photos can also reflect unrelated variation in position or appearance.

Use the ordered [product directories](LIVE_INVENTORY.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m completion_transfer "$seed" "${roots[@]}"
done | cmp - completion_transfer_results.txt
python -B -m unittest tests.test_completion_net tests.test_completion_control tests.test_completion_transfer tests.test_physical_headroom
```

Each entry in the [measurements](completion_transfer_results.txt) gives mean per-photo Dice for the supplied mask, dilation, network at 0.5, network at 0.9 and network at 0.5 on a healthy photo. The following three counts show gains and losses at 0.5 on the original image, then the number of cases where dilation changed Dice. Skipped masks remain in all means.

## Results on real shapes

Each pair lists seeds 42 and 7. These means weight the 432 photographs equally.

| Starting region | Supplied | Dilation | Network at 0.5 | Same prompt on healthy image at 0.5 |
|---|---:|---:|---:|---:|
| Core | 66.62 | 82.61 | 73.08 / 74.66 | 68.92 / 73.58 |
| First | 66.62 | 63.62 | 68.14 / 68.43 | 60.04 / 62.37 |
| Last | 66.72 | 63.89 | 68.36 / 66.71 | 62.12 / 61.45 |
| Intact | 100 | 83.73 | 86.48 / 86.57 | 76.14 / 79.19 |

The model often expands a correct outline. It worsened 310 and 335 intact masks at the 0.5 threshold. Raising the threshold to 0.9 preserved all intact masks at seed 7 but also removed every gain in mean Dice for that seed. Simple dilation won on the core task and hurt on both directional cuts. The [synthetic gains](COMPLETION_NET.md) overstate the improvement on real directional cuts.

The seed 7 model scored 73.58 on core prompts even when the network saw a healthy image. The shape of the supplied region alone can make growth useful in this test. The next comparison supplies the same prompt on the original healthy crop during training, with no extension as the desired answer.

## Pairing simulated defects with their healthy originals

For every painted training crop we add an unmodified copy with the same prompt. On this copy the target outside the prompt is always zero. The [training code](completion_net.py) preserves the same positive draws, initialization and optimizer step count. Doubling the batch changes the balance between extension and restraint. No real annotations enter training.

The [paired measurements](completion_paired_results.txt) below use the original 0.5 cutoff on the same 432 cases. Each pair shows seeds 42 and 7.

| Starting region | Earlier network | Paired training | Paired training on a healthy photo |
|---|---:|---:|---:|
| Core | 73.08 / 74.66 | 69.06 / 69.46 | 67.14 / 67.08 |
| First | 68.14 / 68.43 | 68.09 / 67.96 | 66.16 / 66.03 |
| Last | 68.36 / 66.71 | 68.07 / 68.07 | 66.59 / 66.29 |
| Intact | 86.48 / 86.57 | 98.65 / 98.24 | 97.99 / 97.84 |

Incorrect expansion of intact masks fell from 310 to 87 cases and from 335 to 113. Core completion lost 4.02 and 5.19 percentage points. The directional results stayed above the supplied baseline but showed no consistent advantage over the earlier network. The paired model learned to grow less readily. Whether that tradeoff helps automatic inspection depends on how often the initial warning is already correct. A real inspection must also account for inaccurate starting pixels and logical warnings.

```bash
for seed in 42 7; do
  python -B -m completion_paired "$seed" "${roots[@]}"
done | cmp - completion_paired_results.txt
python3 -B -m completion_pair_audit
python3 -B -m unittest tests.test_completion_pair_audit
```

The [audit](completion_pair_audit.py) recomputes weighted means and counts from product summaries and checks that the starting and dilation scores match. To compare the paired model on actual predictions, pass `--healthy-pairs` to the [archive evaluation](COMPLETION_NET.md#reproduction).

## Comparing the same prompt on seven healthy photographs

A fixed threshold can allow growth even when a healthy photograph gives a similar response. The [reference experiment](completion_reference.py) keeps the original network and evaluates the same prompt at the same coordinates on seven evenly spaced validation photographs. A proposed pixel must exceed both 0.5 and the median or maximum of those seven responses at that location. We then keep only additions connected to the supplied region. This assumes corresponding locations have comparable surroundings, which can fail when parts move.

The [results](completion_reference_results.txt) list the supplied score, original network, median and maximum, followed by gain and loss counts for the three network treatments. Both fits reproduced the original prompt and network means in each collection to five decimals. Each pair below gives seed 42 followed by seed 7.

| Starting region | Original at 0.5 | Median | Maximum |
|---|---:|---:|---:|
| Core | 73.08 / 74.66 | 72.34 / 72.78 | 70.14 / 69.83 |
| First | 68.14 / 68.43 | 68.57 / 68.63 | 68.73 / 67.87 |
| Last | 68.36 / 66.71 | 68.72 / 67.32 | 68.78 / 67.13 |
| Intact | 86.48 / 86.57 | 89.45 / 89.11 | 94.80 / 93.98 |

The median improved all four directional means and reduced the number of directional regressions against the supplied masks. It lost 0.74 and 1.88 points on core prompts. The maximum protected intact masks better but still worsened 237 and 273. Paired training preserved intact outlines more often. This evidence does not justify adding a universal expansion step to inspection.

```bash
for seed in 42 7; do
  python -B -m completion_reference "$seed" "${roots[@]}"
done | cmp - completion_reference_results.txt
python -B -m unittest tests.test_completion_reference tests.test_completion_compare
```

The [automatic comparison](completion_compare.py) uses verified archives from the [original inspector](COMPLETION_NET.md#reproduction). It measures the original warnings, dilation, both fixed thresholds, both healthy references and paired training on the same images. Each output row includes the collection, seed, number of warnings changed by any method, and per-method pooled and mean Dice with counts of losses and gains by split. Empty predictions stay empty.

```bash
python -B -m completion_compare 42 "${roots[@]}" --archives .artifacts/five/completion-42-{4,1}.xz
```
