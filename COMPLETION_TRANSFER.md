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
