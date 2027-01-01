# Which of two objects should be highlighted?

The [excess component network](CONTEXT_PAIRS.md) finds cells with multiple objects. If the cell contains two ordinary copies, either one might be extra. In a different case a foreign item sits beside an intact component. Highlighting both then wastes pixels on the healthy object. For example, the original warning on pushpin photo 046 covered 1,908 pixels and overlapped 771 of the 772 annotated pixels. The remaining 1,137 predicted pixels were outside the defect.

## Training from intact cells

We trained a small convolutional network on pairs of healthy cells. Two intact copies receive an empty foreign-material target. In a second set of mixtures, the donor contributes just its high-contrast portion. That portion becomes the target. We tested four ways of constructing the learning problem.

- Plain uses the cropped donor at its original position.
- Stretch moves, rotates and scales the cropped donor.
- Binary applies the same transformations and shows the network only the thresholded silhouette.
- Oval uses a randomly oriented ellipse with area taken from the donor, again using silhouettes. This synthetic shape is a modeling assumption.

The network can only trim existing excess warnings. We retain the original mask if the highest foreground score falls below the selected threshold. Otherwise we keep foreground pixels scoring above 0.5 and apply the existing one-pixel expansion. Vacancies still take precedence. We evaluated three thresholds on the same development set after examining failure examples. All fitting uses normal photographs. These measurements do not establish blind generalization.

## Which training signal helped?

These comparisons use the [standalone inspector](CONTEXT_TAIL.md) on 310 pushpin photographs, without the separate bend review. Each pair reports seeds 42 and 7. A peak threshold of 0.75 shows how changing the training signal affects the outcome.

| Training | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|
| Original | 93.39 / 93.39% | 52.60 / 51.72% | 92.81 / 92.80% |
| Plain | 92.92 / 93.03% | 52.60 / 48.72% | 92.34 / 92.43% |
| Stretch | 91.95 / 91.96% | 51.46 / 52.76% | 91.41 / 91.46% |
| Binary | 92.04 / 91.96% | 50.75 / 51.83% | 91.48 / 91.45% |
| Oval | 92.53 / 92.67% | 57.90 / 57.39% | 92.09 / 92.23% |

Changing only the input representation did little for localization. Changing the synthetic object shape improved physical overlap in both fits. On photo 046, stretch at 0.75 removed the entire correct overlap at both seeds. Oval at 0.9 retained 765 and 771 correct pixels while reducing the total highlighted area to 1,252 and 972 pixels. But trimming warnings across multiple cells also removed correctly highlighted normal-looking copies on logical anomalies.

## Restricting replacements

After inspecting errors we tested an engineered safeguard. The counter must flag just one cell and the proposed outline must retain between one third and two thirds of the original predicted pixels. This check uses only predicted areas and the count of flagged cells. The evaluation replays the saved per-photo pixel counts after independently refitting the counter and matching every original warning. All three peak thresholds gave the same aggregate figures after this check.

| Seed | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per photo |
|---|---:|---:|---:|---:|
| 42 | 93.386% | 57.454% | 92.925% | 31.140% |
| 7 | 93.367% | 57.386% | 92.919% | 29.046% |

Overlap counts stayed at 78 of 91 logical cases and 35 or 33 of 81 damaged cases. All 138 healthy photos stayed clear. The change improves outlines on previously detected damage. It cannot find a missed defect. Logical Dice fell by 0.019 percentage points at seed 7. These are experimental counts, separate from the default inspector and the five-product hybrid benchmark.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/five/pushpins
python -B -m context_unmix_check "$root" stretch | cmp - context_unmix_results.txt
for mode in plain binary oval
do
    python -B -m context_unmix_check "$root" "$mode" | cmp - "context_unmix_$mode.txt"
done
python -B -m context_unmix_audit
python -B -m context_unmix_balance "$root"
python -B -m unittest tests.test_context_unmix tests.test_context_pairs tests.test_context_cells tests.test_context_tail tests.test_context_completion tests.test_context_bend
```
