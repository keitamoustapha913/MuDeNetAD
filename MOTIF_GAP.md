# Inspect the remaining part before rejecting a weak match

Both [symmetry inspectors](TURN_SUPPORT.md) missed the same nine damaged bags. Practicing with [displaced fragments](DISPLACED_FRAGMENT.md) failed to recover them. On photo 032 the repeated-pattern search had actually located the remaining half of a part, but ranked it fifth. Normal bags usually have four instances. Restricting inspection to the first four discarded the damaged part.

We learned a reference from 1,440 aligned patches in 360 good photos. We keep one extra candidate until we can align each patch to the reference and rank it by normalized correlation. At each position we estimate the fifth percentile of brightness and of local detail across the aligned examples. We group connected pixels falling below a reference level and sum their relative deficits. Multiplying by the match correlation reduces the influence of unrelated shapes. We require a score above the maxima on both training and validation photos.

The check only fills empty warnings on the mobile inventory route. We prefer a brightness gap and otherwise use a detail gap. The alignment, scoring and decision rules are hand-designed. The reference and score limits come from good photos. Benchmark outcomes informed our choices.

## Checks

With validation calibration and the sum of all brightness deficits, re-ranking recovered 635 of 654 pixels on 032. Keeping just the original four candidates missed it. Both variants also flagged good photo 092. Grouping connected brightness deficits removed this false alarm. Grouping detail deficits with validation calibration alone introduced four false alarms at start 42. Requiring the training limit as well avoided those warnings and recovered a second damaged bag.

| Damaged bag | Annotated pixels | Predicted pixels | Correct pixels |
|---|---:|---:|---:|
| 017 | 697 | 509 | 278 |
| 032 | 654 | 754 | 635 |

Those two photographs were the only changes at both starts. Structural Dice rose from 78.96% to 79.25% and from 81.12% to 81.38%. Mean per damaged image rose from 67.94% to 69.61% and from 71.38% to 73.04%. Complete misses fell from 13 to 11 and from nine to seven. The two fits share a deterministic reference check and the same benchmark images. They supply limited evidence of generalization.

## Reproduction

Run the following with the screw-bag root, the two packed symmetry predictions and an empty output directory. We refit the reference, verified calibration and compared the predicted, annotated and correctly located pixel counts on 682 evaluations. The prior stages used saved masks. A new complete fit is available with `python -m normal_parts.warning_cache ROOT SEED OUTPUT.bin.xz --motif-gap`.

```sh
python -m normal_parts.spare_motif_check ROOT TURN_CACHE normal_parts_spare_motif.json.xz
python -m normal_parts.spare_motif_check ROOT TURN_CACHE normal_parts_motif_gap.json.xz --connected
python -m normal_parts.motif_progress --refit ROOT TURN_CACHE OUTPUT
python -m unittest tests.test_motif_gap
```

The first two commands create new archives and require unused output paths. For a count-only replay of the checked-in archives, run `python -m normal_parts.motif_progress`.
