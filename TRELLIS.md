# Finding missing tray dividers

A tray can have every pin in place and still be defective. A thin wall between two pins may be missing. Counting pins alone misses that problem.

The detector searches good photos for recurring positions. Only pushpins qualified among the five products. It found 15 positions and examined 22 strips between neighbours. It suppresses vivid colours so the pins interfere less with alignment. It aligns the remaining scene to a median image, allowing translation, rotation and uniform scaling. It learns to distinguish a divider from nearby strips and sets alarm thresholds using good validation photos. A detected gap replaces the previous outline. Other photos retain their predictions.

| Alignment or scoring method | Mean logical Dice on pushpins in both runs |
|---|---:|
| Fixed positions | 87.31% |
| Translation | 88.61% |
| Full alignment and brightness contrast | 89.12% |
| Full alignment and neural scoring | 89.12% |

All four methods recovered the complete misses. Full alignment improved the outlines. The simpler contrast check matched neural scoring on this benchmark, so the results do not establish a benefit from the neural scorer.

Both runs identified all 13 affected trays. Complete logical misses fell from three and seven to zero out of 91. Physical predictions and good-photo alarms stayed unchanged across all five products. The check prioritizes missing dividers and could obscure a simultaneous defect. Test errors motivated this experiment, so it still needs blind evaluation.

Run `python -m normal_parts.trellis_results` to compare saved counts and `python -m normal_parts.five_product_audit` for the full audit. To refit, run `python -m normal_parts.trellis_check PRODUCT_ROOT OUTPUT_DIR` once per product with a shared output directory, then run `python -m normal_parts.trellis_results OUTPUT_DIR` to rebuild the archive.
