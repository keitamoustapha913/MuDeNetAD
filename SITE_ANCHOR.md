# Does a small part move with its surroundings?

After the [balance experiment](SITE_BALANCE.md), nine of the 18 complete logical misses on bottles were in examples 036 through 050. These 15 photos show a shifted or missing icon. A correct fruit can still be misplaced within its label. An absolute position check can mistake ordinary movement of the entire label for a defect.

## Learning a reference frame

We apply the same procedure to all five collections. As in the [local variant experiment](SITE_FOCUS.md), cluster the normal photos by color and search for a window where grayscale detail predicts the group. Require more than one group and at least 90% correct internal predictions. Only bottles qualified. No product name or supplied label coordinates enter the decision.

For each group, align normal detail crops to a representative sample and take a median template. Recenter it using the median displacement across training images. Find a compact connected area of strong local contrast near the center, then align a wider view using that area. The wider template captures surrounding edges. In the first attempt a strong label border was sometimes selected as the detail. After recentering, including more surrounding print and searching across groups, we reduced the largest disagreement on 54 good validation photos from 31 to 1.41 cells on a 288 by 288 grid.

For each query, find the best matching detail across all groups, then independently align that group's surrounding template while excluding the detail and a margin. The distance between these two positions measures displacement. We require agreement between color and detail groups on all good validation photos. A query must have a familiar surrounding match and exceed twice the largest normal displacement. A confident match to a different group is left to the earlier variant check.

When detail correlation falls below three quarters of its validation minimum, use only the expected position and the color group's shape. Otherwise outline both positions. Replacing an existing prediction requires surrounding correlation at or above the fifth validation percentile. Using only the minimum also replaced one useful damage outline, reducing bottle structural Dice to 53.00% / 56.32%.

This stage uses kernel ridge regression, template matching and engineered thresholds. It learns where to look from normal samples. The matching procedure and choice of thresholds remain hand designed. Experiments used benchmark feedback and are retrospective.

## Results

The diagnostic subset had 6.23% / 6.17% pooled Dice before this check. Outlining only the expected location reached 69.79%. Combining both locations reached 72.85% with the raw contrast regions and 77.98% after filling their convex hulls. All 15 predictions now overlap the annotation. This subset was chosen during failure analysis.

| Bottle measure | Previous | Combined locations |
|---|---:|---:|
| Logical Dice (%) | 70.06 / 70.21 | 72.17 / 72.28 |
| Mean logical Dice per photo (%) | 61.23 / 60.86 | 69.02 / 68.65 |
| Complete logical misses | 18 / 18 | 9 / 9 |
| Structural Dice (%) | 53.47 / 56.78 | 53.87 / 57.16 |
| Complete structural misses | 47 / 41 | 44 / 38 |
| Combined Dice (%) | 67.79 / 68.35 | 69.59 / 70.12 |

Pairs give earlier detector starts 42 and 7. Both use the same deterministic templates. Across all five collections logical Dice reached 80.75% / 80.57%, structural Dice 54.93% / 56.35%, and combined Dice 78.20% / 78.23%. Good-photo alarms stayed at 21 / 23. The four other collections retained their masks. The stronger standalone detector is unchanged.

## Reproduction

Run `python -m normal_parts.site_anchor_check` with the five product directories as arguments, then `python -m normal_parts.site_anchor_results`. The selected comparison uses the union and a replacement quantile of 0.05. A separate live refit of `normal_parts.site_anchor.inspect` on all 330 bottle queries reproduced the 18 proposed masks' area and overlap counts for start 42. The check used placeholders for earlier masks that preserved whether they were occupied and verified that all unchanged masks passed through.
