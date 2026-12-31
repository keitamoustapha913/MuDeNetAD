# Learning where to inspect a surface

Eight of the nine remaining breakfast-box structural misses at both seeds show fruit damage. Before deciding that a patch contains damage, the existing mark detector chooses where to look. Its search for a trough in the difference between two color channels placed a center on only four of these eight defects among 24 proposals. None of its first twelve centers touched the annotation in any of the eight photos.

Brightness changes can cancel in a color difference. A second search on grayscale images brought the union to six of eight, using up to 48 candidates. A neural network now ranks the patches in this experimental search. The production decision remains unchanged.

## Learning from normal images

On each healthy training photo we draw a curved mark once and make two versions. One paints the stroke gray. The other darkens the existing surface by up to half. Both have blurred edges. We run both searches on the edited images and label a patch positive if its center lies inside the synthetic stroke. This gives the network examples of other places the search actually prefers, including natural seams. We train a small convolutional classifier on the resulting 33 by 21 patches, oversampling positive centers and reflecting the patches.

For the comparison we keep the first 1, 5, 12 or 24 centers. A success means at least one center falls inside the annotation. It measures the search even when the network would be too uncertain to raise an alarm. The color-only ranking uses the original candidate set. The combined ranking can inspect twice as many patches before returning the same number of centers.

## Eight missed fruit photos

| Search | First | First 5 | First 12 | First 24 |
|---|---:|---:|---:|---:|
| Color | 0 | 0 | 0 | 4 |
| Ranked color, seed 42 | 2 | 3 | 3 | 4 |
| Ranked color, seed 7 | 3 | 4 | 4 | 4 |
| Ranked combined, seed 42 | 3 | 4 | 5 | 6 |
| Ranked combined, seed 7 | 3 | 4 | 6 | 6 |

The first center was correct on 052 and 069 at both seeds, on 066 at seed 42 and on 049 at seed 7. Neither search proposed a correct center anywhere on 061 or 063. These examples were selected retrospectively from structural misses. They helped motivate the brightness search.

## Broader comparison

Only breakfast boxes qualified for this search when the material discovery step ran on all five collections. The bank of 33,696 training patches uses arc seed 815. Evaluation uses arc seed 3291 on 102 separate healthy test photographs. Both synthetic sets share the same generator. The structural comparison includes all 90 real structural photos, including defects outside the discovered material.

| Search | First center on paint / 102 | First center on darkening / 102 | First center on real damage / 90 | First 24 on real damage / 90 |
|---|---:|---:|---:|---:|
| Color | 21 | 3 | 2 | 29 |
| Brightness | 5 | 8 | 8 | 32 |
| Ranked color, seed 42 | 89 | 69 | 10 | 29 |
| Ranked color, seed 7 | 88 | 70 | 15 | 29 |
| Ranked combined, seed 42 | 94 | 85 | 10 | 36 |
| Ranked combined, seed 7 | 91 | 85 | 19 | 38 |

The color-only result isolates what the network contributes without any extra proposals. Ranking improved the first choice on real images at both seeds. The network cannot recover a missing proposal.

## Why this remains experimental

An alarm above the largest healthy validation score would flag 3 of 102 healthy test photos at seed 42 and none at seed 7. Adding the maximum over healthy training photos still left one false alarm at seed 42 in a follow-up check. On 061 the highest-ranked patch was over 300 pixels away from the annotated defect. The ranker can confidently choose a natural feature on an unrelated part of the image. No improved final Dice or recovered defective photos are claimed.

Run the following command using the environment and roots from [the five-product notes](LIVE_INVENTORY.md).

```bash
python -m normal_parts.mark_search_check "${roots[@]}"
```

Each array gives hits at 1, 5, 12 and 24 centers. The alarm count uses only the validation maximum. A null product has no fitted search model.
