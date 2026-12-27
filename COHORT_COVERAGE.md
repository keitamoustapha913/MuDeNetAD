# Which defects can the patch network reach?

The [normal surface selector](HABITAT.md) ranks recurring groups using good images. The patch network sees only the highest-ranked group. We checked what happens if its predictions were perfect within that area.

For each group count, project all selected locations through the same four-pixel sampling grid and four-pixel outline expansion used at prediction time. Count the annotated pixels inside this area. If a photo has T marked pixels and A reachable marked pixels, the most optimistic Dice is 2A / (T + A). This assumes the detector can outline all reachable defects without any false positives, even across disconnected regions. The upper bound applies only to this patch stage. Other stages can inspect the rest of the photo.

| Groups included | Logical photos beyond reach out of 561 | Maximum mean logical Dice | Physical photos beyond reach out of 432 | Maximum mean structural Dice |
|---|---:|---:|---:|---:|
| 1 | 101 | 39.11% | 194 | 34.11% |
| 2 | 36 | 71.85% | 103 | 63.90% |
| 4 | 0 | 94.02% | 6 | 91.78% |
| 8 | 0 | 100% | 0 | 100% |

## Where coverage matters most

These numbers count physical photos with no reachable marked pixels. The final column gives the mean of the per-photo Dice upper bounds for four groups.

| Product | One group | Two groups | Four groups | Four-group ceiling |
|---|---:|---:|---:|---:|
| Breakfast box | 18 | 2 | 0 | 98.88% |
| Juice bottle | 49 | 44 | 5 | 82.23% |
| Screw bag | 46 | 0 | 0 | 100.00% |
| Pushpins | 16 | 2 | 0 | 99.41% |
| Splicing connectors | 65 | 55 | 1 | 79.63% |

Of the 50 and 52 physical photos missed by the full detector, 24 and 25 fall entirely outside the first group. With two groups this falls to ten in each run, and with four groups to zero and one. For breakfast boxes the first group already reaches 25 of 29 and 26 of 31 remaining misses. A better score or outline within the first group could therefore help those photos. Every remaining missed screw bag is outside the first group and fully covered by the first two.

This diagnostic used benchmark masks after learning the regions. The bounds establish where scoring improvements are possible. They do not measure achieved localization.

## Reproduce

Run from the repository root in the vision environment. The first command replays stored counts. The last regenerates them from normal photos and defect masks.

```bash
python -m normal_parts.cohort_coverage
roots=(.artifacts/cross/breakfast_box "$HOME/Downloads/juice_bottle" .artifacts/cross/screw_bag .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.cohort_coverage "${roots[@]}"
```
