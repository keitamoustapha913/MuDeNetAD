# Learning which lengths occur together

A bag can contain the right number of elongated parts while both have the same length. The previous [enclosure experiment](SHARED_ENCLOSURE.md) learned where freely moving parts belong. Its inventory checks only counted compact parts.

## Discovery from healthy examples

We subtract the median healthy background inside the discovered enclosure and mask the parts already explained by the compact detector. A contrast threshold separates bright remnants from their surroundings. We measure elongated contours and let each training photo vote once for every approximate length it contains.

The same procedure runs on every qualifying set. It requires two distinct lengths that each occur in more than half of the training photos. A pair with one of each must also be present in more than half of both healthy training and validation photos. Only screw bags qualified. In both runs 77 of 96 training images supplied clear pairs. Their median lengths were 115 and 166 pixels. Neither length was supplied.

We align each example starting from its wider end. The measured length groups supply training labels for a small neural classifier. It predicts the group from the aligned appearance. Each group also has a median appearance template. We use that template to refine the position and reject weak matches. The cutoff comes from the strongest apparent duplicate pair among healthy training and validation samples, using the weaker match within each pair.

If both parts appear to belong to the same group, we cannot tell which was substituted. We highlight the section between the shorter and longer expected endpoints on both candidates. The width is proportional to the median observed component width.

## What the controls measure

* Geometry uses the length and appearance template checks without neural confirmation.
* Whole highlights both full spans after neural confirmation.
* Coarse highlights only the differing sections without correcting the estimated positions.
* Difference adds local alignment to the differing sections.

The procedure assumes elongated, sufficiently separated components with a distinguishable end. It still uses engineered shape criteria and a two-length hypothesis. It cannot reliably separate touching parts or infer a missing elongated component from one visible contour. An exploratory pixel classifier sometimes assigned little area to intact parts, so we did not use a low pixel total as a missing-part alarm.

## Results on screw bags

Pairs give seeds 42 and 7. A hit requires at least one overlapping pixel.

| Method | Logical hits / 137 | Mean logical Dice per photo | Pooled logical Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 49 / 49 | 31.744 / 31.612% | 79.219 / 78.002% | 74.360 / 74.380% |
| Geometry | 77 / 78 | 46.579 / 46.972% | 79.638 / 78.457% | 74.773 / 74.829% |
| Whole | 76 / 77 | 39.458 / 39.613% | 78.850 / 77.625% | 74.088 / 74.081% |
| Coarse | 76 / 77 | 44.304 / 44.654% | 79.525 / 78.335% | 74.667 / 74.714% |
| Difference | 76 / 77 | 45.983 / 46.376% | 79.617 / 78.436% | 74.753 / 74.809% |

We retained the geometry result. Adding the neural confirmation lost one logical hit per seed and gave no corresponding improvement in structural Dice or healthy alarms. This is negative evidence for the additional classifier. The proposal stage still uses the earlier neural detector to identify compact components.

The largest gain came from localizing more individual defects. Pooled scores changed little because the new masks cover small areas. Structural Dice stayed at 9.674 / 10.328% and each run flagged one of 122 healthy images. The remaining four categories use their archived scores after refitting eligibility. Test failures informed development, so an independent evaluation remains necessary.

## Reproduction

Run from the repository root. Replace verify with write to generate the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_lengths_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_lengths
```

The lengths row gives the learned lengths, complete training pairs and healthy cutoff. Performance rows give seed, product, method, compact inventory size, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice per defective photo. Prior scores and counts must match the enclosure archive.
