# Finding unusual patches among loose food pieces

The [packaging check](SHARED_TRIM.md) left 22 and 29 of 90 damaged breakfast boxes completely missed. Loose food moves between photos. Comparing each pixel to the same location in another box can flag normal movement, while looking only at individual fruit surfaces leaves other food unexamined.

We asked which colors, shadows and textures are normal anywhere inside each compartment. Only breakfast boxes qualified among the five collections. The new check runs only when the earlier inspector highlighted nothing. This preserves existing warnings and also prevents correcting a warning in the wrong place.

## What the inspector learns

The [material detector](SHARED_BLENDS.md) found three regions. Two interior regions showed the local variation expected of loose pieces. We fitted the following checks using 96 healthy training photos and 62 healthy validation photos.

* **Rare colors.** Smooth each pixel over a three by three neighborhood and group similar colors using six bits per channel. Find connected patches of colors seen fewer than ten times in the training region. Require a patch larger than any on the healthy training and validation photos. The unseen control accepts only colors with zero training examples.
* **Dark areas.** Learn the darkest five percent of pixels in each region. Measure how far a dark pixel can be from the nearest edge of a shadow. A broad dark object can exceed this normal distance even when its color is common.
* **Texture.** Draw simulated strips of varying width, color and softness on healthy crops. Train a small network for 450 steps to outline them. Require stronger connected evidence than on any healthy reference. Choose how far to extend each outline using 372 simulated edits on validation crops. Of cutoffs 0, 1, 2 and 3, both runs chose 2. The wide control uses 0.

## What changed on real photos?

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlapped the annotation. The mean gives each damaged photo equal weight, including zeros.

| Check | Pooled structural Dice (%) | Mean per damaged photo (%) | Hits out of 90 |
|---|---:|---:|---:|
| Previous inspector | 87.983 / 87.390 | 57.094 / 51.937 | 68 / 61 |
| Unseen colors | 88.014 / 87.471 | 58.075 / 53.945 | 69 / 64 |
| Rare colors | 88.013 / 87.486 | 58.063 / 54.154 | 69 / 64 |
| Dark areas | 88.031 / 87.437 | 57.963 / 52.793 | 69 / 62 |
| Network with wide outlines | 87.983 / 87.403 | 57.094 / 53.630 | 68 / 64 |
| Network with calibrated outlines | 87.983 / 87.482 | 57.094 / 53.611 | 68 / 64 |
| Rare colors and dark areas | 88.061 / 87.532 | 58.931 / 55.010 | 70 / 65 |
| All three checks | **88.061 / 87.589** | **58.931 / 55.768** | **70 / 66** |

Both runs recovered photos 023 and 028 using the two simple checks. Seed 7 also recovered 012 and 038 with rare colors and 037 with the network. On 037 calibration reduced the predicted area from 8,796 to 4,088 pixels and improved Dice from 55.07% to 63.97%. Across all 90 damaged boxes the calibrated network alone had slightly lower mean Dice than the wide control in that run.

Adding the network to the two simple checks improved photo 012 from 78.74% to 84.74% and worsened 028 from 77.08% to 75.32% in seed 7. It changed nothing in seed 42. Logical predictions and healthy alarms stayed unchanged, with 1 and 3 false alarms among 102 healthy boxes.

Twenty and 24 damaged photos still had zero overlap. The second run highlighted the wrong area on five of them. These gains involve just five distinct photos. The choice of checks, thresholds and simulated shapes reflects inspection of benchmark failures. Transfer to unfamiliar products needs a blind evaluation.

## Reproduction

Run from the repository root with the five extracted collections.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_loose_patch_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_loose_patch_${seed}.txt" -
done
```

The command refits the preceding inspector for eligible products. For the recorded runs we reused verified previous masks for all 275 boxes, refitted the new checks and compared each reported score with a separate pixel count. Healthy eligibility checks excluded the other four products, whose scores were carried forward. The [seed 42](shared_loose_patch_42.txt) and [seed 7](shared_loose_patch_7.txt) reports follow the [connector report format](SHARED_CONTACT_PATH.md).
