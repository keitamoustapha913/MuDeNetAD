# Does a damaged part still count?

The [inventory classifier](SHARED_DENSE_MOBILE.md) sometimes treated damaged parts as missing. Its missing-part warning covered most of the available space in a bag. That made even a few mistakes expensive. In damaged bag 074 it marked 138,194 pixels and missed every one of the 471 damaged pixels.

We trained a second detector to look for visible pieces of an object before accepting a shortage. **In both runs the new warning on 074 covered all 471 damaged pixels within a 2,548-pixel patch.** The patch still includes too much healthy material. On 041 the detector selected a different object and missed the stain completely.

## What changed

The [recount network](normal_parts/shared_dense_recount.py) uses the positions and patch width learned by the earlier occurrence detector. No component count or location is supplied by the user.

1. Normalize brightness and contrast within each local neighborhood. Train a convolutional network on the strongest recurring candidates from 96 healthy photos. Use lower-ranked candidates and randomly sampled background as negative examples.
2. Hide up to half of each positive patch behind an unrelated background patch. Rotate the examples by quarter turns. The intact control draws the same examples and rotations with the same random seed and leaves every part visible.
3. Scan the learned enclosure at four orientations and average the aligned scores. If a normal inventory has four items, the fifth response estimates how convincing background matches can be. Use the 95th percentile of this extra response in healthy validation photos, floored at zero, as the cutoff.
4. Recheck each suspected shortage. If enough candidates exceed the cutoff, highlight the weakest expected candidate and retain any regional color warnings. Otherwise keep the original prediction.
5. The optional joint check also reviews substitutions. When identity confidence falls below its training minimum, it marks the least confident candidate. This can select the wrong part, especially if a damaged item looks convincingly like a different type.

Only screw bags passed the earlier inventory check. The other four products kept their previous routes. This experiment is separate from the main inspector.

## Results

The [report](shared_dense_recount.txt) lists seeds 42 and 7, in that order. All rows retained 51 / 50 logical hits out of 137 and zero / two healthy alarms out of 122. The replacement indices are zero-based positions in the sorted list of all 341 test photos.

| Check | Logical pooled Dice | Physical hits / 82 | Structural pooled Dice | Mean structural Dice per photo | Combined pooled Dice |
|---|---:|---:|---:|---:|---:|
| Original inventory | 81.484 / 81.334% | 12 / 12 | 2.649 / 4.392% | 4.952 / 4.799% | 75.505 / 75.752% |
| Intact training | 80.192 / 80.043% | 11 / 12 | 2.910 / 6.108% | 4.939 / 5.166% | 75.075 / 76.135% |
| Partially hidden training | 80.192 / 80.043% | 12 / 12 | 4.410 / 7.587% | 5.723 / 5.570% | 76.667 / 76.927% |
| Joint check | 78.927 / 77.452% | 11 / 11 | 14.115 / 14.656% | 6.641 / 6.001% | 77.949 / 76.016% |

The partially hidden training improved structural Dice over the intact control in both runs. The difference comes from only two photos in the first run and one in the second. The joint check sacrifices the logical target and loses a physical hit. The same test failures guided development, so an independent evaluation is still needed.

Logical bag 073 shows why a hit can be misleading. A screw is missing and a washer is partly hidden. The original model mistakenly reported a shortage of compact parts, yet its broad warning hit 134,814 annotated pixels. The recount located the washer, leaving only 257 correctly highlighted pixels. The system still needs an independent inventory of elongated parts.

## Reproduce

Run the [evaluation](normal_parts/shared_dense_recount_report.py) from the repository root with the five extracted collections.

```bash
python -m normal_parts.shared_dense_recount_report ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
python -m unittest tests.test_shared_dense_recount
```
