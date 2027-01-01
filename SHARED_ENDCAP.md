# Finding a damaged head from its shaft

When a head is deformed, a detector looking for familiar heads can miss the whole part. In photo 040 the [dense part network](SHARED_RESIDUE.md) still showed a clear shaft, even though its pair fitting step found no acceptable pair. We tested whether the shaft alone could tell us where to inspect.

## Inferring the missing location

We combine the earlier network's shaft probability with local brightness. A bank of 36 rotated filters compares the candidate strip with its two sides. The shorter learned length and the learned part width set the filter size. Both directions are considered. A sharp transition into a textured strip supplies a possible tip. We reject candidates near known compact parts or with bright surroundings at the tip.

Starting at the tip we estimate where the wider end should lie, using the shorter learned length. We align that region to a common orientation and record its brightness and fine texture on an eight-by-ten grid. The first 96 healthy training photos supply the reference examples. This study reuses the dense network and trains no new neural weights.

## Three scoring methods

1. Measure the mean squared difference from the nearest healthy example.
2. Weight that difference by the texture near the sides relative to variation in the middle. An unusual surface at the sides can reveal a deformed end.
3. Reduce the score if the normal repeating pattern of a shaft continues through the expected head. A longer intact part can otherwise trigger a warning at the shorter length.

Each method sets its limit to 1.5 times its maximum on healthy validation examples. The predicted rectangle can replace an earlier warning only if more than a quarter of the rectangle overlaps it. An empty prediction can always receive a new warning if the score clears its limit.

## Results

Pairs show seeds 42 and 7. A single correctly highlighted pixel qualifies as a hit.

| Method | Logical Dice | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|---:|
| Previous | 92.195 / 91.337% | 82.244 / 82.320% | 66.427 / 65.909% | 68 / 68 | 1 / 1 |
| Nearest reference | 92.150 / 91.326% | 81.716 / 82.320% | 66.427 / 65.909% | 68 / 68 | 2 / 1 |
| Side texture weighting | 92.195 / 91.337% | 82.244 / 82.320% | 66.427 / 65.909% | 68 / 68 | 1 / 1 |
| With repeating texture discount | 92.195 / 91.337% | 83.642 / 83.727% | 68.787 / 68.283% | 70 / 70 | 1 / 1 |

Combined Dice rose to 92.032 / 91.190%. The full method recovered photos 035 and 040 and corrected the earlier partial warning on 026. In the first run the new mask covered 1,344 of 1,416 marked pixels on 026, up from 870. Both runs still missed every damaged pixel in 12 photos.

Distance alone added a healthy alarm in the first run. Side texture weighting alone tied the previous results. Discounting repeating texture reduced the largest healthy validation scores enough to separate the three damaged examples. Each control was calibrated independently.

This approach assumes a narrow, textured shaft with an abrupt tip. The filters, pose checks, scoring weights, safety margin and rectangular outline remain engineered. The reference bank and lengths come from healthy images. Benchmark failures guided development, so independent evaluation remains necessary.

## Reproduction

The [report](normal_parts/shared_endcap_report.py) checks for recurring moving parts on healthy samples from all five collections. Only screw bags qualify. It refits the previous inspector, checks its pooled metrics and counts against the [color study](SHARED_SHADE.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training examples in the reference bank.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_endcap_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_endcap_42.txt) · [Seed 7 report](shared_endcap_7.txt)
