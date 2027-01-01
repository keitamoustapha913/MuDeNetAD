# Finding a faint thread and a smooth shaft

The [edge review](SHARED_MOBILE_EDGES.md) left three especially large errors on screw bags. The first run recovered only 825 of 5,876 pixels on 062 and none on 067 or 068. The first object has an unusually smooth shaft. The second has a faint repeating texture. The third is a pair of small joined metal pieces.

## What we measured

The [texture review](normal_parts/shared_period.py) reuses the learned enclosure, normal part lengths and attachment dimensions. Fourier analysis measures how often brightness repeats across a patch. Adjacent patches with similar repetition rates can reveal a faint threaded surface.

We compared a neural classifier trained to distinguish healthy measurements from randomly perturbed ones with direct comparisons to the nearest healthy examples. Both produced false alarms when used alone. The live review excludes the neural texture classifier. It uses three established measurements with limits fitted on healthy photos.

* A long, smooth, high-contrast ridge can replace a smaller warning. The outline follows its brightness until the ridge ends.
* For an empty prediction, a periodic texture must exceed twice the maximum validation distance to its nearest healthy examples, or exceed that maximum with independent support from nearby faint patches.
* A faint pattern alone must exceed 1.5 times the largest healthy cluster. This check can mistake ordinary texture for damage.

These conditions were selected after inspecting benchmark results. They depend on engineered texture and shape measurements. This experiment does not establish that a neural network can discover all of these rules.

## Results

Pairs give seeds 42 and 7. Single-check controls below only fill empty predictions. The selected policy can also expand an existing small warning.

| Screw bag method | Structural Dice | Mean per damaged photo | Hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Edge review | 68.26 / 66.10% | 52.87 / 51.31% | 59 / 58 | 4 / 6 |
| Neural classifier | 66.64 / 64.51% | 52.87 / 51.31% | 59 / 58 | 5 / 7 |
| Nearest healthy texture | 61.29 / 58.89% | 55.76 / 53.27% | 62 / 60 | 11 / 13 |
| Faint clusters | 69.39 / 66.84% | 55.12 / 52.68% | 62 / 60 | 4 / 6 |
| Smooth ridges | 69.56 / 67.45% | 54.94 / 53.38% | 61 / 60 | 4 / 6 |
| **Selected policy** | **73.99 / 71.54%** | **59.31 / 56.80%** | **65 / 63** | **4 / 6** |

The selected policy recovered 4,596 pixels on 062 and 4,271 on 067. On 023 it highlighted 1,021 pixels with no overlap, an additional error. All logical and healthy photos retained their previous counts. The detector still completely misses 17 / 19 damaged bags. The largest remaining error in both runs is 068 with all 4,985 defective pixels missed.

Across all five collections, pooled structural Dice reaches 81.84 / 80.97%, with 58.14 / 56.94% mean per damaged photo. The four other products use their unchanged counts. Twelve of fifteen product targets pass.

## Reproduction

The preceding edge review was refit end to end on all 341 photos per seed. The new stage was evaluated separately. Its deterministic candidate scores, areas and overlaps matched across the two runs. The report applies the live selection rule to those counts. The combined pipeline has not been refit end to end.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_period_check .artifacts/cross/screw_bag "$seed" | gzip -9n | base64 > "shared_period_$seed.txt"
done
python -B -m normal_parts.shared_period_report
python -B -m unittest tests.test_shared_period
```
