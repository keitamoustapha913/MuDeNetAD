# Which part looks different?

The [diameter review](SHARED_DIAMETER.md) left a broad group warning on screw bag 072. The extra part had an ordinary opening size and a repeating texture around its edge. We tested whether learning what healthy rims look like could identify the unusual part while preserving warnings about surplus ordinary components.

## What the network learns

The [texture review](normal_parts/shared_ripple.py) discovers repeated centers and estimates the bright band around them. It measures how often brightness changes around a full turn. Fourier magnitudes make these measurements insensitive to the starting angle. An autoencoder compresses 64 measurements to six numbers and tries to reconstruct the original measurements. Training uses the four highest-ranked centers discovered in each of 360 healthy bags. Calibration includes these examples and 60 separate healthy bags.

When the number of plausible openings exceeds the learned count, we compare each reconstruction error to the maximum healthy error. A simpler control compares average Fourier magnitude to its own healthy maximum. We outline the strongest outlier using the inner brightness rise and outer fall. The new warning must be smaller and more than half of it must overlap the existing warning. The live comparison uses only predicted masks.

## Development results

| Screw bag measurement | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous structural Dice | 78.71% | 76.75% |
| Mean magnitude control | 78.71% | 76.75% |
| Neural reconstruction | 79.29% | 77.33% |
| Mean structural Dice per damaged photo | 64.58% | 61.79% |

On 072 the simple measurement reached 0.947 times its healthy maximum. Reconstruction errors reached 1.136 and 1.174 times their respective maxima. The other ten bags with candidate outlines had logical defects. The model preserved their warnings.

Only 072 changed. The new prediction covers 772 of 984 defective pixels and marks 84 healthy pixels. The previous warning covered 946 defective and 2,414 healthy pixels. Dice on that photo rose from 43.55% to 83.91% despite losing 174 true pixels. This is retrospective evidence from one defect. It does not show general superiority to other texture features. The center detector, circular representation and selection rules remain hand-designed.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the candidate records on all 341 bags per seed. The report checks a lower bound on intersection using archived pixel counts. The live command compares the actual masks before scoring. The other four products retain their earlier predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_ripple_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_ripple_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_ripple_report
python -B -m unittest tests.test_shared_ripple
```
