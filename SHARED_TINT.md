# How far does an unusual color extend?

After the [texture review](SHARED_RIPPLE.md), photo 057 accounted for 2,967 missed pixels. Every pixel highlighted on the gold-colored object was correct, but the warning covered less than half the annotation. We tested whether weaker color changes touching a strong warning could help outline the rest.

The [color review](normal_parts/shared_tint.py) uses a square window scaled to the recurring parts discovered in healthy photos. On screw bags this gave a width of 21 pixels. It measures the six signed differences between pairs of average color channels. It learns a separate maximum for each difference from healthy training and validation photos.

The strongest relative excess provides a starting point. The core contains connected pixels exceeding the healthy maximum. The broader outline follows connected pixels above half that value. Both the core and the previous warning must cover more than three window areas. The outline must expand the warning by less than a factor of two and cover more than half of it. These are hand-designed rules informed by development results.

| Screw bag method | Structural Dice at seed 42 | Structural Dice at seed 7 |
|---|---:|---:|
| Previous | 79.29% | 77.33% |
| Replace every warning with a detected color region when available | 77.77% | 75.84% |
| Retain only the strong core on eligible photos | 79.34% | 77.38% |
| Extend eligible warnings | 80.22% | 78.30% |

The unrestricted control spread into healthy surroundings on small defects. The selected rule changed two of 341 photos in both runs. On 057 the number of correctly highlighted pixels rose from 2,646 to 4,857 of 5,613 and false positives rose from zero to 213. On 073 the detector captured 2,553 instead of 2,204 of 2,663 pixels. False positives rose from one to 378. These are retrospective improvements on two examples. This stage cannot recover a missed defect without an existing warning.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the archived proposals on all 341 bags per seed. The report verifies sufficient overlap for each edit from archived counts. The live command checks predicted masks directly. The four other products use their earlier predictions.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_tint_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_tint_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_tint_report
python -B -m unittest tests.test_shared_tint
```
