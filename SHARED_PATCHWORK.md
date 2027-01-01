# When should the detector shrink a material warning?

The [error breakdown](SHARED_RECOLOR.md#which-limitation-matters-next) showed that excess predictions were the largest source of structural pixel errors on breakfast boxes. On photo 030 a whole compartment was marked for damage in the gaps around the contents. On 020 the detector found a thin foreign object but highlighted a wide band around it. A blanket rule to shrink every warning would lose the correct warnings for missing material.

## What was learned

Only the breakfast box training photos produced at least two persistent colored compartments in the five collections. We used the existing learned texture partition within those compartments. Neither product names nor manually supplied coordinates enter the optional [material review](normal_parts/shared_patchwork.py).

* The control trained a single convolutional network on 64-pixel crops with simulated additions. Its strongest patch often covered only a small portion of the defect.
* The regional networks learn to segment synthetic insertions separately in each material. Inputs include color, local contrast and position relative to the discovered region. We downweight places that often look suspicious in healthy training photos. Connected predictions must exceed the strongest healthy validation response. The control differs in architecture, corruption and scoring too, so this comparison cannot isolate the effect of region-specific training.
* A second check learns a color palette per material. It highlights connected patches of unfamiliar colors. This recovered defects missed by the networks.
* For dark, weakly colored material we estimate the lower quartiles of brightness and saturation in each compartment. If more than twice the highest healthy validation area falls below both limits, we can replace a warning covering more than twice the candidate area.

The area and confidence rules are manual and were chosen after reviewing benchmark results. Except for the darkness check, predictions of at least 16,384 pixels at the 640-pixel input scale stay unchanged. Local network responses in multiple regions also protect existing warnings. The default inspector stays unchanged.

## Measurements on 275 breakfast box photos

Pairs are seeds 42 and 7. A hit means at least one pixel overlaps the annotation.

| Method | Structural Dice | Mean per damaged photo | Hits out of 90 |
|---|---:|---:|---:|
| Previous | 76.30 / 75.38% | 32.44 / 33.48% | 49 / 49 |
| Single network control | 76.41 / 75.66% | 32.61 / 34.28% | 49 / 49 |
| Regional networks | 77.00 / 75.87% | 36.26 / 37.89% | 49 / 51 |
| Regional networks and palette | 77.00 / 75.90% | 37.96 / 37.46% | 52 / 52 |
| Also check dark material | **78.34 / 77.18%** | **38.38 / 37.88%** | **52 / 52** |

The selected review changed 21 / 22 damaged photos. Both runs gained three hits and lost none, but the gains came from different photos. All 83 logical photos and 102 healthy photos retained their earlier counts. Logical Dice remains 81.30 / 81.32%, combined Dice reaches 81.16 / 80.86% and healthy alarms remain 3 / 6.

On 020 the first run reduced the prediction from 6,720 to 2,356 pixels while retaining 2,049 of 2,056 correct pixels. On 030 the highlighted area fell from 81,984 to 15,172 pixels. That correction lost 6,005 correct pixels too. In total excess structural pixels fell from 349,562 / 419,736 to 255,832 / 326,365. The first run still marks 58,480 pixels for a 4,034-pixel defect on 037. On 079 both runs miss nearly half the mixture.

These are retrospective development measurements. The four unchanged collections use previous counts. The two runs share the same photos. The 85% structural target remains open.

## Reproduce

Use the repository vision environment. The darkness check is deterministic. Fresh fits matched all 275 records at both seeds. The live comparison retrains the optional inspector from healthy photos and checks predicted area, annotated area and intersection for each photo.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/breakfast_box
python -B -m normal_parts.shared_patchwork_check "$root" 42 --shadow | gzip -9n | base64 > shared_patchwork_shadow_42.txt
for seed in 42 7; do
  for mode in pooled palette local; do
    flag=()
    prefix=""
    if [[ "$mode" != pooled ]]; then
      flag=("--$mode")
      prefix="${mode}_"
    fi
    python -B -m normal_parts.shared_patchwork_check "$root" "$seed" "${flag[@]}" | gzip -9n | base64 > "shared_patchwork_${prefix}${seed}.txt"
  done
  python -B -m normal_parts.shared_patchwork_live "$root" "$seed"
done
python -B -m normal_parts.shared_patchwork_report
python -B -m unittest tests.test_shared_patchwork
```
