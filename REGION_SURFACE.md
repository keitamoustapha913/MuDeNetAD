# Finding a small defect inside a large compartment

A piece of foreign material can change the appearance of one patch while the surrounding food looks ordinary. Earlier predictions sometimes marked the entire compartment or missed the patch. We tested whether learning the appearance of small patches could distinguish these cases.

## How it works

The same discovery procedure searched all five training collections for at least two large regions of recurring colour. Only breakfast boxes qualified. The model samples every third good training image and measures colour, contrast and fine texture at three scales. A neural network learns to distinguish real examples from examples with noise, exchanged features or changed positions. We use 62 normal validation images to estimate how strong a response can be on good products.

A small patch can stand out through a high peak or through many neighbouring pixels responding together. When the earlier mask is empty or very small, the detector can mark the connected patch containing the peak. Separate statistical checks flag unusually smooth, rough or pale material. A pale patch can narrow a larger warning when the overall feature extremes remain within the validation range. If a warning has the same area as a whole compartment and the compartment is mostly filled, we trim the warning to the visible material.

The final check clears a warning larger than all the compartments together if every measured signal remains within its validation limit. This could hide a genuine large defect. The rules use the earlier mask area as a proxy for its shape, so unrelated masks of equal size could receive the same treatment. Thresholds, scales and decision rules are hand designed. Benchmark failures guided development.

## What changed?

The pairs show seeds 42 and 7. The three individual checks are each compared with the same baseline.

| Breakfast box experiment | Structural Dice | Complete misses out of 90 damaged boxes |
|---|---:|---:|
| Previous stage | 81.13% / 74.90% | 50 / 52 |
| Neural patches alone | 81.49% / 75.43% | 46 / 46 |
| Texture and colour alone | 83.20% / 76.92% | 47 / 49 |
| Trimming whole compartments alone | 82.78% / 76.32% | 50 / 52 |
| All three together | 85.24% / 78.87% | 44 / 45 |
| Also check large warnings | 85.24% / 85.99% | 44 / 45 |

At seed 7 the last check removed a 264,702-pixel warning on good photo 068. That one image explains the jump from 78.87% to 85.99%. No logical defect predictions changed. The same false alarm had counted against pooled logical Dice.

Mean structural Dice per damaged box rose from 29.93% and 27.24% to 35.16% and 33.80%. Roughly half the damaged boxes still had no overlap at all. The [five-product comparison](FIVE_PRODUCT_PROGRESS.md) reports all 1,568 photos. These retrospective results need a blind evaluation.

## Reproduction

Run `python -m normal_parts.region_surface_results` to replay the archived measurements. The earlier stages use saved pixel counts. To refit the new stage in the project environment, run the following from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
folder=$(mktemp -d)
for seed in 42 7; do
    for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} ~/Downloads/juice_bottle; do
        python -m normal_parts.region_surface_check "$root" "$folder" "$seed"
    done
done
python -m normal_parts.region_surface_results "$folder"
```

Refitting the eligible collection twice at each seed produced byte-identical compressed reports. Reports contain scores, sizes and overlaps. They cannot establish pixel-by-pixel identity of the masks.
