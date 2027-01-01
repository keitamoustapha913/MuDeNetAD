# Do shared neural weights learn which visual changes cancel out?

The [earlier quantity model](CONSERVED.md) learned a visual vocabulary across collections, then solved a separate linear problem for each product. The [moving inventory network](MOVING_BALANCE.md) learned a consistent mix of parts, but its proposal search qualified on only one product. Here one network learns the relationships between regions for all collections without any upstream warnings, product names or supplied object coordinates.

## A training example

Imagine a part moving from the left side of a bag to the right. The left side loses material and the right side gains it. A useful measurement changes locally while its total stays steady. Now take the left side from one bag and the right side from another. The changes may no longer cancel.

We reuse the healthy patch encoder from the linear experiment. Each 32 by 32 grid contains 64 visual weights per patch. We subtract the average at each position, then standardize each feature by the variation in its regional sums. A [shared network](normal_parts/shared_totals.py) maps each of 16 regional sums to eight signed measurements. Each update uses 96 photographs of one product, cycling through the training collections.

For each measurement we minimize the variance of the whole-photo total divided by the sum of the 16 regional variances. We also penalize correlations between measurements and deviations of their normalized squared lengths from one. The control draws the 16 regions from independently chosen photographs of the same product at matching positions. Both fits use identical initial weights and draw the same random indices. Only the intact fit takes all regions from the first sampled photo in each row.

## From totals back to pixels

Each hidden unit applies SiLU to a sum. Multiplying each patch term by the sigmoid of that same sum splits the output into patch contributions that add back to the regional response. We verify this identity numerically. A contribution measures participation in a total. It does not by itself establish which object is defective.

Each product supplies healthy reference means, spreads, thresholds and footprints. As in the earlier linear experiment we rank measurements by their healthy validation ratios and use the largest absolute validation departure from the training mean as the alarm limit. We test one, four or eight measurements, using the strongest relative alarm. The broad mask covers the convex hull of positions with substantial normal variation. The local mask selects positions exceeding two standard deviations in the direction of the alarm. This grid, calibration and projection logic remains hand-designed.

## Experimental controls

The reference run uses the original collection order and checks the earlier linear predictions for every image and projection. Reordering the inputs changes which training patches the shared vocabulary samples and the order of the neural updates. We therefore also retain the reordered run. The transfer run fits both neural stages on bottles, boxes and bags only. It still uses healthy pushpins and connectors to estimate reference statistics and calibrate the frozen network. Existing benchmark feedback informed the design, so this is a transfer check on familiar collections.

## Which relationships transferred?

All results below use seeds 42 / 7. Lower ratios indicate more cancellation. One means that the variance of whole-photo totals equals the summed regional variances. We average the ratios of all eight measurements on healthy validation images, before selecting any for scoring.

| Collection | Intact training | Scrambled training | Intact, three training collections |
|---|---:|---:|---:|
| Juice bottles | 0.239 / 0.250 | 2.058 / 1.756 | 0.163 / 0.161 |
| Breakfast boxes | 0.775 / 0.904 | 1.373 / 1.267 | 0.632 / 0.723 |
| Screw bags | 0.595 / 0.532 | 1.491 / 1.691 | 0.522 / 0.438 |
| Pushpins | 0.268 / 0.372 | 1.467 / 1.422 | 1.271 / 1.118 |
| Splicing connectors | 0.345 / 0.292 | 2.149 / 1.753 | 2.872 / 3.365 |

With all five collections the intact model had lower ratios than the scrambled model on every product at both seeds, including when we reordered the inputs. When we withheld two collections from both neural stages, their ratios exceeded one. The connector ratios were even higher than the scrambled control's 2.476 / 2.437. This is evidence for learning dependencies within familiar products. Shared lighting or background changes can also create such dependencies.

The three-source model with one total reached 27.59 / 26.03% logical Dice on pushpins and 44.88 / 53.33% on connectors. Mean logical Dice was only 4.83 / 6.37% and 11.43 / 13.43%, respectively. Independent refits using the single-image prediction path reproduced annotation, overlap and prediction counts for all 622 target photos at both seeds.

## What limits localization?

We checked all earlier linear reference counts against the [original archive](normal_parts_conserved.xz). The following rows use the original order, with all products in neural training. Overlap counts require at least one correctly highlighted pixel.

| Method | Logical Dice | Mean logical Dice | Logical overlaps / 561 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|
| Earlier linear, one total | 26.53 / 28.43% | 11.65 / 14.31% | 203 / 230 | 20 / 32 |
| Scrambled, one total | 35.29 / 26.37% | 8.72 / 6.91% | 106 / 86 | 5 / 14 |
| Intact, one total | 24.93 / 32.66% | 11.07 / 11.08% | 176 / 150 | 32 / 6 |
| Intact, eight totals | 25.07 / 25.08% | 16.94 / 17.52% | 287 / 299 | 97 / 94 |
| Intact, eight totals with local outlines | 21.08 / 22.20% | 12.99 / 15.05% | 253 / 266 | 97 / 94 |

The one-total intact version outperformed its shuffled control on mean logical Dice but lagged the linear baseline. Pooled scores were sensitive to seed and input order. In the reordered run its pooled logical Dice was 27.60 / 25.01%. The original-order one-total model had only 8.93 / 13.38% structural and 23.27 / 30.22% combined Dice. These standalone results leave the hybrid benchmark unchanged.

With one total, 385 / 411 logical photos had no mask. Even perfect outlines on every triggered photo could reach only 31.37 / 26.74% mean logical Dice. Eight totals reduced silent cases to 273 / 261 but increased healthy alarms. This points to a limitation in the alarm itself. A wrong arrangement can preserve a global total. A useful next test would compare global sums against explicit predictions between pairs of regions, measuring whether a local mismatch survives when the rest of the photo cancels it out.

## Reproduction

Run in the vision environment. Each result file contains one JSON line per collection. The [report](normal_parts/shared_totals_report.py) gives mean healthy validation ratios across all eight outputs, then pooled logical Dice, mean logical Dice, pooled structural and combined Dice, logical overlaps and healthy alarms for all products and screw bags. The [independent runner](normal_parts/shared_totals_verify.py) refits the three-source network and checks single-image predictions on the two target collections.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
ref=("${roots[1]}" "${roots[4]}" "${roots[3]}" "${roots[2]}" "${roots[0]}")
for seed in 42 7
do
    python -B -m normal_parts.shared_totals_check "$seed" "${ref[@]}" | cmp - "shared_totals_ref_$seed.txt" || exit 1
    python -B -m normal_parts.shared_totals_check "$seed" "${roots[@]}" | cmp - "shared_totals_$seed.txt" || exit 1
    python -B -m normal_parts.shared_totals_check "$seed" "${roots[@]}" 3 | cmp - "shared_totals_transfer_$seed.txt" || exit 1
    python -B -m normal_parts.shared_totals_verify "$seed" "${roots[@]}" || exit 1
done
python -B -m normal_parts.shared_totals_report
python -B -m unittest tests.test_shared_totals tests.test_conserved tests.test_masked_mosaic
```
