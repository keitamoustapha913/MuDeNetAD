# When the ends almost touch

The newer detector missed the same three logical connector defects in both runs. Two involved an incomplete view of a blue wire. In the third, a small sideways step was the main evidence of a cut.

## Recovering faint attachments

The detector learned a colour threshold from normal products to find two recurring supports. Using half this threshold on the intervening wire lost 18 and 20 columns on photos 014 and 086. The detector could no longer compare both attachment positions.

We kept the support threshold unchanged and estimated the wire contrast from the range of its median colour channels. If one attachment is unclear, we retry with half the lower of these two measurements. Only a disagreement about component type or attachment position can raise a new warning. This recovered both defects. The type warning on 014 still extended beyond the marked region, with 9,300 correct pixels out of 18,628 predicted.

## Recognizing a lasting sideways step

We reused the [path displacement network](normal_parts/path_shift.py) with paths from the newer detector's automatic support discovery. For each normal path, we measure width and centre relative to the typical width. A neural network practices on artificial steps, brief shifts, bends and intact paths. It learns where the step occurs and predicts both edges of the affected area. The strongest response on good training and validation photos sets the alarm limit.

On photo 007, the two cut ends almost touch. The marked defect covers 90 pixels. Both comparisons use the same predicted location along the wire.

| Outline | Correct pixels A / B | Predicted pixels A / B | Dice A / B |
|---|---:|---:|---:|
| Fixed width | 52 / 53 | 61 / 62 | 68.87% / 69.74% |
| Learned boundaries | 81 / 78 | 97 / 98 | 86.63% / 82.98% |

Both parts of this check apply only to empty prior predictions. The same fitting procedure ran on all five products. Only connectors qualified. Repeating seeds 42 and 7 produced byte-identical compressed counts for all 312 connector photos. Extra starts 13 and 31 of this stage recovered all three cases against the seed 42 baseline. These are repeated measurements on the same benchmark. The synthetic training task, eligibility criteria and fallback logic are hand-designed. Test feedback informed development, so independent evaluation is still needed.

## Reproduce

Run the following commands with the project environment active. To replay the saved counts alone, use the last two commands.

```bash
for root in "$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}; do
    for seed in 42 7; do
        python -m normal_parts.relink_check "$root" /tmp/relink "$seed"
    done
done
python -m normal_parts.relink_results /tmp/relink
python -m normal_parts.relink_results
python -m normal_parts.five_product_audit
```
