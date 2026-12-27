# Does a separate surrounding band help detect surface damage?

Among the remaining breakfast-box misses, cuts and punctures on fruit can resemble normal stems, reflections or shadows. In the previous patch comparison the wider window included the center, so the same mark also influenced its reference. This experiment isolates that overlap while holding normal locations, training examples and network sizes fixed.

## Matched comparison

Use the [normal surface selector](HABITAT.md) on every fourth good training image. Sample 512 positions per image from the highest-ranked group. Extract color means and deviations, edge coherence, average gradient magnitude and the mean and spread of fine texture. These ten measurements describe each of three scales on a four-pixel grid.

The nested control uses 9, 25 and 49 pixel squares. The alternative subtracts each inner square from the next larger one before computing the statistics. This makes the sets of pixel centers disjoint. Gradients and local detail still use neighboring pixels across the boundaries.

Train the [patch classifier](RIND.md) to recognize exchanged measurements. Exchange either the first ten features or the first twenty together. Run A averages neural initializations 42 and 7. Run B averages 13 and 31. The three-digit archive keys encode the feature count followed by 0 for separate bands or 1 for nested squares.

Compare the mass of the strongest connected positive region against the maximum on good validation photos. Also measure the largest pixel response and largest local average. Only empty predictions are eligible for a new outline. No annotation or test group enters the scoring function. These experiments are retrospective because benchmark failures motivated the design.

## Reproduce

From the repository root in the vision environment, run the following commands. The first loop fits all experimental variants and records pixel counts in a temporary directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
for nested in 0 1; do
    python -m normal_parts.annulus_check "$folder" "$nested" "${roots[@]}"
done
python -m normal_parts.annulus_results "$folder"
python -m unittest tests.test_annulus
```

## Why the alarm changed

The two inner bands exchanged together gave a large connected response on previously missed box 008. Its peak was unremarkable. The old peak or neighborhood confirmation rejected the defect in both runs. Using mass alone gave 34 and 18 total good-photo alarms across five categories, many on pushpins.

We therefore also measure how widely the response is distributed. Divide the largest connected positive sum by the strongest positive response anywhere in the inspected region. A single intense point contributes little to this ratio. Compare both the sum and this ratio with their respective maxima over good validation photos. Require both to exceed 1.4 times their normal maxima, and retain every existing nonempty prediction.

**The multiplier was selected after examining benchmark results.** It is a hand-designed rule. Margins 1.35 and 1.45 produced the same changes. At 1.5 the recovery disappeared in A. The nearest good-photo responses reached 1.326 in A and 1.322 in B, while box 008 reached 1.455 and 1.711. This separation is narrow.

| Box 008 | Run A | Run B |
|---|---:|---:|
| Marked pixels | 4,011 | 4,011 |
| Predicted pixels | 1,603 | 1,381 |
| Overlap | 1,401 | 1,366 |
| Dice | 49.91% | 50.67% |

The detector now finds part of the damage but still misses roughly two thirds of the marked area. No other prediction changed. The new stage uses the same algorithm with separate normal training and calibration per product. The learned starting region, three scales, connectivity and thresholds do not constitute a fully learned general-purpose inspector.

## Matched controls across all five products

| Exchange and windows | Physical misses A / B | Good-photo alarms A / B |
|---|---:|---:|
| Previous detector | 50 / 51 | 2 / 2 |
| Center only, nested | 50 / 51 | 2 / 5 |
| Center only, separate | 50 / 51 | 3 / 3 |
| Both inner scales, nested | 50 / 50 | 3 / 5 |
| Both inner scales, separate | 49 / 50 | 2 / 2 |

The nested two-scale control recovered a different photo in B at 7.8% Dice. Fresh training followed by direct prediction reproduced both sets of counts on box 008. Run `python -m normal_parts.annulus_results` to replay the stored comparisons and `python -m normal_parts.five_product_audit` for the overall scores.
