# Missing pieces in otherwise stable surfaces

Two previously missed breakfast boxes have missing sections of the pale outer rim. In good photos, those pixels are consistently bright. Normal movement elsewhere in the image can cause similar changes in brightness. We tested whether a single patch classifier can distinguish the two across all five collections.

## Learning from good photos

Each collection supplies its own mean brightness and standard deviation at every pixel. We divide unexpected darkening by the normal deviation plus two brightness units, average over a seven-pixel square and downweight areas with high local variation. We examine up to twelve local peaks. No product coordinates or class names enter the classifier.

We pool 32-pixel crops from all five collections, including random locations and high-scoring areas on good photos. We add irregular dark marks to half of each training batch. A shared convolutional network sees the current patch, the usual appearance, local variability and the standardized difference. We train for 500 batches at each of two starts.

On good validation photos, we record the largest contrast score and largest network score separately for each collection. We require both scores at the same location to exceed their limits by 25%. A connected region of unusually dark pixels supplies the outline. The check only fills empty predictions. This assumes a fairly stable camera, and the contrast calculation, shape rules and margin are hand-designed.

## Which part helped?

Each cell shows runs A and B. All methods recovered the same two boxes. The table counts additional good photos flagged across all five collections.

| Check | No margin | 25% margin |
|---|---:|---:|
| Contrast alone | 2 / 2 | 0 / 0 |
| Network alone | 2 / 8 | 1 / 1 |
| Both on the same patch | 0 / 1 | 0 / 0 |

Without the margin, one healthy connector exceeded the weaker of the two limits by only 0.57% in run B. We added the margin after examining that failure. A 50% margin also retained both recoveries with no additional alarms for the joint check. Contrast alone matched the selected method at 25%, so the experiment provides no evidence of an incremental neural advantage at that setting.

| Photo | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| Box 001 | 394 | 284 | 283 | 83.48% |
| Box 002 | 1,217 | 1,294 | 1,097 | 87.38% |

Across 90 damaged boxes, mean structural Dice increased from 43.49% and 40.70% to 45.39% and 42.60%. No other prediction changed in either run. The [full audit](FIVE_PRODUCT_PROGRESS.md) still clears all 15 pooled targets.

We also excluded breakfast-box crops from classifier training. Both starts reproduced the two changes on the 275 box photos. This check still used normal box images for reference statistics and calibration. The earlier detector also retained its box training. The experiment does not establish blind generalization to an unseen product.

## Reproduce

Run from the repository root with the vision environment active. The optional held-out command generates separate counts for the box check only. The last two commands replay committed counts without training.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7; do
    python -m normal_parts.mould_check /tmp/mould "$seed" "${roots[@]}"
    python -m normal_parts.mould_check /tmp/transfer "$seed" "${roots[@]}" --held-out .artifacts/cross/breakfast_box
done
python -m normal_parts.mould_results /tmp/mould
python -m normal_parts.mould_results
python -m normal_parts.five_product_audit
```
