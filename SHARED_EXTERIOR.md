# Following a defect from outside the learned material region

The [fine print study](SHARED_IMPRINT.md) left 15 damaged bottles without any overlap in each run. Some foreign objects passed through the neck into the liquid. A detector that only inspects the liquid misses the part of the object that stands out most clearly against the dark glass.

## Finding a place to start

We reuse the registered images and the product region learned from variation across healthy groups. On the first 96 healthy training images we estimate typical brightness and two color differences at every location. We learn one reference across the entire collection and one for each discovered appearance group.

Outside a four-cell margin around the material, we look for places with average intensity above 20. This excludes much of the dark background. On bottles the largest qualifying region was near the neck. The procedure receives no neck coordinates. The four other collections declined the prerequisite placement check.

For each new image we compare brightness increases and color differences with the common reference. We divide the differences by healthy variation plus a noise allowance and smooth the exterior scores over three by three cells. A warning starts when the score exceeds 1.5 times the strongest healthy training or validation response. Darkening without a color change cannot initiate a warning.

## Following the object

The local patch predicts the appearance group. We use its group reference to follow connected changes into the product, up to 25 grid cells from a qualifying exterior location. The extension threshold is 40% of the starting threshold. A three-cell closing bridges small gaps, and we discard components with ten or fewer cells.

An early version replaced correct label warnings on shifted bottles. We now require the local patch to match a healthy template within the earlier learned error limit before replacing the prior mask. A simultaneous defect elsewhere can still be lost. The method is a statistical extension of the earlier learned regions. The brightness cutoff, distances and mask rules are engineered. Test failures influenced the design and this remains a retrospective study.

## Bottle results

Each pair shows seeds 42 and 7. The test set contains 94 damaged bottles, 142 logical anomalies and 94 healthy bottles. All four settings raised six healthy alarms per run.

| Setting | Logical Dice | Structural Dice | Combined Dice | Logical hits | Damage hits | Mean damage Dice per photo |
|---|---:|---:|---:|---:|---:|---:|
| Previous inspector | 85.407 / 84.847% | 76.838 / 77.897% | 84.296 / 84.034% | 116 / 114 | 79 / 79 | 62.267 / 62.396% |
| Stop at the exterior | 85.935 / 85.211% | 78.904 / 80.164% | 85.055 / 84.662% | 120 / 118 | 88 / 88 | 65.382 / 65.890% |
| Extend without checking the label | 84.782 / 84.056% | 83.033 / 84.340% | 84.571 / 84.174% | 115 / 113 | 88 / 88 | 73.122 / 73.630% |
| Extend after checking the label | 86.131 / 85.407% | 83.033 / 84.340% | 85.742 / 85.349% | 120 / 118 | 88 / 88 | 73.122 / 73.630% |

Following connected changes improved the outlines even though the exterior alone found the same number of damaged bottles. Checking the label protected logical predictions. Both runs still fell short of the 85% structural target.

## Reproduction

The report refits the previous bottle inspector and checks its pooled metrics and counts. All four other collections decline the check and reuse archived results. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_exterior_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_exterior_42.txt) · [Seed 7 report](shared_exterior_7.txt)
