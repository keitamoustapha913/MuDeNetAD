# Learning to redraw a rough warning

In the two [shared inventory runs](COLOR_ABUNDANCE.md), damaged bag 068 had 4,985 marked pixels. Each run found 1,562. On bag 072 both covered 957 of 984 marked pixels, but their warnings extended over 3,870 pixels or more. Both are examples where finding the right object and drawing its boundary are separate problems.

We use a brightness threshold estimated from normal photos to collect connected regions. We vary the brightness, orientation and scale of each region, then distort its outline with a smooth random field. The network receives the color image and this rough outline. Its task is to recover the original region. The training mask is an estimate based on brightness. It can include multiple touching parts or omit dark material.

At inspection time we center the crop on the earlier warning and scale it by the square root of the highlighted area. We average predictions over four orientations. We skip empty, widely separated and very large warnings. This network can refine existing predictions but cannot find an entirely missed defect. The training and inference procedures use no product coordinates. The current experiment is restricted to the mobile inventory route.

## Reproduction

Use an existing output directory and set ROOT to the screw-bag data. The two full inspector fits save packed masks in sorted image path order. Evaluation verifies each against the original area and overlap counts before measuring the new outlines.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 42 7; do
    python -m normal_parts.warning_cache "$ROOT" "$s" "$OUT/$s.bin.xz"
done
for s in 42 7 13 31; do
    python -m normal_parts.prompt_outline "$ROOT" "$s" "$OUT/$s.pt"
done
python -m normal_parts.prompt_check "$ROOT" "$OUT" normal_parts_prompt_outline.json.xz
python -m normal_parts.prompt_results
python -m unittest tests.test_prompt_outline
```

The replay screens expansion, trimming, either change and a stricter overlap requirement at three probability cutoffs. The first three require at least half the smaller area in common. The stricter option requires intersection over union of at least one half. These comparisons use the same test images that motivated the experiment.
