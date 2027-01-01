# Can an inspector learn the wrong scale from healthy parts?

The [surface cascade](CONTEXT_MASS.md) missed all 9,439 annotated pixels in screw bag 075 in both runs. In 063 it highlighted a different region, missing all 6,073 annotated pixels. Both contain oversized parts. The largest errors were ranked by missed plus extra pixels in the [per-photo counts](context_errors_results.txt). We examined test failures, so this is a retrospective development experiment.

## Learning without manual outlines

The existing moving motif search ran on normal training photos of all five products. Only screw bags qualified. The search found four repeated components per training photo. We sampled around the peaks on a grayscale grid with long side 192. We used the median crop's contrast against its border and Otsu thresholding to estimate an 88-pixel footprint. Neither part names nor manual coordinates entered the fit.

Half the training patches stay intact. The other half receive a randomly rotated and relit copy of a discovered part, enlarged by a factor sampled between 1.55 and 3. A small convolutional network learns to segment the transferred footprint. We compare pasting at the original scale and a separate template search over enlarged median crops. The latter uses normalized correlation and projects the median footprint. Each method must exceed its largest score on the 60 healthy validation photos. For the network we score each connected positive region by summed logits and keep the strongest.

At 400 steps the enlarged model was sensitive to initialization. Giving its predictions priority lowered structural Dice from 29.58% to 17.14% at seed 42 and raised it from 38.34% to 40.49% at seed 7. The original-size control gave 28.78% and 37.67%. The changed scale also changes the size of the training mask, so this control cannot isolate the cause of the difference.

We compared six checkpoints at 200-step intervals using 64 new synthetic insertions and 64 unchanged crops on healthy validation backgrounds. The exercise reuses training parts and the validation backgrounds also supply the alarm cutoff. Pooled synthetic Dice selects the checkpoint independently for each fit. This comparison changes both training duration and selection.

## What improved

Both runs selected step 1,200, the last checkpoint. Synthetic Dice was 68.30% and 70.29%. The evidence supports longer training in this experiment. It does not show that checkpoint selection beats always using 1,200 steps.

Each row gives seed 42 followed by seed 7. We evaluated 341 screw bags including 82 physically damaged and 122 healthy. The full five-product hybrid benchmark is unaffected.

| Scale review | Structural Dice | Mean per damaged photo | Correct overlap of 82 | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous cascade | 29.58 / 38.34 | 18.26 / 20.52 | 25 / 26 | 0 / 0 |
| Template priority | 31.62 / 33.49 | 19.17 / 20.36 | 26 / 26 | 4 / 4 |
| Selected network priority | 33.29 / 41.44 | 19.50 / 21.69 | 27 / 27 | 1 / 0 |
| Confirmed, empty masks only | 35.02 / 38.34 | 19.36 / 20.52 | 26 / 26 | 0 / 0 |
| Confirmed, network priority | 38.18 / 41.44 | 20.34 / 21.69 | 27 / 27 | 0 / 0 |

Confirmation requires the template score to clear its healthy limit and the template mask to overlap the neural outline. For priority mode, any confirmed neural outline replaces the existing mask. Both methods share the learned crops, so agreement is correlated. The repeated fits reproduced the selected checkpoint scores and cutoffs. The template and network shared 3,204 to 6,110 predicted pixels on each of the six comparisons.

| Photo | Previous Dice | Confirmed priority Dice |
|---|---:|---:|
| 061 | 88.71 / 87.04 | 81.17 / 89.26 |
| 063 | 0 / 0 | 88.42 / 88.57 |
| 078 | 0 / 86.95 | 90.25 / 92.15 |

Logical predictions remained unchanged. Combined Dice rose from 83.49 / 83.58 to 83.59 / 83.65. One outline regressed on 061. The largest miss, 075, remained unresolved and 55 physically damaged bags still had zero correct overlap in both runs. These gains depend on three large examples. They do not establish reliable recovery of small defects or transfer to other product categories.

## Reproduction

Use the vision environment. The scan reports the learned footprint area for eligible collections. The cascade command exports prior counts. The last two training commands save the selected proposals and independently refit the network and measure candidate overlap. Each comparison triple records template area, intersection and neural area. The report checks both areas against the proposals and preserves earlier counts on untouched photographs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
python -B -m context_zoom_check --scan ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}
python -B -m context_cascade_check "$root" --counts | cmp - context_errors_results.txt
python -B -m context_zoom_check "$root" | cmp - context_zoom_results.txt
python -B -m context_zoom_match_check "$root" | cmp - context_zoom_match_results.txt
for s in 42 7
do
    python -B -m context_zoom_fit "$root" "$s" | cmp - "context_zoom_fit_$s.txt"
    python -B -m context_zoom_verify "$root" "$s" | cmp - "context_zoom_verify_$s.txt"
done
python -B -m context_zoom_report
python -B -m unittest tests.test_context_zoom
```

For live use, call ScaleReview.train with the healthy training and validation images and seed. If it returns a model, call refine(image, prior, replace=True) for confirmed priority. The default protects all existing masks. The model still relies on engineered peak discovery, scale ranges and outline selection.
