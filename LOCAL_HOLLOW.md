# Finding punctures that resemble ordinary dimples

Of 59 complete structural misses, 34 were breakfast boxes. Several small holes in fruit looked very much like the dark center of a normal stem. I wanted to know if a network could learn the difference by looking outward from each dark spot. The earlier [spot classifier](normal_parts/spot_context.py) searched only a handful of locations inside detected objects. Here we search the full image, using the same procedure on all five products.

## How the network learns

Each candidate is a local peak in the difference between average brightness nearby and smoothed brightness at the center. We sample six circles around each candidate. The network sees color, variation around each circle and differences along rays between circles. Sampling at fixed radii and summarizing measurements are engineering choices. The two hidden layers learn which combinations are unusual.

We generated 7,000 synthetic examples per training start by darkening irregular patches on normal crops. The first experiment sampled each crop at its geometric center. In the revised procedure we run the candidate search on the edited crops too, retaining an example if a candidate is within six pixels of the center. This changes both the sampling position and the training population. Each update emphasizes the 128 hardest of 1,024 normal spots alongside 128 simulated examples.

Each of four networks must score the **same location** above its own maximum across normal training and validation spots. If several locations pass, we use the one with the largest minimum margin. We only act when the earlier prediction is empty. The network sees neither the product name nor the test masks.

## What made a difference?

These comparisons use the same connected color mask, with no learned outline yet. Out of 90 damaged breakfast boxes and 102 good ones we saw the following.

| Training starts | Synthetic sample location | Cutoff from | Complete misses | Good photos flagged |
|---|---|---|---:|---:|
| Previous system | — | — | 34 | 2 |
| 42, 7 | Crop center | All normal | 33 | 2 |
| 42, 7 | Contrast peak | All normal | 32 | 3 |
| 13, 31 | Contrast peak | Validation | 32 | 4 |
| 13, 31 | Contrast peak | All normal | 32 | 2 |
| All four | Contrast peak | Validation | 32 | 3 |
| All four | Contrast peak | All normal | 32 | 2 |

Agreement alone still allowed an alarm on good box 064 with validation cutoffs. The full normal reference rejected that candidate. These results informed rule selection.

## Learning the outline

The color mask often stops at the darkest pixels. A second network learns to predict the original simulated region, using distance from the detected center and each pixel's contrast with the center and outer neighborhood at three scales. We keep connected predictions touching the central five by five pixels.

| Breakfast-box prediction | Pooled structural Dice | Mean structural Dice per damaged photo |
|---|---:|---:|
| Previous system | 87.057% | 46.483% |
| Disk of radius 16 | 87.046% | 47.388% |
| Connected color mask | 87.067% | 47.323% |
| Color mask with four-pixel margin | 87.068% | 47.627% |
| Learned outline, start 42 | 87.072% | 47.697% |
| Learned outline, start 7 | 87.072% | 47.725% |

With outline start 42, box 060 had 299 correctly marked pixels out of 506, with 397 predicted. Box 071 had 164 out of 550, with 212 predicted. The second recovery is partial. A detector that chooses only one spot can miss another damaged area in the same picture.

## Five-product replay

We refit the four spot models separately on each product. The earlier predictions came from saved pixel counts. No previously silent image on the other four products passed the full cutoff, as verified by replaying a nonempty disk for every accepted center. Only breakfast boxes therefore required a pixel outline evaluation. The integrated entry point is `normal_parts.hollow_extent.HollowInspector`.

In the fresh screw-bag comparison, pooled structural Dice went from 86.376% to 86.385% with outline start 42. Mean structural Dice rose from 66.449% to 66.702%. The first screw-bag group improved from 86.449% to 86.457% pooled and 66.560% to 66.813% mean. Both retained all 15 pooled targets, zero complete logical misses, and 12 false alarms on 575 good photographs. Complete physical misses fell from 59 to 57 out of 432.

A repeat on breakfast boxes with detector starts 1042, 1007, 1013 and 1031 gave the same two recoveries and the same pixel counts for each of the two outline starts. Only the detector starts changed in this comparison.

The same benchmark guided this development. Two recoveries provide limited evidence. Neither an independent test set nor a full retraining of the previous stages was used.

## Reproduction

Run from the repository root in the project Python environment. The first two commands use the archived counts and tests. The remaining commands regenerate the evaluations.

```sh
python -m normal_parts.local_hollow_results
python -m unittest tests.test_local_hollow tests.test_path_shift tests.test_filament tests.test_attachment_extent
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d)
box=.artifacts/cross/breakfast_box
python -m normal_parts.local_hollow_check "$out" "$box" .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle
python -m normal_parts.local_hollow_check "$out" "$box" --controls
python -m normal_parts.hollow_extent_check "$box" "$out/extent.xz"
python -m normal_parts.hollow_extent_check "$box" "$out/repeat.xz" 1042 1007 1013 1031
python -m normal_parts.local_hollow_results "$out"
```
