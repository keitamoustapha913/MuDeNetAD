# Can one network correct component positions across products?

A position error of about ten pixels prevented a strip detector from seeing both edges of a real defect. The [first correction](LANDMARK_BANDS.md#learning-to-correct-a-misplaced-center) learned a separate linear regression on each product's colors. To share the correction across products, we now give a small neural network a map of how well each possible position matches familiar normal components.

## What the network learns

1. The existing detector learns landmarks on each product's normal training images. We take up to four positively scored components per image. The first third of images supply up to 96 reference crops. The rest supply training queries.
2. We move each query center twice by a random amount. The training label is the movement that would undo that shift. We scale distances by the component radius, using the existing three-cell fallback for detectors without a radius estimate.
3. Each crop is three radii across and resized to 24 × 24. We slide a 16 × 16 window across it and compare each window with the middle of every reference crop. We subtract the mean of each channel and normalize the patch before measuring similarity.
4. At each of the 81 positions, we give [ShiftNet](normal_parts/shared_offset.py) four measurements of similarity. These are the mean, standard deviation, maximum and mean of the best eight scores. Three convolutional layers predict weights over the positions. The weighted average gives a continuous displacement. Training minimizes squared error against the known shift.

The network receives no product names, part labels, coordinates in the original image or anomaly annotations. Template selection, crop size and the range of simulated shifts are still hand-designed. The same normal landmark detector supplies all methods with their starting points.

## What transfer means here

The shared fit pools training queries from all five products. For each target, a second fit excludes its queries entirely. The target still supplies a normal landmark detector and a bank of normal examples. Only the displacement network is transferred. We train a matching control on the same four source products by choosing a softmax scale for the strongest template score. A separate ridge regression gets training examples from the target itself.

The [evaluation](normal_parts/shared_offset_check.py) uses two tests on good test images. The first moves positive landmark predictions by independent Gaussian offsets with a standard deviation of 3/16 of a radius on each axis. It measures recovery of the original prediction. The second translates each photograph by three pixels along each axis and runs landmark discovery again. We match the expected number of detections by minimum total distance before scoring, including weak peaks. We measure how closely the displacement of corresponding predictions follows the known camera shift. Neither test establishes absolute center accuracy.

## Results on 575 normal test photographs

All table entries are mean errors as a percentage of one radius. Lower is better. Each cell gives seed 42 / seed 7. We average landmarks within a product, then give each product equal weight. The [archive](normal_parts_shared_offset_results.json) also includes the median, 90th percentile, sample count and a separate normal validation draw.

| Method | Simulated center error | Camera translation error |
|---|---:|---:|
| Uncorrected | 23.46 / 23.47 | 16.37 / 15.16 |
| Best single match | 15.07 / 14.58 | 12.98 / 12.09 |
| Soft match calibrated on four products | 12.24 / 10.66 | 6.16 / 2.86 |
| Ridge regression fitted on the target | **9.36 / 8.97** | 6.46 / 4.51 |
| One network trained on all five products | 10.53 / 9.81 | 6.45 / 3.59 |
| Network trained on the other four products | 11.65 / 10.85 | 5.60 / 3.45 |

The network trained on the other four products reduced both errors on every target at both seeds. A single strongest match sometimes made positions worse, particularly on repeated components. Soft matching beat the transferred network on both averages at seed 7. The local regression was strongest on simulated shifts, where its target-specific training closely matches the evaluation.

| Target excluded from network training | Simulated before | Simulated after | Camera before | Camera after |
|---|---:|---:|---:|---:|
| Juice bottle | 23.30 / 23.30 | 6.72 / 7.13 | 7.72 / 8.40 | 0.94 / 0.84 |
| Breakfast box | 23.40 / 23.40 | 10.16 / 10.39 | 7.62 / 9.05 | 1.55 / 3.69 |
| Screw bag | 23.47 / 23.54 | 12.94 / 13.43 | 28.75 / 23.34 | 12.08 / 3.33 |
| Pushpins | 23.58 / 23.57 | 18.29 / 15.67 | 29.31 / 26.81 | 10.94 / 6.82 |
| Splicing connectors | 23.53 / 23.53 | 10.13 / 7.63 | 8.43 / 8.21 | 2.49 / 2.58 |

The translated views reuse existing test photographs. The variation across seeds on screw bags and pushpins shows why one successful run is insufficient. Product-specific detector training and references are still required. Good alignment does not by itself demonstrate correct anomaly localization or logical reasoning.

## Reproduce the position comparison

Use the repository environment and the same extracted datasets as the five-product benchmark. Keep the product order fixed because it determines the order of the training queries.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.shared_offset_check "$seed" "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.shared_offset_results "$out" | cmp - normal_parts_shared_offset_results.json
python -m normal_parts.shared_offset_results
python -m unittest tests.test_shared_offset
```

## Does the correction help localize real defects?

We used the correction in the breakfast-box strip search. We reran the five landmark fits, trained the two versions of ShiftNet and refit the strip classifiers at each seed. The [evaluation](normal_parts/shared_band_check.py) counted pixels for each accepted strip on all 275 breakfast-box test photographs. The [replay](normal_parts/shared_band_results.py) verifies the original decisions against the previous study and applies the same retry and replacement rules to earlier archived counts.

Only one image changed relative to the original search at seed 42. A small prediction already overlapped strip 036. The correction allowed the classifier to find much more of it. Values in the table are percentages.

| Position correction | Image 036 Dice | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| None | 25.42 | 57.04 | 87.28 |
| Trained on the other four products | 79.54 | 57.65 | 87.42 |
| Shared across all five | 81.23 | 57.66 | 87.42 |
| Local ridge regression | 83.37 | 57.69 | 87.43 |

At seed 7 the original search already detected the strip. Both neural versions preserved every final count, with mean structural Dice of 56.32% and pooled structural Dice of 87.62%. Neither version changed clean or logical predictions at either seed. The four-product result shows some transfer of the position correction to a real defect. Only one affected image supports that conclusion, and development used feedback from this benchmark.

We retained the local regression by default. To use a trained network, pass it as `shift_net` to `BandDetector.learn`. The detector builds its normal template bank locally and leaves the supplied network weights unchanged. The strip classifier and the rest of the detection pipeline still require local training.

To reproduce the [real-image counts](normal_parts_shared_band_results.json), reuse the environment and ordered `roots` array above. The zero-based index 1 selects breakfast boxes for evaluation.

```bash
out=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.shared_band_check "$seed" 1 "${roots[@]}" > "$out/$seed.json"
done
python -m normal_parts.shared_band_results "$out" | cmp - normal_parts_shared_band_results.json
python -m normal_parts.shared_band_results
python -m unittest tests.test_shared_band
```
