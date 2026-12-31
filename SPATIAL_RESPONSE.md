# Learning how normal responses vary by position

The [dense predictor](DENSE_PASTE.md) found many pasted objects but often preferred an ordinary part of a real photograph. A bright response may be common in one location and exceptional elsewhere. This experiment asks whether comparing each response with earlier normal photographs of the same location helps.

## Experiment

One shared network is trained on all five normal training sets with synthetic edits. The [position model](normal_parts/spatial_response.py) estimates the mean and variance of each channel at every grid location from the first 64 unedited training photographs in filename order for each product. It adds a tenth of each channel's spatially averaged variance and a small constant to the local variance to stabilize regions with little variation. The reference needs consistent camera positioning. No product coordinates or component labels enter the model.

We compare three representations.

- **Input** uses color and local contrast before the network.
- **Hidden** uses the twelve features just before the network's final prediction. This and the input comparison use the same quarter-resolution grid. The score is the root mean square of the standardized channel differences, so both increases and decreases can count.
- **Logit** uses the network's final score at half resolution. It measures an increase above the expected response in units of local variation.

We smooth each score map and take the connected region above half its peak containing the strongest point. For a nonpositive peak the cutoff is just below the peak. The original dense baseline retains its earlier region rule. Each method must beat its own largest peak on the unedited normal validation photographs of that product. Means include zeros for rejected defects.

Two controls probe the origin of any improvement. The shifted comparison moves the normal reference by half the image height with wraparound. It preserves the reference values while breaking their correspondence to the photograph. The random comparison uses the same hidden architecture at initialization with default batch normalization statistics. The random network gets its own fitted position model and normal validation limit. The input comparison checks how much can be achieved without the network.

## What improved

Each entry reports seeds 42 / 7 as percentages. **Proposal Dice** is the mean over all 432 structural defects before rejection. It assumes a region must be returned even for a normal image. **Image AUROC** measures how often a structural defect scores above a clean photo, with half credit for ties. We compute this separately for each product and average the five results equally.

| Method | Structural proposal Dice | Structural image AUROC |
|---|---:|---:|
| Original dense network | 7.78 / 4.89 | 64.55 / 62.66 |
| Input | 8.02 / 8.02 | 62.39 / 62.39 |
| Logit with shifted reference | 5.64 / 4.83 | 55.02 / 58.65 |
| Logit with matched reference | 8.90 / 6.81 | 63.69 / 62.84 |
| Random hidden features | 6.48 / 6.25 | 61.29 / 57.36 |
| Trained hidden features with shifted reference | 8.40 / 6.61 | 56.45 / 62.77 |
| Trained hidden features with matched reference | **11.69 / 8.32** | **66.51 / 66.39** |

At both seeds the trained hidden representation with matching positions produced better structural proposals than the shifted or random controls. The margin over the input comparison was small at seed 7. On the 575 simulated insertions, the matched hidden features scored 50.16% / 46.81% proposal Dice versus 39.97% / 41.01% for the original predictor.

## What happens after rejection

A high score on one normal photograph can suppress many candidates. For example, the top two normal validation peaks for juice bottles were 7.15 and 4.56 at seed 42. We compared the highest, second-highest and fourth-highest validation scores as cutoffs. The joint decision standardizes the original and hidden peaks separately using their validation means and standard deviations and averages them. Its cutoff is the maximum of these averages on the same validation photographs. It keeps the hidden mask. The two peaks need not occur at the same location.

| Decision | Structural mean Dice | Logical mean Dice | Clean alarms out of 575 |
|---|---:|---:|---:|
| Original predictor | 5.30 / 4.08 | 0.40 / 0.06 | 17 / 55 |
| Hidden, maximum | 2.90 / 2.27 | 1.57 / 3.26 | 12 / 10 |
| Hidden, second-highest | 5.50 / 2.61 | 3.15 / 4.28 | 30 / 31 |
| Hidden, fourth-highest | 6.57 / 4.12 | 3.91 / 4.60 | 54 / 48 |
| Joint decision | 5.32 / 4.79 | 2.04 / 3.89 | 28 / 20 |

The joint decision raised structural image AUROC to 69.09% / 67.48%. At seed 42 it raised the number of clean alarms relative to the original predictor. All figures above describe the experimental branch alone. In a separate replay on earlier empty masks, the joint decision added 28 / 20 clean alarms and **no new overlapping defect masks**. Even before calibration the matched hidden proposal overlapped none of the previously empty structural cases at seed 42. Lowering the threshold alone cannot resolve this. The earlier full detector remains unchanged.

The threshold comparisons were prompted by benchmark errors. Results are retrospective. Both the shared network and position profiles use target-product normal photographs. The study does not demonstrate generalization to an unseen product.

## Reproduce

Run from the repository root in the five-product environment. The model uses the previous synthetic training schedule and product order. The [collector](normal_parts/spatial_response_check.py) also accepts a locally trained state dictionary via `--checkpoint`. The [audit](normal_parts/spatial_response_results.py) compares original scores and pixel counts with the earlier [dense study](normal_parts_dense_paste_results.json.xz), verifies calibration maxima and checks that input scores and counts agree across trained and random fits.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
mkdir "$out/trained" "$out/random"
for seed in 42 7; do
    python -m normal_parts.spatial_response_check "$seed" "${roots[@]}" > "$out/trained/$seed.json"
    python -m normal_parts.spatial_response_check "$seed" "${roots[@]}" --random-weights > "$out/random/$seed.json"
done
python -m normal_parts.spatial_response_results "$out" | cmp - <(xz -dc normal_parts_spatial_response_results.json.xz)
python -m normal_parts.spatial_response_results
python -m unittest tests.test_spatial_response tests.test_dense_paste
```

We retrained the shared network at both seeds. The original prediction records matched the earlier archive. Two passes using the same fitted weights reproduced all real and simulated test records and validation limits exactly. Random weights were initialized separately at each seed and repeated. The [archive](normal_parts_spatial_response_results.json.xz) contains scores, pixel counts and validation peaks. Earlier full-detector decisions were replayed from counts.
