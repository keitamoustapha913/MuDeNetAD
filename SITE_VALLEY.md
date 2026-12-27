# Does one dark region split into two?

The [earlier spot review](SITE_PIT.md) treated two dark centers more than 16 crop pixels apart as separate. That decision breaks down when a long mark has two dark ends or when two small holes are close. We tested whether the brightness between the ends can answer this question without a distance cutoff.

## One network trained across products

For the primary comparison we sampled one random patch per healthy training photo from bottles, bags, pins and connectors. None of the 1,427 patches came from breakfast boxes. For each of four lines per patch we created two versions. One darkened both ends and the other also darkened the middle. Both have the same endpoints and spacing. This gave 11,416 labeled examples per training start without real defect masks.

The network sees 17 brightness samples. We subtract the straight line between the endpoint brightnesses, scale by the mean brightness and sort the differences. Sorting lets the brightest part of the gap fall anywhere along the line. A small neural classifier predicts whether the ends are separate. It receives neither product identity nor distance.

On real crops the strongest dark center is compared with the other candidates in order of contrast. We keep the strongest partner the network considers separate. This also changes how competing candidates are handled. The earlier rule suppressed a candidate near any stronger center. The new comparison only tests the partner against the strongest center.

## A separate test with rendered shapes

For validation we drew two disks or a single continuous mark on healthy photographs, blurred the image, then sampled the line. Training edited line values directly. Each comparison uses known endpoints. There are 2,739 matched pairs, giving 5,478 decisions. These are correlated simulations on existing validation photos. A distance-only decision always gets exactly half correct by construction. A stronger control uses the largest brightness difference along the line, with its threshold selected for classification accuracy on simulated training examples.

| Training start | Distance alone | Peak brightness difference | Network |
|---|---:|---:|---:|
| 42 | 50% | 73.31% | 79.21% |
| 7 | 50% | 74.21% | 79.37% |
| 13 | 50% | 75.12% | 78.08% |
| 31 | 50% | 74.21% | 78.71% |

## Rotating the omitted product

We repeated training with each product omitted in turn. Each row averages the same four seeds on a fixed set of simulated validation examples for that product. Each fit used only healthy backgrounds from the other four products. The brightness control used the same training examples. The network scored higher in all 20 paired comparisons.

| Product omitted from training | Decisions per start | Peak brightness difference | Network |
|---|---:|---:|---:|
| Juice bottle | 970 | 76.83% | 79.10% |
| Breakfast box | 1,114 | 78.99% | 83.10% |
| Screw bag | 1,078 | 77.32% | 83.93% |
| Pushpins | 1,238 | 72.88% | 77.28% |
| Splicing connectors | 1,078 | 67.83% | 69.18% |
| All decisions | 5,478 | 74.70% | 78.50% |

Sampling uses an independent random stream for each source collection in this rotation, so even the box row uses different training patches from the first experiment. These percentages measure the classification of simulated shapes at known positions. They cannot be interpreted as pixel Dice or as the chance of finding a defect in a new photograph.

## Real defect localization

The pairing network is shared. The original component detector, spot networks and contrast limits still learn locally from healthy examples. Only breakfast boxes qualified for this stage in the [five-product comparison](FIVE_PRODUCT_PROGRESS.md). A healthy example with two nearby minima caused some early variants to raise the normal limit and lose the warning on damaged box 071. A version with more uniformly dark simulated connecting regions performed better on synthetic data but lost that warning in two starts. The retained configuration varies the darkness of the connecting region more widely. This choice used benchmark feedback.

Using the existing healthy landmark detector, we refit the spot classifiers with seed 42 and checked pairing starts 42 and 13. For spot seed 7 we checked starts 7 and 31. Across 275 real box photos all four combinations reproduced the earlier per-photo marked, predicted and overlapping pixel counts for all six options. The limit remained 0.64891. Box 071 retained 69.38% Dice. Equal counts do not guarantee identical masks. The evidence supports replacing the distance check here, with no measured improvement in real Dice.

This experiment tests a single relationship. Candidate discovery, crop sizes, search limits, contrast calibration and outline construction still involve hand-designed decisions. The new network cannot establish transfer of the entire detector to new products.

## Reproduction

The first argument identifies the product omitted from the primary network fit. The remaining four supply healthy patches. The optional rotation trains four separate starts for each omitted product with one independent patch sampling stream per dataset. Verification refits the local detectors and checks all six archived sets of per-photo counts for the qualifying product. Earlier stages are unchanged.

```bash
roots=(.artifacts/cross/breakfast_box "$HOME/Downloads/juice_bottle" .artifacts/cross/screw_bag .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_valley_check "${roots[@]}" --rotate --verify
python -m unittest tests.test_site_valley tests.test_site_pit
```

For inference, fit the shared classifier with `examples` and `fit` in [site_valley.py](normal_parts/site_valley.py). Pass it to `learn(train, val, seed, net)` for each product. If a review is available, use its `refine(image, prior)` in place of the earlier spot review.
