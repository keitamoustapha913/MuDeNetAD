# Which surface changes can a healthy component explain?

The [earlier surface model](SITE_BRUISE.md) learned from artificial damage. It missed some real surface changes on moving fruit. We tested whether a network could learn the range of normal textures directly from healthy examples.

## Choosing the center detector

The existing [component detector](SITE_CROWD.md) checks for recurring regions and a reliable count. Only breakfast boxes qualified across the five products. Both fits found three centers and a typical radius of 64 pixels. They sometimes centered their crops differently. One fit included enough surrounding material in the crops to raise the normal error limit and lose useful detections.

We compared the weakest accepted validation center with the strongest extra candidate from normal training and validation. We divided the gap by the standard deviation of the accepted validation scores. The gaps were 2.12 and 6.59 for seeds 42 and 7. We selected seed 7 for both runs. This decision uses healthy scores, although benchmark errors informed the design.

## Reconstructing texture

Each component crop is resized to 96 by 96 pixels. At every third pixel we measure brightness and two color channels, plus their means and standard deviations across four neighborhood sizes. We scale the resulting 27 measurements by their normal variation and correlations.

A small autoencoder compresses the measurements to eight numbers and reconstructs the original values from a noisy input. It trains on healthy interiors. When the reconstruction differs from the observed measurements, we smooth the squared errors and compare the strongest interior response with the largest healthy validation response. We require center confidence at least as high as the weakest accepted validation center.

The search covers the central half of the learned radius. We follow the connected region above one quarter of the peak score, allowing the outline to extend farther than the search area. We only fill empty predictions. This can recover small damage but cannot fix an existing warning on the wrong part.

## Why require agreement?

Four networks trained with seeds 42, 7, 13 and 31 vote on each pixel. We keep pixels supported by at least two networks. A repeat with 17, 23, 37 and 53 recovered the same photos. Both groups share the same center detector, training data and validation data.

| Decision on the first incoming run | Recovered damaged boxes | New healthy alarms | New warnings with no overlap on damaged boxes |
|---|---:|---:|---:|
| Statistical distance from healthy measurements, selected centers | 0 | 0 | 0 |
| Any one of four networks | 4 | 2 | 1 |
| At least two | 4 | 0 | 0 |
| At least three | 3 | 0 | 0 |

With the two-vote rule, expanding the search radius from eight to ten cells on the 32 by 32 grid recovered three boxes in the first ensemble and two in the repeat. The wider search admitted more variation near component edges during calibration. The search radius, training settings, projection rule and vote requirement were selected during retrospective development.

| Damaged box | Marked pixels | Predicted pixels | Overlap | Dice | Repeat Dice |
|---|---:|---:|---:|---:|---:|
| 047 | 2,391 | 3,371 | 1,788 | 62.06% | 62.67% |
| 057 | 1,979 | 2,271 | 1,478 | 69.55% | 70.90% |
| 059 | 823 | 2,401 | 812 | 50.37% | 52.59% |
| 067 | 2,029 | 2,250 | 1,168 | 54.59% | 57.56% |

The second incoming run already had a warning on 059. It therefore gained three recoveries. These outlines are approximate. On 059 the new mask covered nearly all marked pixels but also included 1,589 unmarked pixels.

## Five-product audit

Complete physical misses fell from 48 in both runs to 44 and 45 of 432. Mean Dice per damaged box rose from 48.90% / 52.41% to 51.53% / 54.48%. No logical or healthy predictions changed. The 15 pooled targets still passed. These comparisons use stored counts for earlier stages and need independent evaluation.

## Reproduction

The first two commands verify the original single-model controls. The next two check the healthy center choice and both ensembles. The final command replays the comparisons and checks annotation areas. The live entry point is `Consensus.learn(train, val)` in [site_manifold_vote.py](normal_parts/site_manifold_vote.py). If discovery succeeds, call `refine(image, prior)` on its result.

```sh
roots=("$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS")
python -m normal_parts.site_manifold_check 42 "${roots[@]}"
python -m normal_parts.site_manifold_check 7 "${roots[@]}"
python -m normal_parts.site_manifold_pair_check "${roots[@]}"
python -m normal_parts.site_manifold_vote_check "${roots[@]}"
python -m normal_parts.site_manifold_results "${roots[@]}"
```
