# How far can a broken part extend?

The [path detector](SITE_AXIS_PATHS.md) sometimes reconstructed a missing pushpin tip all the way through a tray divider. It already had two useful estimates from healthy images. One describes the region occupied by each component. The other describes the shape and typical width of the component. The missing-piece calculation ignored the first estimate.

## Constraining a reconstruction

Assign the visible fragment to the learned region containing most of its pixels. Clip the proposed missing part to that region. Because the boundary between two estimated regions can be slightly misplaced, also allow a displacement along the fitted component axis by half the median width of the healthy template. In photo 018 a tip points across a divider. In 019 it runs nearly parallel to one. The directional allowance keeps more of the first warning and less of the second.

A short fragment can fit either end of the template. We increased the weight of evidence for a visible extension from 0.3 to 0.4. This corrected the direction of case 007 in seed 42. A weight of 0.6 reduced performance in both replays.

Only reconsider nonempty warnings smaller than two template areas. Preserve warnings with at least half their area on the visible fragment. That avoids replacing a color warning in 029. The replacement must intersect the existing warning. If template coverage lies between 80% and 100% of the healthy validation median, require more overlap with the proposed missing part than with the visible fragment. This recovered the broken end in 024. At or above the median, keep the existing prediction.

## Pushpin results

Each pair shows seeds 42 and 7. These are paired replays on the same 310 photos per run.

| Review | Pooled structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous | 83.829 / 84.491% | 76.785 / 77.811% |
| Clip original strong break warnings with four pixels of tolerance | 84.396 / 85.091% | 77.351 / 78.393% |
| Review direction and coverage with three pixels of tolerance | 84.965 / 85.330% | 78.258 / 78.989% |
| Use directional tolerance from the template | 85.059 / 85.415% | 78.402 / 79.122% |

The final review changed structural cases 018, 019 and 024 in both runs and 007 in seed 42. It left logical and healthy predictions unchanged. It still missed three of the 81 damaged photos in each run. Refitting the review using the existing learned templates and normal validation photos reproduced all prototype masks. Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on pushpins omitting `--color-fringe`, with and without `--site-completion`, keeping `--break-check` enabled.

The first pooled result clears 85% by only 0.059 percentage points. The region and component template are estimated from normal photos. Matching, overlap rules, tolerance and the extension weight remain engineered. We explored area factors, weights and margins using these benchmark errors. This is a retrospective result.

## Sensitivity to individual photos

We removed one photo at a time from the structural pixel totals, including the 138 healthy trays. Without retraining, the score dropped to 85% or below in 21 of 219 removals at seed 42 and one at seed 7. Removing structural case 059 gave the lowest scores, 84.607% and 84.982%. The threshold crossing is fragile.

Fresh training and evaluation at both seeds reproduced the aggregate pixel counts for the compartment review. The runs started before adding the disjoint-warning guard. A replay with that guard kept every mask unchanged.
