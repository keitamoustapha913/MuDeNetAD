# Can the network learn where materials belong?

The [color and detail comparison](SITE_HIDE.md) left 32 logical misses on breakfast boxes. Some of these photos show full compartments with an unusual mixture. We tested whether a network trained to guess patch locations could discover regions where the normal composition is stable.

## Learning regions from normal photos

Each patch describes color and texture at two scales. A neural network guesses which of 64 coarse positions supplied it. The network sees the patch measurements alone. Its training target is the position where we sampled the patch. We then average predictions at each location across all good training photos. Positions that repeatedly look alike should produce similar guesses even if individual pieces move.

We cluster these average probability vectors into six groups, smooth membership and keep connected regions covering 4% to 60% of the image. The group count and area limits are engineering choices. No product names or supplied compartment boundaries enter the algorithm. The same procedure fits a separate network for each of the five collections.

## Measuring a mixture

Within each discovered region, we cluster normal patch measurements into twelve representative appearances. A patch can contribute to multiple appearances according to its distance from them. For every image we measure how common each appearance is and how strongly it concentrates in small neighborhoods. We compare four scores.

1. Joint change in the amounts, allowing patterns to vary together.
2. Joint change in local concentration.
3. Largest shortage of a single appearance.
4. Largest individual change in either direction.

We divide each score by its largest value on good validation photos for the same region. The highest relative score proposes its region as the outline. The replay compares different margins above the validation maximum and checks whether both training starts must agree that a photo is unusual. They may disagree about the region. All comparisons retain earlier nonempty warnings unless stated otherwise.

## Results on 1,568 photographs

We retained the joint amount comparison for follow-up. Both trained networks must exceed 1.5 times their own largest healthy validation score, and the stronger relative score supplies the region. At a margin of 1.25, the unrestricted comparison added six good-photo alarms per run. At 1.5 it added none. Applying the broad region proposal to a damaged pushpin tray recovered some overlap but reduced pooled physical Dice for trays from 23.98% / 22.55% to 14.51% / 13.25%. We therefore also tested limiting the new check to the existing spatial route, preserving both inventory routes. These choices used benchmark feedback.

Pairs below are the earlier detector starts 42 and 7. Both use the same pair of mixture networks. These are development results with reused test photos.

| Measure | Previous experimental detector | All routes | Spatial route only |
|---|---:|---:|---:|
| Logical Dice (%) | 73.32 / 73.30 | 74.20 / 74.16 | 74.20 / 74.16 |
| Mean logical Dice (%) | 54.42 / 54.30 | 55.96 / 55.94 | 55.96 / 55.94 |
| Physical Dice (%) | 28.26 / 30.84 | 41.29 / 43.38 | 41.99 / 44.22 |
| Mean physical Dice (%) | 17.40 / 19.23 | 18.88 / 20.71 | 18.88 / 20.71 |
| Combined Dice (%) | 69.74 / 69.96 | 71.33 / 71.52 | 71.44 / 71.65 |
| Logical misses | 117 / 117 | 107 / 106 | 107 / 106 |
| Physical misses | 288 / 280 | 278 / 270 | 279 / 271 |
| Good photos flagged | 19 / 22 | 19 / 22 | 19 / 22 |

On breakfast boxes, logical Dice rose from 56.72% / 56.93% to 61.17% / 61.30%. Mean logical Dice rose from 38.25% / 37.96% to 48.65% / 48.35%. Both starts recovered ten missed logical and nine missed physical defects. One additional logical bottle was recovered in the second run. Only one of the eleven box examples 003 through 013 was recovered. The large improvement in pooled physical Dice reflects a few large affected regions. The low mean per damaged photo still points to a serious limitation.

## Reproduction

Run `python -m normal_parts.site_mix_check` with the five product directories, then `python -m normal_parts.site_mix_results`. The latter combines the new masks with archived earlier counts. The live wrapper `site_mix.spatial_inspect` uses normal training and validation photos to choose the route. An independent refit of the mixture stage on all 275 box test photos matched the first replay's 19 added areas and overlaps. Nonempty incoming masks were represented by occupied placeholders and checked for preservation. The main inspector is unchanged.
