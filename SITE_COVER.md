# Finding physical defects that hide normal texture

The [five-product audit](SITE_AUDIT.md) found more complete physical misses in breakfast boxes than in the other four products combined. Some damaged areas looked smoother than the surrounding food. The previous detector left the entire photo blank.

We reused a neural classifier trained with simulated texture loss on normal images. We measure how unusual the response is compared with nearby healthy examples. At the same spot, both the amount of fine detail normally present and its strength relative to local contrast must support a warning. Each score must exceed its own normal validation maximum. We outline the connected region near that spot and preserve every existing nonempty prediction.

## Which products benefit?

Applying this check everywhere increased healthy alarms from 9 to 27 and 18 in seeds 42 and 7. A second experiment simulated contrast reductions on validation photos. Some healthy pushpin locations responded every time, while one recovered defect location responded on only 6 of 62 boxes even for the strongest change. Sensitivity to simulated changes alone could not distinguish these cases.

We therefore kept the check within the existing material analysis path. It requires a spatial layout, one learned appearance group and at least two discovered regions. Only breakfast boxes qualified here. The rule uses normal images and was chosen after reviewing benchmark outcomes. Its value on new products is unknown.

| Breakfast box structural localization | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled Dice | 86.19% → 86.71% | 85.92% → 86.32% |
| Mean Dice per damaged photo | 34.87% → 37.45% | 38.76% → 40.36% |
| Complete misses out of 90 | 44 → 41 | 40 → 38 |

Both runs recovered photos 004 and 037. Seed 42 also recovered 026, which seed 7 already flagged. Across all five products the two runs still flagged 9 of 575 healthy photos each. All 15 pooled targets held. This is a small improvement on a development benchmark with many missed defects remaining.

## Reproduction

Run `python -m normal_parts.site_cover_results` to compare unrestricted controls and replay the selected changes using saved pixel counts. Run `python -m normal_parts.site_cover_check "$BOX"` to fit both seeds and compare proposals against the archive. Additional category directories can be supplied. The rejected contrast experiment is recorded in `normal_parts_site_rehearse.xz` with validation response fractions for contrast multipliers 0.35, 0.50 and 0.65 at joint proposal peaks. Earlier stages still use archived counts.
