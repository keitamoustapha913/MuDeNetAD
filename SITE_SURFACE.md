# Finding a foreign object between normal components

After the [end checks](SITE_TIP.md), the detector sometimes outlined only a bright fragment of an unfamiliar object. In pushpin photograph 050 it found 314 of 1,380 marked pixels. A network trained to trace artificial surfaces found 1,213 and 1,243 in the two runs.

## What changed

The experiment reuses two models trained on altered healthy photographs. The first traces shaded shapes and uses [learned silhouettes](INSERT_OUTLINE.md) to complete familiar outlines. A second network practices on thin, low-contrast textures. It learns a threshold from simulated defects on normal validation images.

If the first model has no proposal, we check the inventory and dividers. For an intact arrangement, we preserve local warnings up to 1.5 times the median component area. For empty or larger predictions we require a strong core covering over half that area at both smoothing scales before recovering its surrounding pixels. This recovered a previously missed dark object in photo 058. We clear unsupported broad warnings only when the narrow model passes the healthy-image check below. This could still suppress genuine damage.

## Pushpin structural Dice

| Step | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous end checks | 67.08% | 64.16% |
| Shaded inserts alone | 70.67% | 67.65% |
| Add silhouette completion | 73.78% | 70.89% |
| Add thin inserts without protecting small warnings | 76.26% | 71.97% |
| Protect local warnings | 76.42% | 73.30% |
| Also clear unsupported broad warnings | 79.20% | 77.33% |

Mean Dice per damaged photo rose from 66.96% / 63.98% to 71.10% / 68.21%. Complete misses fell from 4 / 6 to 3 / 5 out of 81. False alarms fell from three to one out of 138. Logical Dice reached 91.99% in both runs. The other four products were unchanged. Both runs still pass 12 of 15 pooled targets.

## What failed with another initialization

Changing only the narrow network to seed 13 caused ten false alarms and lowered structural Dice to 38.07% / 38.18%. Even on healthy validation photographs, its strongest 11 by 11 region had a positive average score (+2.90 compared with −0.02 and −1.05). We now skip narrow corrections and clearing when this score exceeds zero. This retained 73.78% / 70.89% in the swap experiment. It does not constitute a third full training run.

The decision rules were designed after reviewing benchmark failures. These comparisons describe development performance. They cannot establish generalization to unseen products or seeds.

## Reproduction

Run `python -m normal_parts.site_surface_results` from the repository root to replay the paired comparisons and the narrow model swap. The stationary route selects the applicable collection from the normal references recorded by the previous stage. Only evaluation uses the annotated pixel counts.

For fresh component fits, repeat the following commands with seeds 42 and 7, using separate existing output directories for each model.

```sh
python -m normal_parts.component_completion_check 42 ROOT OUTLINE_DIR --stage outline
python -m normal_parts.calibrated_insert 42 ROOT NARROW_DIR
```

Compare each report's images with the corresponding seed in `normal_parts_insert_outline_results.json.xz` and `normal_parts_calibrated_insert.json.xz`. Each entry records the marked area and the intersection and predicted area for each nonempty candidate.

Fresh fits matched all 310 image records for each of the two models at each seed, totaling 1,240 comparisons. This verifies candidate counts, not pixel-for-pixel identity.
