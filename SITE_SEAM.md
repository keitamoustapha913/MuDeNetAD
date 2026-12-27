# Finding where torn packaging used to end

After the [contour checks](SITE_CONTOUR.md), the next large errors included tears that ran into the background. We reused the [silhouette network](STABLE_OUTLINE.md) trained to fill artificial gaps. Only the screw bags passed the normal silhouette stability check. We estimated the missing outer edge from intact sections on either side, followed connected gaps up to that edge and included rough pixels identified by a network trained on synthetic changes in texture.

The [earlier area check](OUTLINE_REPAIR.md) accepted replacements within a factor of 1.5 of the previous area. In photo 004, the first run highlighted only 324 pixels. The detected opening alone covered 536 pixels. Requiring similar areas would have kept the undersized warning. We now also accept a replacement if the opening reaches an edge we could reconstruct and the opening alone exceeds the prior area. This heuristic can still confuse two nearby defects. We leave empty predictions unchanged.

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Before | 83.4874% | 83.7186% |
| Require similar areas | 84.789% | 84.975% |
| Allow larger edge gaps | **85.2487%** | **84.9745%** |
| Use transposed images for roughness | 84.966% | 84.694% |
| Average original and transposed evidence | 85.293% | 84.943% |
| Require both responses | 85.175% | 84.920% |
| Accept either response | 85.039% | 84.754% |

Transposing the input added computation and gave mixed results. We kept the original roughness network with its existing reflection averaging. Eleven structural masks changed in each run. On 004 the first run recovered 1,434 of 1,677 marked pixels, up from 242. The two runs still missed six defects each. Other products and logical scores stayed unchanged.

Fresh normal fits reproduced the original candidate counts and generated the orientation comparisons. A second scan of all 341 photos with those fits matched all 18 and 19 candidate records. Run `python -m normal_parts.site_seam_check BAG_ROOT` to refit and verify and `python -m normal_parts.site_seam_results` for the comparisons. The live entry point is `normal_parts.site_seam.inspect`.
