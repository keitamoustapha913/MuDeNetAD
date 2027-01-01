# Why stronger regional warnings cannot separate two connector photos

The [empty-mask review](CONTEXT_RESCUE.md) recovered connector 044. We next investigated 019, a physical defect on the transparent end of a connector. Two previous regional models found some of it but also flagged normal products. We tested whether additional fits and broader healthy calibration could resolve this.

**Healthy connector 111 scored higher than damaged connector 019 on all eight measures.** Both photos had a single candidate region. Any decision using only these scores that becomes at least as willing to alert when any score increases must accept 111 if it accepts 019. This includes increasing any set of lower thresholds. This result is specific to these measurements and photos. It does not rule out using new features or a different decision function.

## Evidence

We fitted the same [regional detector](context_peer.py) on normal examples from each product using seeds 42, 7, 13 and 29. Each network learns to distinguish normal feature vectors from perturbed ones. Connected regions must exceed the largest integrated excess score on healthy validation images. We require at least one pixel shared by all four predictions and measure both the shared pixels and their connected union.

For each union we compare its standardized local color, brightness, contrast and texture descriptors with the nearest training example at the same position or within one grid cell. We normalize the average and sum of these distances by their respective maxima across validation regions with at least two cells. The validation reference pools individual models' regions before requiring four-way agreement.

A [separate check](context_peer_site.py) measures regional evidence relative to the validation limit. We additionally raise that limit to the highest observed training response across the image, at the same site, or within two grid cells. For each pixel we take the weakest of four normalized responses, then the maximum across the photo. The site controls are photo-level gates and retain all candidates on an accepted photo. Higher limits cannot introduce new candidates. We therefore only recompute them on the original candidates and verify the shared mask counts there.

| Evidence relative to its limit | Defect 019 | Healthy 111 |
|---|---:|---:|
| Mean distance | 0.227 | 0.317 |
| Nearby mean | 0.228 | 0.306 |
| Total distance | 1.365 | 2.150 |
| Nearby total | 1.488 | 2.256 |
| Initial regional strength | 1.272 | 1.637 |
| Global training correction | 0.326 | 0.798 |
| Same-site correction | 1.272 | 1.637 |
| Nearby correction | 1.272 | 1.637 |

The healthy alert falls on printing on a wire. The other repeated connector false alarm, 018, is near the image border and disappears after site calibration. Healthy pushpin photos 076, 088 and 101 also each have a candidate exceeding 019 on every measure.

## Five-product comparison

For isolation these rows start from the [direct hybrid benchmark](SURFACE_JOINT.md), before the optional neural edge trim and rescue of 044. We only inspect empty predictions. The 418th overlap here is 019, a different photo from the previous experiment. The table uses the connected union and a strict cutoff of one.

| Method | Physical overlaps / 432 | Healthy alarms / 575 | Structural Dice | Pooled targets passed |
|---|---:|---:|---:|---:|
| Original | 417 | 0 | 88.703% | 15 |
| Four networks agree | 418 | 48 | 86.483% | 13 |
| Mean distance, either search | 417 | 0 | 88.703% | 15 |
| Total distance | 418 | 26 | 87.466% | 14 |
| Nearby total | 418 | 22 | 87.603% | 14 |
| Global correction | 417 | 8 | 88.074% | 14 |
| Same site | 418 | 47 | 86.491% | 13 |
| Nearby sites | 418 | 45 | 86.541% | 13 |

On 019 the union covered 816 of 1,166 annotated pixels with 1,968 predicted pixels. The intersection covered 399 with 560 predicted. The initial false alarms included 44 healthy pushpin photos, two bags and two connectors. We left this experiment out of the detector. A useful next experiment would compare a candidate with other instances of the same component, so that a marking on a wire and damage on a housing have different reference distributions.

## Reproduction

Use the vision environment from the repository root. The [report](context_peer_report.py) checks annotation counts, reports both union and intersection and lists healthy photos with strictly higher evidence on every measure. The thresholds and investigation used feedback from development photos.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_peer_check "${roots[i]}" | cmp - "context_peer_$i.txt" || exit 1
    python -B -m context_peer_site "$i" "${roots[i]}" | cmp - "context_peer_site_$i.txt" || exit 1
done
python -B -m context_peer_report
python -B -m unittest tests.test_context_peer
```
