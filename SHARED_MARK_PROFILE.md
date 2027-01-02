# What if only one window finds a strong mark?

The [pit detector](SHARED_SURFACE_PIT.md) found two damaged fruit surfaces. It still missed a narrow curved cut on box 049 and a smaller puncture on 063. The inspector had actually selected a point on each defect. The strongest evidence in both cases came from a 5 by 5 window. Requiring all four windows to exceed their individual healthy limits discarded both candidates.

## A learned second opinion

The [new review](normal_parts/shared_mark_profile.py) keeps previous detections. In a photo that was blank before the pit step, it considers additional marks if at least one of the four windows exceeds its healthy limit. It compares two sources of evidence.

* A neural classifier measures how the mark changes with window size. Its 12 inputs are the four normalized scores, four center colors projected onto the learned color direction and four measurements from the surrounding ring. Those measurements are three percentiles and the standard deviation. For each learned item type the network compares healthy examples with simulated pits on the same training crops. Each crop gets eight attempts. A simulated positive enters training only if the item detector picks a point near the artificial center. The largest neural score on healthy training and validation crops sets the limit.
* A separate check requires all four centers to be darker along the learned direction than the lower tenth percentile of the ring. It also requires more variation along that direction than in the individual reference channel used to normalize the scores. This rejected two healthy stems that the network flagged.

For new detections we require both checks. The classifier learns from normal crops and generated changes. The additional contrast check, decision rule and shape of the artificial changes are engineered. We inspected test failures and the extra healthy crops while choosing the method.

## Following a cut past the local patch

The pit network outlines damage inside a 33 by 33 patch. The cut in box 049 continues beyond that window. To follow it we smooth the projected color across the full item crop and use a morphological black hat transform. This measures how much darker a pixel is than its surroundings after filling narrow depressions. We use a 15-pixel elliptical kernel and follow connected pixels above 30% of the nearby peak inside a radius of 36 crop pixels. We expand that component by two pixels. An empty trace falls back to the local network. The original four-window detections retain the original neural outline.

## Results on 275 breakfast boxes

The two runs use seeds 42 and 7 on the same images. Each alternative retains the previous pit detections.

| Additional check | Structural Dice | Mean structural Dice per photo | Hits of 90 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|
| None | 90.346 / 90.304% | 74.682 / 72.179% | 86 / 85 | 1 / 1 |
| Network alone with trace | 90.330 / 90.288% | 76.248 / 73.745% | 88 / 87 | 3 / 3 |
| Contrast alone with trace | 90.369 / 90.326% | 76.248 / 73.745% | 88 / 87 | 1 / 1 |
| Both with local neural outline | 90.346 / 90.305% | 75.782 / 73.251% | 88 / 87 | 1 / 1 |
| Both with trace | 90.369 / 90.326% | 76.248 / 73.745% | 88 / 87 | 1 / 1 |

Only two predictions changed in each run. On 049 the trace covered 918 of 1,052 damaged pixels and included 611 healthy pixels, giving 71.14% Dice. On 063 it covered 303 of 441 and included 124 healthy pixels, giving 69.82%. All 1,566 other predictions stayed unchanged.

Contrast alone matched the combined result on test photos. In the [separate check on 255 more healthy boxes](shared_mark_profile_audit.txt), contrast alone flagged two boxes per run, the network alone flagged two and one, and together they flagged none. These images came from the training split after the 96 used for fitting. We examined them during development, so the comparison is retrospective.

## Do these decisions transfer to other kinds of marks?

We used the [earlier cut and cavity simulators](normal_parts/shared_surface_shapes.py) to alter each of the 763 items located in those 255 extra boxes. We counted a successful decision only when the chosen point lay inside the artificial change. This isolates the candidate decision before outlining. The [challenge report](shared_mark_profile_challenge.txt) uses the same edits in both runs. The learned groups exchange numerical labels between runs.

| Simulated change | Point inside the change | Previous rule accepted | Combined rule accepted |
|---|---:|---:|---:|
| Curved cut | 563 / 763 | 3 / 3 across seeds | 3 / 3 across seeds |
| Cavity with a rim | 694 / 763 | 19 / 19 across seeds | 22 / 23 across seeds |

The check rejects most simulated changes even when the point is correct. Neither version accepted any correctly located change on the larger group of 512 items. These numbers concern the isolated review. Other inspection stages can detect different defects. The two real recoveries provide limited evidence of sensitivity outside the benchmark. A better decision model must handle the normal variation of each group without dismissing so many plausible marks.

## Reproduction

The [five-product replay](shared_mark_profile.txt) starts from archived masks and refits the recent reviews. The new inspector replaces the previous pit step, retaining its detections internally. Only breakfast boxes supplied suitable item groups in this replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.shared_mark_profile_report ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors}
python -m normal_parts.shared_mark_profile_report --audit .artifacts/cross/breakfast_box
python -m normal_parts.shared_mark_profile_challenge .artifacts/cross/breakfast_box
```
