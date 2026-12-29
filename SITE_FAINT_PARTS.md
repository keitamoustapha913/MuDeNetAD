# Finding a faint part when only some of its texture is visible

The [edge experiment](SITE_EDGE_COMPLETION.md) left a dark extra part in photo 076 completely unmarked in both runs. On 067 the predicted outline followed much of the repeating texture but missed the wider attachment. A trial network trained on synthetic waves highlighted the ridges on 067 and barely responded on 076. The shape outside the repeating pattern needed to be part of the learning task.

## Learning from complete parts

The [new review](normal_parts/site_faint_parts.py) uses the normal photos to find two recurrent lengths. The existing contour detector found suitable pairs in 163 of 360 healthy training photos. We aligned the shorter parts by their wide ends, took the median image and separated the bright silhouette from its surroundings. The resulting reference area was 2,201 pixels.

We sampled 2,400 crops per seed around places where bright material frequently appeared. Half remained intact. For the other half, we rotated, stretched and dimmed a real component crop and blended it into a healthy scene. The full transformed silhouette supplied the training mask, including places where the inserted part was barely visible. A convolutional network predicted this mask from brightness and two versions of local contrast.

During inspection we average scores from four reflected views, reversing each reflection before averaging. A candidate must peak in the upper quarter of the learned location frequency distribution within the selected region. Its score must exceed 1.25 times the strongest healthy validation peak. We check the candidate's brightness and area against the learned silhouette. For elongated regions we allow nearby weaker predictions to extend the outline. The code protects small previous warnings and broad inventory warnings.

## Screw bag verification

The prototype and a fresh fit using the image files agreed on predicted area, annotated area and overlap for all 341 bags at seeds 42 and 7. Only three damaged photos changed. All three improved at both seeds. No logical or healthy photo changed.

| Damaged photo | Previous Dice | New Dice |
|---|---:|---:|
| 014 | 0 / 4.605% | 67.222 / 76.175% |
| 067 | 74.395 / 68.814% | 88.396 / 88.122% |
| 076 | 0 / 0% | 84.630 / 68.466% |

The changed region in 014 is a dark irregular patch. Overlap alone cannot establish that the network understood its physical cause.

| Measure | Previous | With faint part review |
|---|---:|---:|
| Logical Dice | 92.103 / 91.240% | 92.103 / 91.240% |
| Structural Dice | 80.766 / 77.762% | 81.890 / 79.579% |
| Mean structural Dice per damaged photo | 68.214 / 67.410% | 70.237 / 69.354% |
| Combined Dice | 91.887 / 90.998% | 91.905 / 91.034% |
| Damaged photos with overlap out of 82 | 73 / 74 | 75 / 75 |
| Healthy alarms out of 122 | 1 / 5 | 1 / 5 |

Keeping only positive network scores without extending the outline gave 81.450% and 79.255% structural Dice. Using a single view with its own validation cutoff and the same outline extension gave 81.480% and 79.414%. The single view also added 764 misplaced pixels to photo 029 at seed 42. The final review still misses 029.

## Five-product results

We combined the new predictions with the four other routes from the previous evaluation. Only the template route runs this review. We checked reference areas against the preceding run. We did not retrain all five routes.

| All 1,568 photos | Seed 42 | Seed 7 |
|---|---:|---:|
| Pooled logical Dice | 88.769% | 88.689% |
| Pooled structural Dice | 86.608% | 85.710% |
| Pooled combined Dice | 88.556% | 88.401% |
| Mean combined Dice per defective photo | 68.086% | 67.865% |
| Structural misses out of 432 | 116 | 117 |

Both runs pass 14 of 15 pooled product targets. Screw bag structural Dice remains below 85%. The largest remaining average shortfall is photo 068, which contains an added metal assembly. The current review assumes two recurring lengths, uses fixed crop dimensions and has manually chosen acceptance rules. It was developed with feedback from benchmark failures. Independent generalization is unproven.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --faint-parts "${roots[@]}"
python -m unittest discover -s tests -p 'test_site*.py' -q
```

Use `--edge-completion` for the preceding configuration.
