# Finding unusual reflections between components

Breakfast boxes accounted for 22 of 36 and 23 of 35 complete structural misses in the [preceding experiment](SITE_SURPLUS_VOTE.md). Some of the largest missed annotations covered exposed tray between fruit. A model looking for damage inside an item has little evidence there. We saw narrow bright streaks on the tray in several of these photos. The experiments below test that observation retrospectively.

## Learning from simulated highlights

The [optional network](normal_parts/site_gap_reflection.py) works inside the automatically discovered region of moving objects. Within that region Otsu's method separates weakly colored surfaces from saturated material. We estimate the split from every eighth pixel along each dimension on every sixth healthy training photo. Both runs gave a saturation cutoff of 123. A three-pixel erosion reduces responses on the edges of fruit.

We draw 24 random partial ellipses with soft edges and different brightness levels on each of 351 healthy photos. The network distinguishes highlighted pixels from unchanged ones using brightness, local contrast at two scales, narrow bright ridges and neighborhood texture. We sample both classes more often where ridges are strong. This gives the network examples of ordinary bright tray edges as well as added reflections. Training uses 400 batches of 512 pixels.

For the comparison we use the brightness of narrow ridges directly. Both methods average their scores over a square with side equal to the estimated item radius, 64 pixels here. Each must beat its own highest response across 351 healthy training and 62 healthy validation photos. For a previously empty prediction we highlight eligible surface pixels above half the current peak. This approximates the footprint around a reflection and can miss the rest of a spill.

## What changed during development?

Uniform sampling on every sixth image and calibration on validation alone produced a warning on healthy test box 003. Sampling bright ridges more often improved separation, but two healthy training photos still produced high scores. We then trained on all photos and included the training set in calibration. The choice of synthetic edits, comparison and calibration benefited from test feedback. A blind test is still needed.

## Breakfast box results

Pairs show seeds 42 and 7. Means give each of 90 damaged photos the same weight. Neither method raised an alarm on the 102 healthy test boxes.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Previous | 86.289 / 85.327 | 49.811 / 48.683 | 22 / 23 |
| Direct brightness | 86.405 / 85.447 | 51.039 / 49.911 | 20 / 21 |
| Learned reflections | 86.520 / 85.493 | 51.820 / 50.403 | 18 / 20 |

The direct check recovered photos 019 and 022. The network also found 015 in both runs and 006 in the first. The second run already had a prediction on 006. Recovered regions are partial. On 006 the new outline covered only 2,827 of 14,560 annotated pixels. On 019 both runs covered every annotated pixel but also marked more than twice the annotated area.

The result on 015 is sensitive to calibration. Its second-run score of 0.2655 barely exceeded 0.2614. The same training image at sorted index 344 set all four ceilings, including 0.1805 for the first network and 3.4653 for direct brightness.

## Verification

Only breakfast boxes supplied a learned assortment model. We reused upstream predictions and models, refitted the new networks from disk and compared with a separate fit using the in-memory healthy photos. Recomputing both cutoffs, predicted areas and overlap counts for previously blank photos reproduced both variants. We verified class order, truth areas and overlap bounds for all three variants across 1,568 photos per seed. All 15 pooled targets still passed. Transfer of the new detector to other products is untested.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --gap-reflection
python -m unittest discover -s tests -p test_site_gap_reflection.py
```
