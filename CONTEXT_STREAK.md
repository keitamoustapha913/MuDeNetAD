# Can an unfamiliar straight edge reveal a missed object?

The [color review](CONTEXT_TINT.md) still left more than 40 damaged bags without overlap. We inspected crops around the largest misses. Several, including 062, 064 and 081, show long thin objects. Their colors can resemble ordinary components. We tried to recognize unfamiliar cross sections along straight edges. These development observations motivated the experiment. No defect masks enter training or calibration.

## From edges to training examples

The [edge sampler](context_streak.py) detects line segments in grayscale photos. It keeps segments longer than 12/128 of the short image side, then samples 17 parallel rows of 32 points along each segment. A row is described by mean intensity, variation and average absolute change along its length. Neither product names nor supplied component positions enter the model.

The first network trained on real edge samples and examples with an artificial band added to one side. It predicted whether the band was present and which rows it occupied. A separate score measured the mean distance to the five closest healthy profiles, using the same network to predict the outline. Each score was tried with and without multiplication by the square root of relative segment length. The largest positive score on healthy validation images set the alarm threshold, with zero as a floor.

On bags the length-weighted network never fired. Unweighted neighbor distance found part of 062 but covered only 273 pixels and raised a healthy alarm. The artificial band was always aligned with a previously detected edge. This setup bypassed the errors introduced by edge detection itself.

## Training before edge detection

The [second network](context_streak_live.py) learns from five random bands added to each healthy photo before running the edge detector. We vary orientation, size, brightness, opacity and the position of a highlight across the band. The changed image is lightly blurred. An edge provides a positive example when at least one sampled row has over 80% synthetic coverage. The target for each row is its fraction covered. This comparison also changes the optimizer settings and training examples, so it cannot isolate the effect of alignment.

We average the outputs of seeds 42 and 7 before length weighting. The strongest candidate gives a binary outline from the predicted rows. We also compare single fits, their minimum and a bag-only variant with relative midpoint, length and orientation as additional network inputs. The spatial variant with weighted average covered 1,771 correct pixels on bag 062. The simpler weighted average covered 2,093 of 5,876 with no extra pixels on that photo. Both missed 064 and 081 and put 554 pixels in the wrong place on 013.

The final comparison keeps the simpler weighted average only when the unweighted neighbor check also flagged the photo. The methods can disagree on location. This rule was selected after observing the mistakes. It rejected the misplaced warning on 013 and preserved 062.

## Results

The [report](context_streak_report.py) uses the same archived earlier predictions for each comparison. Only empty predictions can receive this review. A repeat fit of the whole-photo model on bags reproduced the saved count file byte for byte. The combined rule is a replay of separately generated predictions. The eight bag comparisons share the same new model and photos.

| Practice assignment | Upstream seed | Earlier physical Dice | Confirmed physical Dice | Overlap out of 82 | Mean physical Dice |
|---|---:|---:|---:|---:|---:|
| 13 | 42 | 53.587% | 54.896% | 41 | 33.150% |
| 13 | 7 | 54.637% | 55.941% | 40 | 33.551% |
| 31 | 42 | 54.844% | 56.124% | 42 | 33.996% |
| 31 | 7 | 55.887% | 57.162% | 41 | 34.404% |

The table holds the earlier boundary classifier seed at 7. Both classifier starts gained one physical overlap, about 0.64 points in mean physical Dice and 1.27 to 1.31 points in pooled physical Dice. Logical Dice stayed at 84.32% or 84.34%, combined Dice reached 83.79% to 83.84%, and all 122 healthy test bags stayed clear. The entire improvement comes from one photo. The 85% structural target remains unmet in this experimental pipeline.

### Is this useful everywhere?

The table shows standalone physical overlaps and healthy alarms on all five collections. It excludes any earlier inspector. These counts do not measure additional coverage on products with existing warnings.

| Product | Whole-photo overlaps | Healthy alarms | Confirmed overlaps | Confirmed alarms |
|---|---:|---:|---:|---:|
| Juice bottles | 1 | 0 | 1 | 0 |
| Breakfast boxes | 0 | 3 | 0 | 1 |
| Screw bags | 1 | 0 | 1 | 0 |
| Pushpins | 8 | 4 | 8 | 1 |
| Splicing connectors | 3 | 2 | 0 | 0 |

The new check can still cause healthy alarms on boxes and pins. The line detector, simulation geometry and voting criteria are engineered. The [full hybrid evaluation](SURFACE_JOINT.md) is unchanged.

## Reproduction

Use the vision environment and the previous count archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_streak_check "${roots[i]}" | cmp - "context_streak_$i.txt" || exit 1
    python -B -m context_streak_check "${roots[i]}" --render | cmp - "context_streak_live_$i.txt" || exit 1
done
python -B -m context_streak_check "${roots[2]}" --spatial | cmp - context_streak_spatial_bags.txt
python -B -m context_streak_report
python -B -m unittest tests.test_context_streak tests.test_context_tint
```

For inference call Verified.learn with repeatable collections of healthy training and validation images. If both fits qualify, call refine with a BGR photo and the previous boolean mask.
