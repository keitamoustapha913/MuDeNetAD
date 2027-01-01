# Which component explains an unexpected count?

The [straight edge review](CONTEXT_STREAK.md) helped on one long object. Other missed objects look like ordinary parts. A plausible part can be wrong if every expected place in the inventory is already filled. We tested whether that observation could help localize both extra pieces and unfamiliar objects.

## Learning which regions to count

The [detector](context_surplus.py) searches normal photographs for recurring moving patterns. After removing the strongest matches it groups bright material and compares the distribution of areas at each rank. Only screw bags qualified in the five-product scan. The area distribution indicated two substantial remaining regions. The rank detector and grouping procedure come from the earlier [inventory experiment](MOVING_REMAINDER.md).

We collected 718 high-ranked and 891 lower-ranked crops from healthy bags with enough regions. Each crop is aligned with its long axis and resized to 24 by 32. Two convolutional classifiers trained with seeds 42 and 7 predict which group a region resembles. The training targets come from area ranks, so some reflections and merged components receive incorrect labels.

For a new photo we sort regions by the average network score. An extra component is suspected if the score immediately after the expected count beats every corresponding score on healthy validation images. In the bag run this means examining the third score. The first comparison outlines just this candidate, either as a rectangle or only where it is brighter than the learned background.

## Learning which objects belong together

The [role review](context_surplus_roles.py) reuses the [complementary prediction objective](MOVING_PAIR.md). It sees pairs of healthy crops at a shared scale. The network is rewarded when the two members receive different identities, without being told either name. It gave distinct identities to 355 of 359 training pairs. The median lengths were about 166 and 115 pixels. The role model is limited to pairs. It declines collections where the initial count differs from two.

When three candidates qualify we compare these decisions.

- **Repeat** marks all candidates assigned to a role that occurs more than once.
- **Odd** marks the most unusual member of a repeated role.
- **Mixed** marks the repeated group unless a member exceeds the learned range. In that case it marks the most unusual member.

For the neural assignment, the classifier predicts the role and the largest standardized deviation in length or width measures unusualness. We use the 95th percentile of absolute training deviations from the assigned medians as the scale for each dimension. Controls assign roles by length or both dimensions alone. The support comparison uses mean distance to the five closest training examples of the same role in the network's feature space. The calibration uses the 95th percentile after removing each example from its own search. The joint comparison uses the larger of feature and dimension deviations. These decision rules and shape measurements are engineered.

## What changed on screw bags?

The rank network generated 43 alerts across 341 test bags. The separate role fit reproduced all original candidate counts, and a repeat run with the additional feature comparisons reproduced every earlier variant's per-photo counts. The [report](context_surplus_report.py) applies candidates only where the previous prediction was empty. These comparisons reuse the same images and new networks.

The following comparison fixes practice assignment 31, upstream seed 7 and boundary classifier seed 7. The overlap columns count photos with at least one correctly marked pixel. All variants left the 122 healthy test bags clear.

| Decision | Logical overlap / 137 | Physical overlap / 82 | Logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous checks | 92 | 41 | 84.337% | 57.162% | 83.841% |
| Third largest area | 92 | 41 | 84.337% | 57.162% | 83.841% |
| Third network score, rectangle | 99 | 46 | 84.371% | 56.402% | 83.827% |
| Third network score, bright pixels | 99 | 45 | 84.388% | 57.558% | 83.887% |
| Learned role, repeat | 101 | 48 | 84.668% | 54.061% | 84.029% |
| Learned role, odd | 101 | 48 | 84.507% | 59.008% | 84.018% |
| Learned role, mixed | 101 | 48 | 84.659% | 58.212% | 84.146% |
| Length assignment, mixed | 100 | 48 | 84.676% | 58.212% | 84.163% |
| Feature support, mixed | 101 | 48 | 84.667% | 55.195% | 84.065% |
| Joint distance, mixed | 101 | 48 | 84.637% | 58.212% | 84.125% |

For logical bag 058 the mixed neural decision recovered 7,758 of 9,740 pixels. Selecting one part recovered 3,855. For physically damaged bag 065 both decisions found 1,439 of 1,699 pixels, but the mixed decision highlighted 5,771 pixels compared with 2,357 for one part. The benefit of marking a group depends on the underlying problem. The inspector does not know the defect class.

The live default uses the mixed neural assignment, which retained nine additional logical overlaps and seven additional physical overlaps across all eight configurations. The length control had slightly higher pooled logical and combined scores in the table. The evidence supports the learned rank score over area alone, but does not show that learning roles outperforms every simpler assignment.

| Practice | Upstream seed | Logical Dice | Structural Dice | Combined Dice | Mean logical per photo | Mean physical per photo |
|---|---:|---:|---:|---:|---:|---:|
| 13 | 42 | 84.639% | 56.107% | 84.091% | 57.969% | 36.576% |
| 13 | 7 | 84.659% | 57.085% | 84.130% | 58.919% | 36.977% |
| 31 | 42 | 84.639% | 57.239% | 84.106% | 57.969% | 37.423% |
| 31 | 7 | 84.659% | 58.212% | 84.146% | 58.919% | 37.831% |

The table holds the earlier boundary classifier seed at 7. Seed 42 gave structural Dice within 0.01 points in each row. Between 33 and 35 physical defects still had no overlap. Product selection and all comparisons are retrospective. This is a separate experimental pipeline from the [hybrid benchmark](SURFACE_JOINT.md).

## Reproduction

Run in the vision environment with earlier count archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_surplus_check "${roots[i]}" | cmp - "context_surplus_$i.txt" || exit 1
done
python -B -m context_surplus_role_check "${roots[2]}" | cmp - context_surplus_roles.txt
python -B -m context_surplus_report
python -B -m unittest tests.test_context_surplus tests.test_context_streak tests.test_context_tint
```

For inference fit RoleReview.learn on healthy training and validation image lists. If it qualifies, call refine with a BGR photo and the previous boolean mask. The optional method argument selects an assignment such as "neural_odd".
