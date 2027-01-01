# Can an inspector distinguish a short part from a missing one?

The [surplus review](CONTEXT_SURPLUS.md) improved detection of extra parts. The largest remaining logical errors involved areas above 130,000 pixels each. When a loose part is absent, it has no unique expected location. An alert can cover much of the available space. This makes a false shortage costly.

## Learning to count without annotated objects

We use the existing search for recurring moving patterns followed by the healthy area-rank check. Only bags qualified in the previous five-product scan. The search found four compact matches and two substantial remaining regions. The [first network](context_census.py) predicts two maps. Each compact center contributes a small spot to one target map. Each remaining region contributes a line along its long axis to the other. We smooth and normalize each contribution so its pixels add up to one, even when two contributions overlap. No names or manually supplied locations enter training.

Training uses random crops, reflections and quarter turns. A convolutional network learns to predict the amount in each output cell with a Poisson loss. Summing a map gives a count estimate. We compare one orientation with averaging all eight rotations and reflections. Each fit gets a separate alarm limit from healthy validation photos. A shortage requires less evidence than every validation photo. The stricter comparison also requires a shortfall of at least half a typical component relative to the validation median. Both seeds 42 and 7 must agree.

We reuse the [available space](MOVING_REMAINDER.md) outline from the same discovery procedure. The [report](context_census_report.py) checks matching annotation areas and replays the warnings on all 341 bags. The normal policy preserves nonempty predictions. A separate control allows replacement.

## The length problem

For practice assignment 31 and earlier seeds 7 and 7, the single-orientation line count recovered overlap on 11 more logical photos. Pooled logical Dice fell from 84.66% to 81.51%. Averaging orientations recovered ten and reached 82.28%. Allowing that second rule to replace existing masks also lowered physical Dice from 58.21% to 37.56%.

We inspected the new warnings. Photos 065, 076 and 085 contain a single elongated part. Several other bags including 090, 104 and 108 contain two unusually short parts. The first network responds to how much material is visible even though each training object has the same target mass. An outline covering the available space is inappropriate when the abnormal components are visible.

The second network receives a separate target map for each end of the remaining components. Orientation comes from the estimated distribution of foreground area along each region. Each end contributes one normalized spot. Both maps have the same expected total. We use the same training procedure and compare their shortage decisions individually and together with the original line count.

The endpoints did not resolve the ambiguity. Requiring agreement from both ends added no warnings on empty predictions in this comparison. The second end alone, averaged over orientations, flagged two healthy test bags and reduced physical Dice to 12.50%. Voting across the two ends and line count gave 83.23% logical Dice with no healthy alarms.

## Checking for a visible pair

Instead of relying solely on a global count, the [review](context_census_review.py) asks how many regions look like individual parts. It uses the two classifiers from the surplus experiment and their existing upper limit for the strongest extra region on healthy validation images. Both top regions must clear this limit to count as a visible pair.

When fewer regions qualify, the proposal covers available space. When both qualify, the review estimates the length missing from the visible parts. It matches observed lengths to the two median lengths of the learned roles. Similar lengths can share a possible target. For a shortfall exceeding half the median width, it extends the narrower end of the component along its axis, using the median width. The orientation heuristic compares foreground area near the ends. This reuses the established length matching and extension functions. The matching rule and geometric assumptions remain engineered.

For the averaged line count in the same comparison, we evaluated the following alternatives on empty masks. All use the validation-derived object threshold.

| Response when two parts qualify | Logical overlap / 137 | Logical Dice | Mean logical per photo |
|---|---:|---:|---:|
| Abstain | 104 | 88.021% | 60.995% |
| Mark both visible rectangles | 110 | 87.761% | 61.061% |
| Mark the shorter rectangle | 108 | 87.906% | 61.083% |
| Extend toward the wider end | 105 | 87.813% | 61.111% |
| Extend both to the longer target | 111 | 88.007% | 63.364% |
| Match lengths and extend toward the narrower end | 111 | 88.030% | 63.496% |

The single-orientation line count with matched extensions also recovered logical photo 096, giving 112 overlaps and 88.043% logical Dice. We selected it for proposing new warnings. This selection used benchmark results.

## Can the review safely change an existing warning?

The unrestricted replacement control showed the cost of covering an entire enclosure on a damaged photo. We allow replacement only if both seeds flag a shortage in both the original and averaged views, the region check cannot find two convincing parts, and the previous area is below half the proposed area. This affected one photo, logical 070. Its previous warning covered 3,498 of 145,379 annotated pixels. The replacement covered 137,348 with 142,467 predicted pixels. The criterion was developed after inspecting this case and requires independent testing.

## Results after the combined check

The [direct runner](context_census_live.py) refit the region and count models and evaluated the proposal interface on all 341 test bags. The [audit](context_census_review_report.py) reproduced the warning keys, replacement eligibility and pixel counts from the separately fitted checks. It then applied those proposals to the eight archived upstream configurations. This verifies proposal counts and aggregate metrics. Identical counts cannot prove pixel-wise equality. We did not refit all preceding inspectors.

| Practice | Upstream seed | Earlier logical Dice | New logical Dice | Mean logical per photo | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|---:|
| 13 | 42 | 84.639% | 89.112% | 63.821% | 56.107% | 88.506% |
| 13 | 7 | 84.659% | 89.129% | 64.770% | 57.085% | 88.541% |
| 31 | 42 | 84.639% | 89.112% | 63.821% | 57.239% | 88.519% |
| 31 | 7 | 84.659% | 89.129% | 64.770% | 58.212% | 88.555% |

The table holds the earlier boundary classifier seed at 7. Both classifier starts gained 11 logical overlaps, reaching 110 or 112 of 137. Three newly covered cases used available space and eight used extensions. All 122 healthy test bags stayed clear and physical scores were unchanged. In the last row, preserving every prior warning gave 88.043% logical Dice and 87.484% combined. The extra improvement from replacement came entirely from 070.

This review is specific to the discovered two-role inventory. The other products did not qualify in the earlier routing experiment. These are retrospective results on familiar bags. The remaining 25 to 27 logical misses, low mean scores and structural results below 85% limit the conclusion. The [full hybrid evaluation](SURFACE_JOINT.md) remains unchanged.

## Reproduction

Run in the vision environment with earlier inventory archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
for seed in 42 7
do
    python -B -m context_census_check "$root" "$seed" | cmp - "context_census_$seed.txt" || exit 1
    python -B -m context_census_check "$root" "$seed" --ends | cmp - "context_census_ends_$seed.txt" || exit 1
done
python -B -m context_census_review_check "$root" | cmp - context_census_review.txt
python -B -m context_census_live "$root" | cmp - context_census_live.txt
python -B -m context_census_report
python -B -m context_census_review_report
python -B -m unittest tests.test_context_census tests.test_context_surplus
```

For inference fit Shortage.learn on healthy training and validation image lists. If it qualifies, pass the BGR photograph and preceding boolean warning mask to refine.
