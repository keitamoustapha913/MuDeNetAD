# Can the network trace an object from a partially covered divider?

The [direct evaluation](SURFACE_JOINT.md) highlighted 78,472 pixels on breakfast box 024. The actual extra fruit covered 28,275 pixels. The two masks shared 24,427 pixels for 45.77% Dice. Most of the object was already located, but the warning extended over the surrounding compartment.

## Learning to complete a partial outline

We reuse the [normal color ceiling](OVERHANG.md) and [moving component discovery](SITE_MOVING_SURFACE.md). A connected patch exceeding the training saturation ceiling by more than 20 levels after smoothing must be larger than any such patch in validation. The clue on 024 covers only 3,429 pixels. Similar clues appear on logical defects, where the model may need to preserve a warning spanning many components.

The [new network](spill_object.py) learns from 1,400 simulated overlays per fit. It takes an automatically located component from one healthy photograph, changes its size, color, angle and aspect ratio, and places it on another healthy photograph. A noisy ellipse approximates its outline. Only a portion of the outline is provided as a clue. The network sees color, local differences and the clue at 80 by 80 resolution. It predicts the entire overlay mask. At inference it must cover at least half the supplied clue. No Hough circle fitting is used in this network. The elliptical training prior, saturation check and size rules remain engineered.

The first version uses a view five learned radii wide and exposes a cap of the simulated object. The second uses a six-radius view, raises the maximum simulated scale from 1.65 to 2 times the inferred radius and often shows only a narrow strip through the object. These modifications were tested together after seeing the first results.

## Protecting logical alarms

The [checker](spill_object_check.py) evaluates every one of the 275 test photos. We measure the distances from detected component centers to the visible boundary in healthy validation photos. A disk approximation converts the 2.5th and 97.5th percentile radii to reference areas. The [report](spill_object_report.py) starts from verified [joint counts](SURFACE_JOINT.md) and compares four optional decisions on nonempty predictions.

- **All** accepts every proposed mask.
- **Outside** requires a proposal outside the reference area interval.
- **Cross** shrinks a large warning or expands a small one while staying on the same side of the interval.
- **Large** only shrinks a warning when the proposal is still larger than the upper reference area.

Accepting all initial proposals reduced logical Dice on breakfast boxes from 92.81% to 86.03–86.09%. A locally plausible fruit outline could erase a warning about an entire rearranged box. The large-only rule kept every logical prediction unchanged across these eight fits. Only photo 024 changed when it passed.

| Seed | Initial proposal accepted | Wider view accepted | Wider proposal pixels | Wider proposal Dice before decision |
|---|---|---|---:|---:|
| 42 | No | Yes | 23,410 | 88.68% |
| 7 | Yes | Yes | 20,556 | 83.77% |
| 13 | No | Yes | 22,989 | 84.72% |
| 29 | No | No | 19,855 | 81.24% |

The wider seed 7 proposal barely passed the 20,531.79 pixel reference. The rejected seed 29 proposal was also more accurate than the initial mask. The rule was chosen with benchmark feedback. It does not establish that future logical warnings are protected.

## Reproduction

Use the vision environment and the previous direct count files. The report lists each decision, changed photo IDs and metrics for breakfast boxes and all five products. Each metric list gives pooled logical, structural and combined Dice followed by mean structural Dice per damaged photo.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/breakfast_box
for seed in 42 7 13 29
do
    python -B -m spill_object_check "$root" "$seed" | cmp - "spill_object_$seed.txt" || exit 1
    python -B -m spill_object_check "$root" "$seed" --wide | cmp - "spill_object_wide_$seed.txt" || exit 1
done
python -B -m spill_object_report
python -B -m unittest tests.test_spill_object tests.test_surface_joint tests.test_surface_transfer_vote tests.test_surface_peers
```

## Agreement across initializations

We [saved full candidate masks](spill_object_masks.py) for the four wider fits and four additional seeds, using two groups of four. Each model sees the same 275 test photos. A pixel survives if at least two seeds mark it. The [optional review](spill_object_vote.py) compares the resulting area with the median of the four upper reference areas and accepts it only if it is above that reference and below the size of the original warning. The [comparison](spill_object_vote_report.py) verifies the four repeated fits against the individual proposal counts and recalculates overlap from saved binary masks. We also evaluate the existing [circle detector](OVERHANG.md) at its previous 95th percentile setting on the same starting predictions.

For an incoming mask use `review = SpillVote.fit(train, valid)` with the original healthy color images. If a review is available, call `review.predict(image, prior)`. Otherwise leave the prediction unchanged. Earlier product comparisons here are kept fixed. These are retrospective replacements in the recorded counts. The extra review is experimental and has only been evaluated on breakfast boxes.

```bash
for pair in "11 42" "23 7" "37 13" "53 29"
do
    read -r first second <<< "$pair"
    python -B -m spill_object_masks "$root" "$first" "$second" | cmp - "spill_object_masks_$first.txt" || exit 1
done
python -B -m spill_object_vote_report "$root"
python -B -m unittest tests.test_spill_object_vote tests.test_spill_object tests.test_surface_joint tests.test_surface_transfer_vote tests.test_surface_peers
```

### Which method worked best?

| Review | Box 024 Dice | Breakfast structural Dice | Breakfast mean structural Dice | All structural Dice | All combined Dice |
|---|---:|---:|---:|---:|---:|
| Starting review | 45.77% | 89.51% | 69.26% | 88.70% | 93.51% |
| Neural vote, seeds 42, 7, 13, 29 | 87.52% | 91.08% | 69.73% | 89.65% | 93.61% |
| Neural vote, seeds 11, 23, 37, 53 | 85.67% | 91.05% | 69.71% | 89.64% | 93.61% |
| Existing circle detector | 97.92% | 91.47% | 70.35% | 89.89% | 93.64% |

Both neural votes changed only 024. The first marked 22,936 pixels and 22,410 were correct. The second marked 22,563 and 21,777 were correct. Both removed over 53,000 false positive pixels but also lost some true positives. The circle comparison found 28,000 correct pixels on 024 with 917 false positives. It also improved 016 to 97.94% Dice. All other predictions stayed unchanged in that comparison.

All three alternatives preserved every logical and healthy decision and passed all 15 pooled thresholds. The number of completely missed physical defects stayed at 15. The gains depend on one or two photos. These groups reuse the same training and evaluation photos and cannot establish generalization. The neural network still needs a better estimate of the full contour when only a small fraction of an object covers an unusual region. The previous explicit geometry remains a stronger reference for this task.
