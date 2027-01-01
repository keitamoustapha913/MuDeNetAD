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
