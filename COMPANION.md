# Can one puncture help locate another?

The [previous detector](LOCAL_HOLLOW.md) covered the smaller of two marked areas on breakfast box 071. The larger one was a local brightness minimum too. Its score ranked below the best three candidates in the image. Keeping multiple spots above the old threshold would still have missed it.

## Using the first spot as an example

Once the existing detector accepts a spot on a previously silent photo, we search for other brightness minima within 40 pixels, twice the outer sampling radius. A small network sees the inner and outer colors and contrast of the reference and candidate, plus absolute differences between their features. A positive output adds the candidate's learned outline. The candidate-only comparison omits the reference and differences. All earlier nonempty warnings stay intact.

We drew 5,500 pairs of nearby crops from normal training images. We used the same random damage parameters on both crops to simulate related marks. A normal candidate from the unchanged second crop provides a negative example. We retain examples where the search finds a local peak near the simulated center, so the generated labels are approximate. The network learns the comparison. The simulation, search radius, candidate extraction and zero cutoff are designed choices. An earlier pilot using the same background for both edits and more detailed ring statistics missed the second puncture at both starts.

## Real photographs

| Setting on box 071 | Correct pixels of 550 | Predicted pixels | Dice |
|---|---:|---:|---:|
| Single spot or candidate alone, start 42 | 164 | 212 | 43.04% |
| With reference, start 42 | 450 | 635 | 75.95% |
| Single spot or candidate alone, start 7 | 164 | 214 | 42.93% |
| With reference, start 7 | 473 | 681 | 76.85% |

The second outline also adds excess pixels. At start 42 the number of incorrectly marked pixels rose from 48 to 185. Box 060 was unchanged. These were the only two previously silent photos eligible in the five-product replay. The archived full-disk check verifies no other product needed the new comparison. We refit the reference detector on breakfast boxes with two sets of four starts. Both sets reproduced the table with the same two comparison and outline starts.

With start 42, breakfast-box mean structural Dice went from 47.697% to 48.063%. In the fresh five-product replay, pooled structural Dice changed from 86.385% to 86.389% and mean structural Dice from 66.702% to 66.778%. The first screw-bag group went from 86.457% to 86.462% pooled. Both retained all 15 pooled targets. Complete physical misses stayed at 57 of 432, logical misses at zero of 561 and good-image alarms at 12 of 575.

## Does the network use the reference?

These counts use simulated changes on normal validation images. Shuffling changes only the reference features at evaluation.

| Start | Candidate alone, hits of 767 | Paired hits | Shuffled hits | Paired false positives of 696 normal neighbors |
|---|---:|---:|---:|---:|
| 42 | 621 | 614 | 434 | 93 |
| 7 | 620 | 683 | 576 | 174 |
| 13 | 628 | 606 | 462 | 94 |
| 31 | 646 | 659 | 519 | 133 |

Shuffling reduced hits at every start. The paired model beat the candidate alone on simulated recall at two of four starts. It accepted 13% to 25% of normal neighbors in these conditional trials. The unchanged good-image alarm count reflects the earlier detector's gate. One improved real photograph after inspecting its errors is weak evidence for generalization. These are retrospective experiments with earlier stages replayed, not an independent trial.

## Reproduce

The integrated class is `normal_parts.companion.CompanionInspector`. Run from the repository root with the project Python environment. The first command uses the archived counts. The last three repeat the fits, check the simulated controls and compare the regenerated archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.companion_results
python -m unittest tests.test_companion tests.test_local_hollow
out=$(mktemp)
python -m normal_parts.companion_check .artifacts/cross/breakfast_box "$out"
python -m normal_parts.companion_controls .artifacts/cross/breakfast_box
cmp "$out" normal_parts_companion.json.xz
```
