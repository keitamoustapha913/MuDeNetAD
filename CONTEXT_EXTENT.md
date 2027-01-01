# When the count is right but the lengths are wrong

The [inventory checks](CONTEXT_MIXTURE.md) can accept a pair of visible parts even when one is much shorter than expected. In the reference run, 15 of 21 logical misses had two credible candidates and a length deficit. The count check had no reason to request an outline. We now check the visible pair separately, only on empty predictions.

[ExtentReview](context_extent.py) uses the existing neural candidate scores and the two roles discovered from healthy training photos. It abstains without a fitted pair model or credible validation pairs. Both scores must clear the existing validation cutoff. The learned role lengths were 165.92 and 114.52 pixels. The existing matcher preserves intact lengths first and allows half the median role width in variation. Matching a shorter observation to its expected length lets us draw the missing segment.

Always extending in the usual direction failed on damaged bags 030 and 037. Both candidates with a deficit were unusually narrow, consistent with losing the wide end. Among confident validation pairs the minimum width was 23.23 pixels and minimum length was 111.47. We reverse the extension for a deficient part narrower than that floor when its length is at least the validation minimum. Below that length we lack a normal width reference and use the original direction. This direction rule is hand-designed after inspecting benchmark errors. It applies to the whole pair and could fail when opposite ends are affected.

## Comparison on 341 screw bags

The reference configuration uses practice assignment 31 and earlier seeds 7 and 7. Overlap counts require at least one correct pixel.

| Review | Logical overlap / 137 | Mean logical Dice | Pooled logical Dice | Physical overlap / 82 | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 116 | 67.515% | 93.124% | 48 | 58.212% | 92.501% |
| Always forward | 131 | 74.501% | 93.176% | 48 | 57.297% | 92.528% |
| Width check | 131 | 74.501% | 93.176% | 50 | 58.963% | 92.559% |

All 122 healthy masks stayed empty. Mean physical Dice rose from 37.831% to 39.430%. Across eight upstream configurations the check recovered 15 or 16 logical cases and two physical cases per run. These comparisons reuse the same proposals and images. Small missing segments contribute little to pooled Dice, despite the gain in per-photo accuracy. Physical localization still misses 32 cases in the reference run and falls well short of 85%.

## Reproduction

Run in the vision environment from the repository root. The first command freshly fits the candidate and role models and compares all validation measurements and test proposal counts byte for byte with the archive. The report applies both directions to archived counts with earlier predictions held fixed. This does not verify pixel identity or establish transfer to a new collection.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_census_review_check .artifacts/cross/screw_bag | cmp - context_census_review.txt
python -B -m context_extent_report
python -B -m unittest tests.test_context_extent tests.test_context_mixture tests.test_context_census
```
